"""Minimal, fast recurrent PPO (GRU actor, asymmetric GRU critic) for the vectorized disturbance task.
The actor sees only noisy (p, v); the critic additionally sees d(t) (standard asymmetric actor-critic)."""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from imp_env import UMAX, UCOST, NOISE, Plant, sample_dist

torch.set_num_threads(1)


class Actor(nn.Module):
    """Gaussian policy on (p, v). memory=True: GRU; memory=False: feed-forward MLP baseline."""

    def __init__(self, H=32, memory=True):
        super().__init__()
        self.H, self.memory = H, memory
        if memory:
            self.cell = nn.GRUCell(2, H)
            self.head = nn.Linear(H, 1)
        else:
            self.net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head = nn.Linear(64, 1)
        self.log_std = nn.Parameter(torch.tensor(-1.0))

    def _features(self, h, o):
        """Returns (new hidden state, features fed to the output head)."""
        if self.memory:
            h = self.cell(o, h)
            return h, h
        return h, self.net(o)

    def step(self, h, o):
        """Deterministic controller interface used by the analysis: (h, o) -> (h_next, u)."""
        h, z = self._features(h, o)
        return h, UMAX * torch.tanh(self.head(z))

    def mean(self, h, o):
        """Pre-tanh action mean used for sampling: (h, o) -> (h_next, mu)."""
        h, z = self._features(h, o)
        return h, self.head(z).squeeze(-1)


class Critic(nn.Module):
    """Value function over the privileged sequence [p, v, d]."""

    def __init__(self, H=64):
        super().__init__()
        self.rnn = nn.GRU(3, H, batch_first=True)
        self.v = nn.Linear(H, 1)

    def forward(self, x):
        return self.v(self.rnn(x)[0]).squeeze(-1)


def collect(actor, kind, w, B, T, rng):
    """Roll out B episodes of length T. Returns observations, pre-tanh actions, log-probs, rewards, critic inputs."""
    d = sample_dist(kind, B, T, rng, w=w)
    plant = Plant(B)
    h = torch.zeros(B, actor.H)
    obs, actions, logps, rewards = [], [], [], []

    with torch.no_grad():
        for t in range(T):
            o = torch.tensor(plant.obs(NOISE, rng), dtype=torch.float32)
            h, mu = actor.mean(h, o)
            std = actor.log_std.exp()
            a = mu + torch.randn(B) * std
            logp = torch.distributions.Normal(mu, std).log_prob(a)
            u = UMAX * torch.tanh(a).numpy()
            p = plant.step(u, d[:, t])
            r = -(p ** 2) - UCOST * u ** 2
            obs.append(o)
            actions.append(a)
            logps.append(logp)
            rewards.append(torch.tensor(r, dtype=torch.float32))

    O, A, LP, R = (torch.stack(x, 1) for x in (obs, actions, logps, rewards))
    d_feature = torch.tensor(d, dtype=torch.float32).unsqueeze(-1)
    return O, A, LP, R, torch.cat([O, d_feature], -1)


def gae(R, V, gamma=0.98, lam=0.95):
    """Generalized advantage estimation. Returns (advantages, value targets)."""
    B, T = R.shape
    adv = torch.zeros_like(R)
    last = torch.zeros(B)
    for t in reversed(range(T)):
        next_value = V[:, t + 1] if t + 1 < T else V[:, t]   # bootstrap at truncation
        delta = R[:, t] + gamma * next_value - V[:, t]
        last = delta + gamma * lam * last
        adv[:, t] = last
    return adv, adv + V


def train(kind="sin", w=2.0, seed=0, iters=300, B=64, T=200, memory=True, H=32, log=None, ckpt=None):
    """Train with PPO. Returns (actor, per-iteration cost history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor, critic = Actor(H, memory), Critic()
    actor_opt = torch.optim.Adam(actor.parameters(), 1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), 1e-3)
    history = []

    for it in range(iters):
        O, A, LP, R, critic_in = collect(actor, kind, w, B, T, rng)
        with torch.no_grad():
            V = critic(critic_in)
        adv, ret = gae(R, V)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for _ in range(6):                                   # PPO epochs
            for mb in torch.randperm(B).split(16):           # minibatches of episodes
                # recompute the policy mean along the stored observations (BPTT through the GRU)
                h = torch.zeros(len(mb), actor.H)
                mus = []
                for t in range(T):
                    h, mu = actor.mean(h, O[mb, t])
                    mus.append(mu)
                mu = torch.stack(mus, 1)
                logp = torch.distributions.Normal(mu, actor.log_std.exp()).log_prob(A[mb])
                ratio = (logp - LP[mb]).exp()
                actor_loss = -torch.min(ratio * adv[mb], ratio.clamp(0.8, 1.2) * adv[mb]).mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                actor_opt.step()

                critic_loss = ((critic(critic_in[mb]) - ret[mb]) ** 2).mean()
                critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                critic_opt.step()

        cost = -R[:, T // 2:].mean().item()                  # second half of the episode only
        history.append(cost)
        if ckpt and (it + 1) % 50 == 0:
            torch.save(actor.state_dict(), f"{ckpt}_it{it + 1}.pt")
        if log and it % 25 == 0:
            print(f"  it {it:4d} cost {cost:.4f} std {actor.log_std.exp().item():.3f}", file=log, flush=True)
    return actor, history


if __name__ == "__main__":
    # usage: python rppo.py KIND SEED ITERS [W] [gru|mlp]
    kind, seed, iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    w = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
    memory = (sys.argv[5] if len(sys.argv) > 5 else "gru") == "gru"

    t0 = time.time()
    tag = f"rppo_{'gru' if memory else 'mlp'}_{kind}_w{w}_s{seed}"
    os.makedirs("ckpt", exist_ok=True)
    actor, history = train(kind, w, seed, iters, memory=memory, log=sys.stdout, ckpt="ckpt/" + tag)
    torch.save(actor.state_dict(), tag + ".pt")
    with open(tag + ".json", "w") as fh:
        json.dump(history, fh)
    print(f"done {tag} {time.time() - t0:.0f}s final cost {np.mean(history[-10:]):.4f}", flush=True)
