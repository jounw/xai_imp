"""Disturbance-rejection task used to test the Internal Model Principle (IMP) inside learned policies.

Plant (damped mass, dt=0.05):  p' = v,  v' = u_{t-DELAY} + d(t) - c v.
Agent observes noisy (p, v) but NOT d(t). Actuator delay + sensor noise make memoryless high-gain feedback costly,
so good rejection requires an internal model of the disturbance generator.
Disturbance families:
  'const' : d = a (constant per episode)                -> IMP predicts a controller pole at 1 (integrator)
  'sin'   : d = a sin(w t + phi), w fixed               -> IMP predicts controller poles at exp(+-i w dt)
  'multi' : like 'sin' but w ~ U[w_lo, w_hi] per episode -> needs an adaptive internal model
"""
import numpy as np
import torch

DT = 0.05      # integration step (s)
C = 0.5        # viscous damping
UMAX = 4.0     # action saturation
DELAY = 3      # actuator delay (steps)
NOISE = 0.05   # sensor noise std
UCOST = 0.05   # control-effort weight in the cost


def sample_dist(kind, B, T, rng, w=2.0, w_lo=1.0, w_hi=3.0, amp=(0.5, 1.5), return_w=False):
    """Sample B disturbance trajectories of length T, shape (B, T).

    With return_w=True also returns a per-episode parameter: the frequency for 'sin'/'multi',
    the slope for 'ramp', and 0 otherwise.
    """
    t = np.arange(T) * DT
    a = rng.uniform(*amp, size=(B, 1))

    if kind == "const":
        sign = rng.choice([-1, 1], size=(B, 1))
        d = a * sign * np.ones((1, T))
        param = np.zeros(B)
    elif kind == "ramp":
        sign = rng.choice([-1, 1], size=(B, 1))
        slope = rng.uniform(-0.1, 0.1, size=(B, 1))
        d = a * sign + slope * t[None]
        param = slope[:, 0]
    elif kind == "none":
        d = np.zeros((B, T))
        param = np.zeros(B)
    else:  # 'sin' (fixed frequency) or 'multi' (frequency drawn per episode)
        if kind == "sin":
            param = np.full(B, float(w))
        else:
            param = rng.uniform(w_lo, w_hi, size=B)
        phase = rng.uniform(0, 2 * np.pi, size=(B, 1))
        d = a * np.sin(param[:, None] * t[None] + phase)

    return (d, param) if return_w else d


class Plant:
    """Damped mass with actuator delay. Works with numpy or torch arrays of shape (B,)."""

    def __init__(self, B, lib=np):
        if lib is np:
            zeros = np.zeros(B)
            self.p, self.v = zeros, zeros.copy()
        else:
            zeros = torch.zeros(B)
            self.p, self.v = zeros, zeros.clone()
        self.buf = [zeros * 0 for _ in range(DELAY)]   # commands waiting to be applied

    def obs(self, noise_std=NOISE, rng=None):
        """Noisy observation [p, v], shape (B, 2)."""
        if isinstance(self.p, np.ndarray):
            noise = rng.normal(0, noise_std, size=(len(self.p), 2)) if noise_std > 0 else 0
            return np.stack([self.p, self.v], 1) + noise
        noise = torch.randn(len(self.p), 2) * noise_std
        return torch.stack([self.p, self.v], 1) + noise

    def step(self, u, d):
        """Queue command u, apply the one issued DELAY steps ago, add disturbance d. Returns the new position."""
        self.buf.append(u)
        u_applied = self.buf.pop(0)
        self.v = self.v + DT * (u_applied + d - C * self.v)
        self.p = self.p + DT * self.v
        return self.p


def plant_linear():
    """Discrete-time linear plant with state x = [p, v, b_1..b_D] (b_1 is applied next).

    Returns Ap, Bu (from command), Bd (from disturbance), Cy (observes [p, v]).
    """
    n = 2 + DELAY
    Ap = np.zeros((n, n))
    Bu = np.zeros((n, 1))
    Bd = np.zeros((n, 1))
    decay = 1 - C * DT

    # velocity row
    Ap[1, 1] = decay
    Ap[1, 2] = DT
    Bd[1] = DT
    # position row
    Ap[0, 0] = 1
    Ap[0, 1] = DT * decay
    Ap[0, 2] = DT * DT
    Bd[0] = DT * DT
    # delay line: shift buffered commands forward; new command enters the last slot
    for k in range(DELAY - 1):
        Ap[2 + k, 3 + k] = 1
    Bu[2 + DELAY - 1] = 1

    Cy = np.zeros((2, n))
    Cy[0, 0] = 1
    Cy[1, 1] = 1
    return Ap, Bu, Bd, Cy
