"""Palette and sensor-cut trace shared by make_figs.py and paper_figs.py."""
import numpy as np
import torch

from imp_env import DT, sample_dist, Plant
from analyze_rl import load

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"     # data series
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e6e5e0"      # text, secondary text, grid / shading


def sensor_cut_trace(path, kind, w, has_memory=True, T1=200, T2=200, seed=3):
    """Run an agent against one unit-amplitude disturbance for T1 steps, then cut the sensor (o=0) for T2 steps.

    Returns (time in s with the cut at 0, actions u(t), -d(t) continued past the cut).
    """
    actor = load(path, has_memory)
    rng = np.random.default_rng(seed)
    d = sample_dist(kind, 1, T1 + T2, np.random.default_rng(seed), w=w, amp=(1.0, 1.0))
    plant = Plant(1)
    h = torch.zeros(1, actor.H)
    actions = []
    with torch.no_grad():
        for t in range(T1):                                   # sensor on
            o = torch.tensor(plant.obs(0.05, rng), dtype=torch.float32)
            h, u = actor.step(h, o)
            plant.step(u.numpy().reshape(1), d[:, t])
            actions.append(u.item())
        for t in range(T2):                                   # sensor cut
            h, u = actor.step(h, torch.zeros(1, 2))
            actions.append(u.item())
    time = np.arange(T1 + T2) * DT - T1 * DT
    return time, np.array(actions), -d[0]
