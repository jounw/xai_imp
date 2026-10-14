"""Draft (screen) version of Figure 1; paper_figs.py makes the vector version."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fig_common import BLUE, ORANGE, INK, INK_SOFT, GRID, sensor_cut_trace

BACKGROUND = "#fcfcfb"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
})


# ---------- Fig 1: ringing after sensor cut ----------
SENSOR_CUT_PANELS = [
    ("rppo_gru_const_w2.0_s0.pt", "const", 2.0, "Constant disturbance"),
    ("rppo_gru_sin_w1.0_s0.pt", "sin", 1.0, "Sinusoid, ω = 1 rad/s"),
    ("rppo_gru_sin_w2.0_s0.pt", "sin", 2.0, "Sinusoid, ω = 2 rad/s"),
]


def figure_ringing():
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.9), sharey=False)
    for ax, (path, kind, w, title) in zip(axs, SENSOR_CUT_PANELS):
        t, u, neg_d = sensor_cut_trace(path, kind, w)
        mlp_path = path.replace("gru", "mlp")

        ax.axvspan(0, t[-1], color=GRID, alpha=0.5, lw=0)         # shaded: sensor cut
        ax.plot(t, neg_d, color=INK_SOFT, lw=1, ls="--", label="−d(t) (true, continued)")
        ax.plot(t, u, color=BLUE, lw=2, label="recurrent RL agent u(t)")
        if os.path.exists(mlp_path):
            t_mlp, u_mlp, _ = sensor_cut_trace(mlp_path, kind, w, has_memory=False)
            ax.plot(t_mlp, u_mlp, color=ORANGE, lw=2, label="memoryless RL agent u(t)")

        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("time (s); sensor cut at 0")
    axs[0].set_ylabel("action")
    axs[0].legend(fontsize=7.5, loc="lower left", frameon=False)
    fig.suptitle("Fig 1. After the sensor is cut, the recurrent agent keeps producing its internal estimate of the disturbance",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("fig1_ringing.png", dpi=170)


if __name__ == "__main__":
    figure_ringing()
    print("ok")
