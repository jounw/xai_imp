"""Vector Figure 1 for the workshop paper (ICML two-column: column 3.25in, text 6.75in)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fig_common import BLUE, ORANGE, INK, INK_SOFT, GRID, sensor_cut_trace

OUT_DIR = "figs"
TEXT_WIDTH = 6.75   # inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK, "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
os.makedirs(OUT_DIR, exist_ok=True)


# ---------- Figure 1: sensor-cut probe ----------
SENSOR_CUT_PANELS = [
    ("rppo_gru_const_w2.0_s0.pt", "const", 2.0, "(a) constant disturbance"),
    ("rppo_gru_sin_w1.0_s0.pt", "sin", 1.0, r"(b) sinusoid, $\omega=1$ rad/s"),
    ("rppo_gru_sin_w2.0_s0.pt", "sin", 2.0, r"(c) sinusoid, $\omega=2$ rad/s"),
]


def figure_sensor_cut():
    fig, axs = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 1.55))
    for ax, (path, kind, w, title) in zip(axs, SENSOR_CUT_PANELS):
        t, u, neg_d = sensor_cut_trace(path, kind, w)
        mlp_path = path.replace("gru", "mlp")

        ax.axvspan(0, t[-1], color=GRID, alpha=0.6, lw=0)       # shaded: sensor cut
        ax.plot(t, neg_d, color=INK_SOFT, lw=0.8, ls="--", label=r"$-d(t)$, continued")
        if os.path.exists(mlp_path):
            t_mlp, u_mlp, _ = sensor_cut_trace(mlp_path, kind, w, has_memory=False)
            ax.plot(t_mlp, u_mlp, color=ORANGE, lw=1.1, label="memoryless PPO")
        ax.plot(t, u, color=BLUE, lw=1.3, label="recurrent PPO")

        ax.set_title(title, loc="left")
        ax.set_xlabel("time (s); sensor cut at 0")
        ax.set_xlim(-10, 10)
    axs[0].set_ylabel("action $u$")

    handles, labels = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.88))
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    fig.savefig(f"{OUT_DIR}/fig1_sensorcut.pdf")


if __name__ == "__main__":
    figure_sensor_cut()
    print("ok")
