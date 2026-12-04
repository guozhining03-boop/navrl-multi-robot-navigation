"""Generate the architecture and pipeline figures stored in figures/.

Run from the repository root:
    python scripts/make_figures.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

C_INPUT = "#F2F2F2"
C_ENC = "#DCE9E2"
C_FUSE = "#D9E2EC"
C_HEAD = "#FBE3D6"
EDGE = "#4B5563"
TXT = "#111827"


def box(ax, x, y, w, h, text, fc, fs=9, tc=TXT):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.0, edgecolor=EDGE, facecolor=fc, mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, wrap=True)


def arrow(ax, p0, p1, style="-|>", lw=1.2, color=EDGE):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=12,
                        linewidth=lw, color=color, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


# ---------- Figure 1: network architecture ----------
fig, ax = plt.subplots(figsize=(12, 6.4), dpi=150)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

box(ax, 0.02, 0.74, 0.18, 0.16, "state (8)\ngoal vector, distance,\nvelocity", C_INPUT, 8.5)
box(ax, 0.02, 0.44, 0.18, 0.16, "lidar 1 x 36 x 4\n36 beams, 4 vertical\nlevels, range 4 m", C_INPUT, 8.5)
box(ax, 0.02, 0.14, 0.18, 0.16, "dynamic 1 x 5 x 10\n5 nearest moving\nobstacles", C_INPUT, 8.5)

box(ax, 0.30, 0.44, 0.24, 0.16, "Lidar encoder\nConv 4->16->16, stride\nflatten + Linear 128 -> LN", C_ENC, 8.5)
box(ax, 0.30, 0.14, 0.24, 0.16, "Dynamic encoder\nflatten 5x10\nMLP 128 -> 64", C_ENC, 8.5)

box(ax, 0.60, 0.44, 0.12, 0.16, "128\nfeatures", C_ENC, 8.5)
box(ax, 0.60, 0.14, 0.12, 0.16, "64\nfeatures", C_ENC, 8.5)

box(ax, 0.60, 0.72, 0.30, 0.18, "Fusion\nconcat(128 lidar, 8 state, 64 dynamic) = 200\nMLP 256 -> 256", C_FUSE, 8.5)

box(ax, 0.90, 0.78, 0.095, 0.16, "Actor\nLinear 1\nalpha, beta\nBeta", C_HEAD, 8)
box(ax, 0.90, 0.52, 0.095, 0.16, "Critic\nLinear 1\nValueNorm\nV(s)", C_HEAD, 8)

arrow(ax, (0.20, 0.82), (0.60, 0.81))
arrow(ax, (0.20, 0.52), (0.30, 0.52))
arrow(ax, (0.54, 0.52), (0.60, 0.52))
arrow(ax, (0.20, 0.22), (0.30, 0.22))
arrow(ax, (0.54, 0.22), (0.60, 0.22))
arrow(ax, (0.72, 0.60), (0.72, 0.72))
arrow(ax, (0.72, 0.22), (0.72, 0.72))
arrow(ax, (0.88, 0.84), (0.90, 0.86))
arrow(ax, (0.88, 0.74), (0.90, 0.60))

ax.text(0.02, 0.97, "NavRL policy network (frozen checkpoint)",
        fontsize=11, fontweight="bold", color=TXT)
ax.text(0.955, 0.36, "action in [0,1]^3 ->\n2a·a_limit - a_limit\n|v| <= 2.0 m/s",
        ha="center", va="center", fontsize=8, color=TXT)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_network.png"), bbox_inches="tight")
plt.close(fig)

# ---------- Figure 2: observation-action pipeline ----------
fig, ax = plt.subplots(figsize=(12, 3.8), dpi=150)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

box(ax, 0.01, 0.32, 0.16, 0.36, "Environment state\n6 robots, static /\ndynamic obstacles\nstep t", C_INPUT, 8.5)
box(ax, 0.21, 0.32, 0.18, 0.36, "Observation builders\nget_robot_state\nget_ray_cast\ndyn_state_local", C_ENC, 8.5)
box(ax, 0.43, 0.32, 0.18, 0.36, "Policy inputs\nstate 8\nlidar 1x36x4\ndirection 1x3\ndynamic 1x5x10", C_FUSE, 8.5)
box(ax, 0.65, 0.32, 0.15, 0.36, "Frozen NavRL\nPPO policy\n(no retraining)", C_FUSE, 8.5)
box(ax, 0.84, 0.32, 0.14, 0.36, "Action\n(v_x, v_y)\n|v| <= 2.0 m/s", C_HEAD, 8.5)

for x0, x1 in [(0.17, 0.21), (0.39, 0.43), (0.61, 0.65), (0.80, 0.84)]:
    arrow(ax, (x0, 0.5), (x1, 0.5))

arrow(ax, (0.91, 0.32), (0.91, 0.12), style="-|>")
ax.text(0.91, 0.06, "step world (dt = 0.1 s); goal / collision check; state t+1",
        ha="center", va="center", fontsize=8, color=TXT)
arrow(ax, (0.91, 0.12), (0.09, 0.12))
arrow(ax, (0.09, 0.12), (0.09, 0.32))

ax.text(0.01, 0.92, "Observation - action pipeline (2-D CPU evaluation wrapper)",
        fontsize=11, fontweight="bold", color=TXT)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_pipeline.png"), bbox_inches="tight")
plt.close(fig)

print("figures written:", sorted(os.listdir(OUT)))
