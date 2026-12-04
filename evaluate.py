"""
Requirement #3: metrics - how we can evaluate robot performance.
Runs the pretrained NavRL policy on 6 robots / 15 obstacles in three scenario types
and reports success rate, collision rate, timeout rate and total reward.

Usage (inside WSL):
    conda activate NavRL
    cd ~/NavRL/homework
    python evaluate.py --episodes 5 --steps 350
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib import cm
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

# Point matplotlib at the ffmpeg binary bundled via imageio-ffmpeg so MP4
# export works without a system-wide ffmpeg install.
try:
    import imageio_ffmpeg
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
# Prefer the bundled upstream demo in navrl_demo/ (self-contained repo);
# fall back to a locally cloned upstream NavRL quick-demos folder.
for _p in (os.path.join(HERE, "navrl_demo"),
           os.path.join(HERE, "..", "quick-demos"),
           os.path.join(HERE, "..", "NavRL", "quick-demos"),
           os.path.expanduser("~/NavRL/quick-demos")):
    if os.path.isdir(_p):
        sys.path.insert(0, os.path.abspath(_p))
        break

import torch  # noqa: E402
from utils import get_robot_state, get_ray_cast  # noqa: E402
from agent import Agent  # noqa: E402
from scenarios import build_scenario, DYN_BOUND  # noqa: E402
from params import PARAMS  # noqa: E402

_eval = PARAMS["eval"]
DT = _eval["dt"]
MAX_RANGE = _eval["lidar_range"]
DYN_MAX_NUM = _eval["dyn_max_num"]
HRES_DEG = _eval["hres_deg"]
VFOV = _eval["vfov_deg"]
GOAL_THRESHOLD = _eval["goal_threshold"]
SAFE_MARGIN = _eval["safe_margin"]          # collision radius used by the training env
ROBOT_RADIUS = PARAMS["scenario"]["robot_radius"]
SEED_BASE = _eval["seed_base"]
# Dedicated seeds for the randomised-pose demo animations (one per scenario).
DEMO_SEEDS = {"static": 300, "dynamic": 301, "mixed": 302}
# High-speed obstacle demo clips: (scenario, seed, output tag). Dynamic
# obstacles only exist in the dynamic and mixed scenarios.
DEMO_FAST = [("dynamic", 303, "dynamic"),
             ("mixed", 304, "mixed"),
             ("dynamic", 305, "dynamic_2")]
# Perimeter-edge layout clips: regular speed, one per scenario.
EDGE_SEEDS = {"static": 306, "dynamic": 307, "mixed": 308}
# Perimeter-edge layout, high-speed obstacle clips.
EDGE_FAST = [("dynamic", 309, "dynamic"),
             ("mixed", 310, "mixed"),
             ("dynamic", 311, "dynamic_2")]


def dyn_state_local(pos, agents_pos, agents_vel, direction, device,
                    max_range=MAX_RANGE, max_num=DYN_MAX_NUM):
    """Dynamic-obstacle observation in the goal-aligned local frame.

    Same 10-dim layout as training ([unit rel-pos xyz, dist2d, dist_z,
    local vel xyz, width, height]) but computed with an explicit 2-D rotation,
    which avoids the batch-wise division-by-zero in utils.vec_to_new_frame.
    """
    g = np.asarray(direction, dtype=float)
    g = g / max(np.linalg.norm(g), 1e-6)
    perp = np.array([-g[1], g[0]])

    rows = []
    for p, v in zip(agents_pos, agents_vel):
        rel = np.asarray(p, dtype=float) - np.asarray(pos, dtype=float)
        d = float(np.linalg.norm(rel))
        if d < 1e-4 or d > max_range:
            continue                      # skip self and out-of-range agents
        rows.append((d, rel, np.asarray(v, dtype=float)))

    rows.sort(key=lambda t: t[0])
    out = np.zeros((max_num, 10), dtype=np.float32)
    for k, (d, rel, v) in enumerate(rows[:max_num]):
        unit = np.array([rel @ g, rel @ perp]) / d
        vloc = np.array([v @ g, v @ perp])
        out[k] = [unit[0], unit[1], 0.0, d, 0.0, vloc[0], vloc[1], 0.0, 0.0, 0.0]

    return torch.tensor(out, dtype=torch.float, device=device).unsqueeze(0).unsqueeze(0)


def step_world(obstacles_dyn):
    """Move dynamic obstacles at constant velocity and bounce inside the arena."""
    for obs in obstacles_dyn:
        obs["pos"] = obs["pos"] + obs["vel"] * DT
        for axis in (0, 1):
            if obs["pos"][axis] > DYN_BOUND:
                obs["pos"][axis] = DYN_BOUND
                obs["vel"][axis] *= -1.0
            elif obs["pos"][axis] < -DYN_BOUND:
                obs["pos"][axis] = -DYN_BOUND
                obs["vel"][axis] *= -1.0


def compute_reward(velocity, to_goal, range_matrix, nearest_dyn_dist, prev_velocity):
    """Same shaping scheme as isaac-training/training/scripts/env.py (_compute_step)."""
    dist = np.linalg.norm(to_goal)
    direction = to_goal / max(dist, 1e-6)
    reward_vel = float(np.dot(velocity, direction))          # progress toward goal

    d_static = np.clip(range_matrix.flatten(), 1e-6, MAX_RANGE)
    reward_safety_static = float(np.log(d_static).mean())

    d_dyn = float(np.clip(nearest_dyn_dist, 1e-6, MAX_RANGE))
    reward_safety_dynamic = float(np.log(d_dyn))

    penalty_smooth = float(np.linalg.norm(velocity - prev_velocity))

    reward = reward_vel + 1.0 + reward_safety_static + reward_safety_dynamic - 0.1 * penalty_smooth
    return reward, {
        "r_vel": reward_vel,
        "r_safety_static": reward_safety_static,
        "r_safety_dynamic": reward_safety_dynamic,
        "penalty_smooth": penalty_smooth,
    }


def run_episode(agent, scenario, seed, max_steps, device):
    rng = np.random.default_rng(seed)
    static = [(o[0], o[1], o[2]) for o in scenario["static"]]
    dynamic = [{"pos": o["pos"].copy(), "vel": o["vel"].copy(), "radius": o["radius"]}
               for o in scenario["dynamic"]]

    n = len(scenario["starts"])
    positions = [p.copy() for p in scenario["starts"]]
    velocities = [np.zeros(2) for _ in range(n)]
    goals = [g.copy() for g in scenario["goals"]]
    prev_velocities = [np.zeros(2) for _ in range(n)]

    outcome = ["timeout"] * n
    done = [False] * n
    total_reward = [0.0 for _ in range(n)]
    steps_used = [max_steps] * n
    speed_sum = [0.0 for _ in range(n)]
    speed_cnt = [0 for _ in range(n)]
    min_clearance = [np.inf for _ in range(n)]
    min_dyn_clearance = [np.inf for _ in range(n)]
    traj = [[p.copy()] for p in positions]
    dyn_snapshots = []
    ray_snapshots = []
    step_rewards = np.zeros(max_steps)
    term_sums = {k: [0.0 for _ in range(n)]
                 for k in ("r_vel", "r_alive", "r_static", "r_dyn", "p_smooth")}

    for step in range(max_steps):
        obstacles_dyn = [(o["pos"][0], o["pos"][1], o["radius"]) for o in dynamic]
        all_obstacles = static + obstacles_dyn
        all_positions = positions + [o["pos"] for o in dynamic]
        all_velocities = velocities + [o["vel"] for o in dynamic]

        rays_step = [None] * n
        for i in range(n):
            if done[i]:
                continue
            pos, vel, goal = positions[i], velocities[i], goals[i]
            to_goal = goal - pos
            dist = np.linalg.norm(to_goal)
            if dist < GOAL_THRESHOLD:
                outcome[i], done[i], steps_used[i] = "success", True, step
                continue

            direction = to_goal / max(dist, 1e-6)
            state = get_robot_state(pos, goal, vel, direction, device=device)
            static_input, range_matrix, ray_segments = get_ray_cast(
                pos, all_obstacles, max_range=MAX_RANGE, hres_deg=HRES_DEG,
                vfov_angles_deg=VFOV,
                start_angle_deg=np.degrees(np.arctan2(direction[1], direction[0])),
                device=device)
            rays_step[i] = ray_segments
            target_tensor = torch.tensor(np.append(direction[:2], 0.0),
                                         dtype=torch.float, device=device).unsqueeze(0).unsqueeze(0)
            dyn_obs_input = dyn_state_local(pos, all_positions, all_velocities,
                                            direction, device=device)
            action = agent.plan(state, static_input, dyn_obs_input, target_tensor)

            # collision checks
            hit = False
            for ox, oy, orr in all_obstacles:
                if np.hypot(pos[0] - ox, pos[1] - oy) <= orr + SAFE_MARGIN:
                    hit = True
                    break
            if not hit:
                for j, other in enumerate(positions):
                    if j == i or (done[j] and outcome[j] == "collision"):
                        continue
                    if np.hypot(pos[0] - other[0], pos[1] - other[1]) <= 2 * ROBOT_RADIUS:
                        hit = True
                        break

            nearest = np.inf
            for k, (ox, oy, orr) in enumerate(all_obstacles):
                d = np.hypot(pos[0] - ox, pos[1] - oy) - orr
                nearest = min(nearest, d)
            min_clearance[i] = min(min_clearance[i], nearest)

            dyn_nearest = np.inf
            for o in dynamic:
                d = np.hypot(pos[0] - o["pos"][0], pos[1] - o["pos"][1]) - o["radius"]
                dyn_nearest = min(dyn_nearest, d)
            min_dyn_clearance[i] = min(min_dyn_clearance[i], dyn_nearest)

            reward, terms = compute_reward(action, to_goal, range_matrix,
                                           nearest if np.isfinite(nearest) else MAX_RANGE,
                                           prev_velocities[i])
            total_reward[i] += reward
            step_rewards[step] += reward
            term_sums["r_vel"][i] += terms["r_vel"]
            term_sums["r_alive"][i] += 1.0
            term_sums["r_static"][i] += terms["r_safety_static"]
            term_sums["r_dyn"][i] += terms["r_safety_dynamic"]
            term_sums["p_smooth"][i] += -0.1 * terms["penalty_smooth"]
            speed_sum[i] += float(np.linalg.norm(action))
            speed_cnt[i] += 1
            prev_velocities[i] = action.copy()

            if hit:
                outcome[i], done[i], steps_used[i] = "collision", True, step
                continue

            positions[i] = pos + action * DT
            velocities[i] = action.copy()
            traj[i].append(positions[i].copy())

        step_world(dynamic)
        dyn_snapshots.append([o["pos"].copy() for o in dynamic])
        ray_snapshots.append(rays_step)
        if all(done):
            break

    return {
        "outcome": outcome,
        "total_reward": total_reward,
        "steps": steps_used,
        "avg_speed": [s / c if c else 0.0 for s, c in zip(speed_sum, speed_cnt)],
        "min_clearance": [c if np.isfinite(c) else MAX_RANGE for c in min_clearance],
        "min_dyn_clearance": [c if np.isfinite(c) else None for c in min_dyn_clearance],
        "traj": traj,
        "goals": goals,
        "static": static,
        "dyn_snapshots": dyn_snapshots,
        "rays": ray_snapshots,
        "step_rewards": step_rewards,
        "term_sums": term_sums,
    }


def _save_animation(anim, out_path, fps):
    """Write a GIF (Pillow) and, when ffmpeg is available, an MP4 next to it.

    `out_path` may end in `.gif`; the MP4 shares the same base name.
    """
    base = out_path[:-4] if out_path.endswith(".gif") else out_path
    anim.save(base + ".gif", writer=PillowWriter(fps=fps))
    try:
        anim.save(base + ".mp4",
                  writer=FFMpegWriter(fps=fps, codec="libx264", bitrate=1800))
    except Exception as e:  # ffmpeg missing/unsupported: keep GIF only
        print(f"[warn] MP4 export skipped: {e}")


def plot_metrics(stats, out_png):
    kinds = list(stats.keys())
    labels = {"static": "Static obstacles", "dynamic": "Dynamic obstacles",
              "mixed": "Mixed (static+dynamic)"}
    metrics = [("success_rate", "Success rate"), ("collision_rate", "Collision rate"),
               ("timeout_rate", "Timeout rate")]
    x = np.arange(len(kinds))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    colors = ["#2f6f4e", "#b45309", "#4b5563"]
    for k, (key, name) in enumerate(metrics):
        vals = [stats[s][key] * 100 for s in kinds]
        bars = ax.bar(x + (k - 1) * w, vals, w, label=name, color=colors[k])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%",
                    ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[s] for s in kinds])
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("NavRL evaluation - 6 robots, 15 obstacles per scenario")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(episodes, out_png):
    kinds = list(episodes.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=150)
    for ax, kind in zip(axes, kinds):
        ep = episodes[kind]
        for ox, oy, orr in ep["static"]:
            ax.add_patch(Circle((ox, oy), orr, facecolor="#9ca3af",
                                edgecolor="#6b7280", alpha=0.9))
        snaps = ep["dyn_snapshots"]
        if snaps:
            for p in snaps[0]:
                ax.add_patch(Circle((p[0], p[1]), 0.5, facecolor="#f59e0b",
                                    edgecolor="#d97706", alpha=0.55))
        cmap = cm.get_cmap("tab10", len(ep["traj"]))
        for i, (tr, goal) in enumerate(zip(ep["traj"], ep["goals"])):
            tr = np.array(tr)
            ax.plot(tr[:, 0], tr[:, 1], color=cmap(i), lw=1.4,
                    label=f"R{i+1}")
            ax.plot(goal[0], goal[1], "*", color=cmap(i), ms=9)
            ax.plot(tr[0, 0], tr[0, 1], "s", color=cmap(i), ms=5)
            if ep["outcome"][i] == "collision":
                ax.plot(tr[-1, 0], tr[-1, 1], "x", color="#dc2626",
                        ms=9, mew=2.2)
            elif ep["outcome"][i] == "timeout":
                ax.plot(tr[-1, 0], tr[-1, 1], "o", color="#6b7280",
                        ms=6, mfc="none")
        ax.set_xlim(-19, 19)
        ax.set_ylim(-19, 19)
        ax.set_aspect("equal")
        ax.set_title({"static": "a) Static obstacles",
                      "dynamic": "b) Dynamic obstacles",
                      "mixed": "c) Mixed obstacles"}[kind], fontsize=11)
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        ax.grid(linestyle=":", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
    legend_handles = [
        Circle((0, 0), 0.3, facecolor="#9ca3af", edgecolor="#6b7280",
               label="Static obstacle"),
        Circle((0, 0), 0.5, facecolor="#f59e0b", edgecolor="#d97706",
               alpha=0.55, label="Dynamic obstacle"),
        Line2D([0], [0], color="#1f77b4", lw=1.4, label="Robot"),
        Line2D([0], [0], marker="*", color="#111827", ls="", ms=9, label="Goal"),
        Line2D([0], [0], marker="s", color="#111827", ls="", ms=5, label="Start"),
        Line2D([0], [0], marker="x", color="#dc2626", ls="", ms=9, mew=2.2,
               label="Collision (stopped)"),
    ]
    axes[0].legend(handles=legend_handles, frameon=False, fontsize=8,
                   loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_demo_gif(episodes, out_gif, fps=10, frame_step=3):
    """Animate the first episode of each scenario along the recorded trajectories."""
    kinds = list(episodes.keys())
    titles = {"static": "a) Static obstacles", "dynamic": "b) Dynamic obstacles",
              "mixed": "c) Mixed obstacles"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), dpi=100)

    data = {}
    max_len = 1
    for kind, ep in episodes.items():
        traj = [np.array(tr) for tr in ep["traj"]]
        max_len = max(max_len, max(len(t) for t in traj))
        cmap = cm.get_cmap("tab10", len(traj))
        data[kind] = {"traj": traj, "goals": ep["goals"], "static": ep["static"],
                      "snaps": ep["dyn_snapshots"], "cmap": cmap,
                      "outcome": ep["outcome"], "rays": ep.get("rays")}

    def update(frame):
        for ax, kind in zip(axes, kinds):
            ax.clear()
            d = data[kind]
            for ox, oy, orr in d["static"]:
                ax.add_patch(Circle((ox, oy), orr, facecolor="#9ca3af",
                                    edgecolor="#6b7280", alpha=0.9))
            if d["snaps"]:
                snap = d["snaps"][min(frame, len(d["snaps"]) - 1)]
                for p in snap:
                    ax.add_patch(Circle((p[0], p[1]), 0.5, facecolor="#f59e0b",
                                        edgecolor="#d97706", alpha=0.55))
            if d["rays"]:
                step_rays = d["rays"][min(frame, len(d["rays"]) - 1)]
                for segs in step_rays:
                    if not segs:
                        continue
                    for (x0, y0), (x1, y1) in segs:
                        ax.plot([x0, x1], [y0, y1], color="#94a3b8",
                                lw=0.4, alpha=0.3)
            for i, tr in enumerate(d["traj"]):
                upto = min(frame + 1, len(tr))
                ax.plot(tr[:upto, 0], tr[:upto, 1], color=d["cmap"](i), lw=1.3)
                ax.plot(tr[0, 0], tr[0, 1], "s", color=d["cmap"](i), ms=5)
                ax.plot(tr[upto - 1, 0], tr[upto - 1, 1], "o",
                        color=d["cmap"](i), ms=5)
                ax.plot(d["goals"][i][0], d["goals"][i][1], "*",
                        color=d["cmap"](i), ms=9)
                if d["outcome"][i] == "collision" and frame >= len(tr) - 1:
                    ax.plot(tr[-1, 0], tr[-1, 1], "x", color="#dc2626",
                            ms=8, mew=2)
            ax.set_xlim(-19, 19)
            ax.set_ylim(-19, 19)
            ax.set_aspect("equal")
            ax.set_title(titles[kind], fontsize=11)
            ax.set_xlabel("x position (m)")
            ax.set_ylabel("y position (m)")
            ax.grid(linestyle=":", alpha=0.35)
            ax.spines[["top", "right"]].set_visible(False)

    frames = list(range(0, max_len, frame_step))
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, repeat=False)
    legend_handles = [
        Circle((0, 0), 0.3, facecolor="#9ca3af", edgecolor="#6b7280",
               label="Static obstacle"),
        Circle((0, 0), 0.5, facecolor="#f59e0b", edgecolor="#d97706",
               alpha=0.55, label="Dynamic obstacle"),
        Line2D([0], [0], color="#1f77b4", lw=1.3, label="Robot"),
        Line2D([0], [0], color="#94a3b8", lw=0.8, alpha=0.6, label="LiDAR beams"),
        Line2D([0], [0], marker="*", color="#111827", ls="", ms=9, label="Goal"),
        Line2D([0], [0], marker="s", color="#111827", ls="", ms=5, label="Start"),
        Line2D([0], [0], marker="x", color="#dc2626", ls="", ms=8, mew=2,
               label="Collision (stopped)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=6,
               frameon=False, fontsize=8)
    fig.tight_layout()
    _save_animation(anim, out_gif, fps)
    plt.close(fig)


def plot_single_demo_gif(ep, out_gif, title, fps=10, frame_step=3):
    """Animate one randomised-pose episode on its own axes."""
    traj = [np.array(tr) for tr in ep["traj"]]
    goals = ep["goals"]
    static = ep["static"]
    snaps = ep["dyn_snapshots"]
    rays = ep.get("rays")
    outcome = ep["outcome"]
    cmap = cm.get_cmap("tab10", len(traj))
    max_len = max(len(t) for t in traj)

    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=100)

    def update(frame):
        ax.clear()
        for ox, oy, orr in static:
            ax.add_patch(Circle((ox, oy), orr, facecolor="#9ca3af",
                                edgecolor="#6b7280", alpha=0.9))
        if snaps:
            snap = snaps[min(frame, len(snaps) - 1)]
            for p in snap:
                ax.add_patch(Circle((p[0], p[1]), 0.5, facecolor="#f59e0b",
                                    edgecolor="#d97706", alpha=0.55))
        if rays:
            step_rays = rays[min(frame, len(rays) - 1)]
            for segs in step_rays:
                if not segs:
                    continue
                for (x0, y0), (x1, y1) in segs:
                    ax.plot([x0, x1], [y0, y1], color="#94a3b8",
                            lw=0.4, alpha=0.3)
        for i, tr in enumerate(traj):
            upto = min(frame + 1, len(tr))
            ax.plot(tr[:upto, 0], tr[:upto, 1], color=cmap(i), lw=1.3)
            ax.plot(tr[0, 0], tr[0, 1], "s", color=cmap(i), ms=6)  # start
            ax.plot(tr[upto - 1, 0], tr[upto - 1, 1], "o",
                    color=cmap(i), ms=5)
            ax.plot(goals[i][0], goals[i][1], "*", color=cmap(i), ms=10)
            if outcome[i] == "collision" and frame >= len(tr) - 1:
                ax.plot(tr[-1, 0], tr[-1, 1], "x", color="#dc2626",
                        ms=8, mew=2)
        ax.set_xlim(-19, 19)
        ax.set_ylim(-19, 19)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        ax.grid(linestyle=":", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)

    frames = list(range(0, max_len, frame_step))
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, repeat=False)
    legend_handles = [
        Circle((0, 0), facecolor="#9ca3af", edgecolor="#6b7280",
               label="Static obstacle"),
        Circle((0, 0), 0.5, facecolor="#f59e0b", edgecolor="#d97706",
               alpha=0.55, label="Dynamic obstacle"),
        Line2D([0], [0], color="#1f77b4", lw=1.3, label="Robot"),
        Line2D([0], [0], color="#94a3b8", lw=0.8, alpha=0.6, label="LiDAR beams"),
        Line2D([0], [0], marker="s", color="#111827", ls="", ms=6, label="Start"),
        Line2D([0], [0], marker="*", color="#111827", ls="", ms=10, label="Goal"),
        Line2D([0], [0], marker="x", color="#dc2626", ls="", ms=8, mew=2,
               label="Collision (stopped)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3,
               frameon=False, fontsize=8)
    fig.tight_layout()
    _save_animation(anim, out_gif, fps)
    plt.close(fig)


def generate_demo_videos(agent, device, out_dir):
    """One randomised-pose episode per scenario; export a standalone GIF/MP4
    and record the sampled start/goal poses (seed, coordinates, outcome).

    Returns the randomised episodes (so the combined demo animation can reuse
    them) and the positions dictionary shared with the fast-obstacle clips.
    """
    titles = {"static": "Static obstacles - random start/goal",
              "dynamic": "Dynamic obstacles - random start/goal",
              "mixed": "Mixed obstacles - random start/goal"}
    positions = {}
    demo_episodes = {}
    for kind, seed in DEMO_SEEDS.items():
        sc = build_scenario(kind, seed=seed, random_pose=True)
        ep = run_episode(agent, sc, seed=seed,
                         max_steps=_eval["max_steps"], device=device)
        demo_episodes[kind] = ep
        plot_single_demo_gif(ep, os.path.join(out_dir, f"demo_{kind}.gif"),
                             titles[kind])
        positions[kind] = {
            "seed": seed,
            "starts": [[round(float(x), 2), round(float(y), 2)] for x, y in sc["starts"]],
            "goals": [[round(float(x), 2), round(float(y), 2)] for x, y in sc["goals"]],
            "outcome": ep["outcome"],
        }
        print(f"[demo] {kind} seed={seed} outcome={ep['outcome']}")
    return demo_episodes, positions


def generate_fast_demo_videos(agent, device, out_dir, positions):
    """Three clips with faster dynamic obstacles (high-speed demo profile).

    These episodes are demo-only: they do not feed the baseline metrics in
    Section 3, which keep the 0.5-1.5 m/s obstacle speed range.
    """
    titles = {"dynamic": "Dynamic obstacles - high speed",
              "mixed": "Mixed obstacles - high speed"}
    fast = {}
    for kind, seed, tag in DEMO_FAST:
        sc = build_scenario(kind, seed=seed, random_pose=True,
                            fast_dynamic=True)
        ep = run_episode(agent, sc, seed=seed,
                         max_steps=_eval["max_steps"], device=device)
        plot_single_demo_gif(ep, os.path.join(out_dir, f"demo_fast_{tag}.gif"),
                             titles[kind])
        fast[tag] = {
            "scenario": kind,
            "seed": seed,
            "starts": [[round(float(x), 2), round(float(y), 2)] for x, y in sc["starts"]],
            "goals": [[round(float(x), 2), round(float(y), 2)] for x, y in sc["goals"]],
            "outcome": ep["outcome"],
        }
        print(f"[demo-fast] {kind} seed={seed} outcome={ep['outcome']}")
    positions["fast"] = fast


def generate_edge_videos(agent, device, out_dir, positions, fast=False):
    """Perimeter-edge layout clips (starts/goals on distinct arena edges).

    Mirrors the band-layout clips: regular speed when fast=False, high-speed
    obstacle profile when fast=True. Demo-only; does not feed Section 3 metrics.
    """
    base_titles = {"static": "Static obstacles - edge layout",
                   "dynamic": "Dynamic obstacles - edge layout",
                   "mixed": "Mixed obstacles - edge layout"}
    fast_titles = {"dynamic": "Dynamic obstacles - high speed, edge layout",
                   "mixed": "Mixed obstacles - high speed, edge layout"}
    bundle = {}

    def _record(kind, seed, tag_out, prefix):
        sc = build_scenario(kind, seed=seed, random_pose=True,
                            fast_dynamic=fast, pose_mode="edge")
        ep = run_episode(agent, sc, seed=seed,
                         max_steps=_eval["max_steps"], device=device)
        title = (fast_titles if fast else base_titles)[kind]
        plot_single_demo_gif(ep, os.path.join(out_dir, f"{prefix}{tag_out}.gif"),
                             title)
        bundle[tag_out] = {
            "scenario": kind,
            "seed": seed,
            "starts": [[round(float(x), 2), round(float(y), 2)] for x, y in sc["starts"]],
            "goals": [[round(float(x), 2), round(float(y), 2)] for x, y in sc["goals"]],
            "outcome": ep["outcome"],
        }
        print(f"[demo-edge{'-fast' if fast else ''}] {kind} seed={seed} "
              f"outcome={ep['outcome']}")

    if fast:
        for kind, seed, tag_out in EDGE_FAST:
            _record(kind, seed, tag_out, "demo_edge_fast_")
    else:
        for kind, seed in EDGE_SEEDS.items():
            _record(kind, seed, kind, "demo_edge_")
    positions["edge_fast" if fast else "edge"] = bundle


def plot_reward_curve(episodes, out_png):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    colors = {"static": "#2f6f4e", "dynamic": "#b45309", "mixed": "#4b5563"}
    for kind, ep in episodes.items():
        r = ep["step_rewards"]
        nz = np.nonzero(r)[0]
        upto = nz[-1] + 1 if len(nz) else 1
        ax.plot(np.arange(upto), r[:upto], color=colors[kind], lw=1.3,
                label={"static": "Static", "dynamic": "Dynamic",
                       "mixed": "Mixed"}[kind])
    ax.axhline(0, color="#111827", lw=0.8, ls="--")
    ax.set_xlabel("simulation step (dt = 0.1 s)")
    ax.set_ylabel("summed reward per step (6 robots)")
    ax.set_title("Instantaneous reward during one episode")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=_eval["episodes"])
    ap.add_argument("--steps", type=int, default=_eval["max_steps"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    device = torch.device("cpu")
    agent = Agent(device=device)

    stats = {}
    episodes = {}
    rows = []
    t0 = time.time()

    for kind in ("static", "dynamic", "mixed"):
        succ = coll = timeo = 0
        n_agents = 0
        rewards = []
        speeds = []
        clears = []
        dyn_clears = []
        steps_list = []
        term_lists = {k: [] for k in ("r_vel", "r_alive", "r_static", "r_dyn", "p_smooth")}
        for e in range(args.episodes):
            sc = build_scenario(kind, seed=SEED_BASE + e)
            ep = run_episode(agent, sc, seed=SEED_BASE + e, max_steps=args.steps, device=device)
            for i, out in enumerate(ep["outcome"]):
                n_agents += 1
                succ += out == "success"
                coll += out == "collision"
                timeo += out == "timeout"
                rows.append({
                    "scenario": kind, "episode": e, "robot": i + 1, "outcome": out,
                    "total_reward": round(ep["total_reward"][i], 3),
                    "steps": ep["steps"][i],
                    "avg_speed": round(ep["avg_speed"][i], 3),
                    "min_clearance": round(ep["min_clearance"][i], 3),
                    "min_dyn_clearance": (round(ep["min_dyn_clearance"][i], 3)
                                          if ep["min_dyn_clearance"][i] is not None else None),
                })
                dyn = ep["min_dyn_clearance"][i]
                if dyn is not None:
                    dyn_clears.append(dyn)
                for k in term_lists:
                    term_lists[k].append(ep["term_sums"][k][i])
            rewards.append(sum(ep["total_reward"]))
            speeds.extend(ep["avg_speed"])
            clears.extend(ep["min_clearance"])
            steps_list.extend(ep["steps"])
            if e == 0:
                episodes[kind] = ep
            print(f"[{kind}] episode {e+1}/{args.episodes} outcomes={ep['outcome']} "
                  f"reward={sum(ep['total_reward']):.2f}")
        breakdown = {k: float(np.mean(v)) for k, v in term_lists.items()}
        stats[kind] = {
            "success_rate": succ / n_agents,
            "collision_rate": coll / n_agents,
            "timeout_rate": timeo / n_agents,
            "mean_episode_reward": float(np.mean(rewards)),
            "mean_robot_reward": float(np.mean([r for r in rewards]) / 6),
            "mean_avg_speed": float(np.mean(speeds)),
            "mean_min_clearance": float(np.mean(clears)),
            "mean_min_dyn_clearance": (float(np.mean(dyn_clears))
                                       if dyn_clears else None),
            "mean_steps": float(np.mean(steps_list)),
            "robots_evaluated": n_agents,
            "reward_breakdown": breakdown,
        }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    plot_metrics(stats, os.path.join(args.out, "metrics_bar.png"))
    plot_trajectories(episodes, os.path.join(args.out, "trajectories.png"))
    plot_reward_curve(episodes, os.path.join(args.out, "reward_curve.png"))
    demo_episodes, positions = generate_demo_videos(agent, device, args.out)
    generate_fast_demo_videos(agent, device, args.out, positions)
    generate_edge_videos(agent, device, args.out, positions, fast=False)
    generate_edge_videos(agent, device, args.out, positions, fast=True)
    with open(os.path.join(args.out, "demo_positions.json"), "w") as f:
        json.dump(positions, f, indent=2)
    plot_demo_gif(demo_episodes, os.path.join(args.out, "demo.gif"))

    print("\n=== summary (%.1f s) ===" % (time.time() - t0))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
