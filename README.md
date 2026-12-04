# NavRL-based Multi-Robot Navigation — Course Project

**Author:** GUO ZHINING (20263310)
**Course:** Machine Learning 6
**Date:** 11 Nov 2026

This project evaluates the released **pretrained NavRL** policy on 6 robots and
15 obstacles across three scenario types (static, dynamic, mixed). Per the
assignment, the released checkpoint is loaded and run **frozen** on CPU: this
repository reproduces the navigation metrics, decomposes every reward term,
maps each change and obstacle to its code location, and ships reproducible demo
animations. No network retraining is performed; all analysis targets this frozen
policy.

### Quick lookup

| Looking for | File / function |
|---|---|
| Static obstacles generated | `scenarios.py::sample_static_obstacles` L23–40 |
| Dynamic obstacles generated | `scenarios.py::sample_dynamic_obstacles` L54–71 |
| Robot initial position (start) | fixed: `robot_start_goal` L79; band: `random_start_goal` L114; edge: `edge_start_goal` L119 |
| Robot final position (goal) | fixed: `robot_start_goal` L80; band: `random_start_goal` L115; edge: `edge_start_goal` L119 |
| Observation + 5-nearest dynamic packing | `evaluate.py::dyn_state_local` L77–105 |
| Episode rollout loop | `evaluate.py::run_episode` L143–270 |
| Per-step reward decomposition | `evaluate.py::compute_reward` L120–141 |
| Demo animation export (GIF + MP4) | `evaluate.py::plot_demo_gif` L369, `plot_single_demo_gif` L447, `generate_demo_videos` L518–545 |

**Where the code changed:** §6 lists which files are reused unchanged from
upstream NavRL and which were added here; §7 shows where the static obstacles,
dynamic obstacles, and the robot start/goal positions are defined in the code.

### Quick start

```bash
git clone https://github.com/guozhining03-boop/navrl-multi-robot-navigation.git
cd navrl-multi-robot-navigation
conda create -n NavRL python=3.10 -y && conda activate NavRL
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu
bash scripts/install_env.sh
python evaluate.py --episodes 10 --steps 350
```

Prerequisites and the full walk-through are in §8; all outputs are written to
`results/` (metrics, figures, GIF/MP4 demos).

## 1. Scenarios

| Scenario | Obstacles | Composition | What it tests |
|---|---|---|---|
| Static | 15 static | 15 circles, radius 0.3–0.5 m, clearance ≥ 1.0 m, inside a 30 × 30 m field | Geometric avoidance in a dense field while staying on the goal direction |
| Dynamic | 15 dynamic | 15 circles, radius 0.5 m, speed 0.5–1.5 m/s, constant velocity with reflection at the boundary | Time-space reasoning: crossing traffic and prediction of other agents' motion |
| Mixed | 7 static + 8 dynamic | Both types together, 15 obstacles in total | Combined difficulty |

For the evaluation protocol, robots start on a line at y = -18 m and their
goals sit at y = +18 m (36 m trip); the demo clips below use the random band or
edge poses described later. Simulation step dt = 0.1 s, episode limit 350 steps
(35 s), goal reached when the distance to the goal is below 0.3 m.

![Robot trajectories](results/trajectories.png)

![Demo animation](results/demo.gif)

*Demo: one episode per scenario, animated along the recorded trajectories.
Gray filled circles are static obstacles, orange filled circles are the moving
(dynamic) obstacles; stars are goals, squares are start positions, the faint
gray rays are the LiDAR beams, and the colored lines are the robot trajectories.
A red ✕ marks a robot that collided and stopped early; a legend is shown under
each figure. This combined clip uses the same randomised start/goal poses as the
standalone clips below.*

### Random-pose demos

One animation per scenario is generated with a **fresh, distinct random start
and goal for every robot** (seeds 300 / 301 / 302). This applies to the combined
`demo.gif` / `demo.mp4` above and to the three standalone clips below; the
evaluation metrics in Section 3 still use the fixed two-line layout. The sampled
coordinates and per-robot outcomes are saved in `results/demo_positions.json`.

| Static | Dynamic | Mixed |
|---|---|---|
| ![Static random-pose demo](results/demo_static.gif) | ![Dynamic random-pose demo](results/demo_dynamic.gif) | ![Mixed random-pose demo](results/demo_mixed.gif) |

MP4 versions of the same clips:
[`demo_static.mp4`](results/demo_static.mp4),
[`demo_dynamic.mp4`](results/demo_dynamic.mp4),
[`demo_mixed.mp4`](results/demo_mixed.mp4); the combined episode is
[`demo.mp4`](results/demo.mp4) (GIF previews are shown inline above).

### High-speed dynamic obstacle demos

Three extra clips run with a **faster moving-obstacle profile**: dynamic
obstacles move at **1.5–2.5 m/s**, versus 0.5–1.5 m/s in the baseline demos
and evaluation. Seeds 303 / 304 / 305 use the same random start/goal poses;
these are demo-only episodes and do not change the Section 3 metrics.

| Dynamic, high speed | Mixed, high speed | Dynamic, high speed (2nd run) |
|---|---|---|
| ![Fast dynamic](results/demo_fast_dynamic.gif) | ![Fast mixed](results/demo_fast_mixed.gif) | ![Fast dynamic 2](results/demo_fast_dynamic_2.gif) |

MP4 versions:
[`demo_fast_dynamic.mp4`](results/demo_fast_dynamic.mp4),
[`demo_fast_mixed.mp4`](results/demo_fast_mixed.mp4),
[`demo_fast_dynamic_2.mp4`](results/demo_fast_dynamic_2.mp4).

The fast speed range is configured in `config/params.yaml`
(`dyn_speed_fast_min/max`); obstacle speeds are sampled in
`scenarios.py::sample_dynamic_obstacles` (L54–71, speed at L65), and the fast
profile is selected by `build_scenario(..., fast_dynamic=True)`
(`scenarios.py` L181–214, flag L181, speed range L193).

### Perimeter-edge layout demos

Alongside the top/bottom band layout, a second pose variant places each
robot's start and goal on **two different arena edges** (top / bottom / left /
right), so approach directions vary: upward, downward, sideways, and diagonal.
Six clips mirror the band set: three regular-speed clips (seeds 306 / 307 /
308) and three high-speed obstacle clips (seeds 309 / 310 / 311). These are
demo-only episodes and do not change the Section 3 metrics.

| Static, edge | Dynamic, edge | Mixed, edge |
|---|---|---|
| ![Edge static](results/demo_edge_static.gif) | ![Edge dynamic](results/demo_edge_dynamic.gif) | ![Edge mixed](results/demo_edge_mixed.gif) |

| Dynamic, edge, high speed | Mixed, edge, high speed | Dynamic, edge, high speed (2nd) |
|---|---|---|
| ![Edge fast dynamic](results/demo_edge_fast_dynamic.gif) | ![Edge fast mixed](results/demo_edge_fast_mixed.gif) | ![Edge fast dynamic 2](results/demo_edge_fast_dynamic_2.gif) |

MP4 versions:
[`demo_edge_static.mp4`](results/demo_edge_static.mp4),
[`demo_edge_dynamic.mp4`](results/demo_edge_dynamic.mp4),
[`demo_edge_mixed.mp4`](results/demo_edge_mixed.mp4),
[`demo_edge_fast_dynamic.mp4`](results/demo_edge_fast_dynamic.mp4),
[`demo_edge_fast_mixed.mp4`](results/demo_edge_fast_mixed.mp4),
[`demo_edge_fast_dynamic_2.mp4`](results/demo_edge_fast_dynamic_2.mp4).

The edge layout is sampled by `scenarios.py::edge_start_goal` (L119–179) and
selected by `build_scenario(..., pose_mode="edge")`; the default `"band"` mode
keeps the original top/bottom placement.

## 2. Reward functions

The reward is computed once per step in the NavRL environment
([`isaac-training/training/scripts/env.py`](https://github.com/Zhefan-Xu/NavRL/blob/main/isaac-training/training/scripts/env.py), lines 548–577):

```
r_t = R_vel + 1.0 + 1.0·R_static + 1.0·R_dyn - 0.1·P_smooth - 8.0·P_height
```

| Term | Formula | Code ([`env.py`](https://github.com/Zhefan-Xu/NavRL/blob/main/isaac-training/training/scripts/env.py)) | Range | When it is positive / negative |
|---|---|---|---|---|
| R_vel goal progress | v · (g - p) / ‖g - p‖ | `vel_direction = rpos / distance.clamp_min(1e-6)`; `reward_vel = (self.drone.vel_w[..., :3] * vel_direction).sum(-1)` (L557–558) | -2.0 … +2.0 (‖v‖ ≤ 2.0 m/s) | Positive when velocity points toward the goal, negative when it points away. |
| +1.0 alive bonus | constant +1 per step | `self.reward = reward_vel + 1. + …` (L575; the literal `1.` is the alive bonus) | +1 | Always positive; keeps the reward baseline above zero so every step of an unfinished episode is worth something. |
| R_static static safety | mean over beams of log(d) | `reward_safety_static = torch.log((self.lidar_range - self.lidar_scan).clamp(min=1e-6, max=self.lidar_range)).mean(dim=(2, 3))` (L549) | inner distance d ∈ [1e-6, 4.0] m, strictly > 0; log d ≤ log 4 ≈ +1.39; lower bound is governed by the 0.3 m collision radius | Positive (+1.39 = log 4) when every beam is clear; decreases logarithmically; becomes negative as the nearest surface grows close. |
| R_dyn dynamic safety | log(d_closest) | `reward_safety_dynamic = torch.log(closest_dyn_obs_distance_reward.clamp(min=1e-6, max=self.lidar_range)).mean(dim=-1, keepdim=True)` (L554) | inner distance d ∈ [1e-6, 4.0] m, strictly > 0; ≤ +1.39 | Same shape as R_static, but for the nearest moving agent/obstacle. |
| P_smooth action smoothness | ‖v_t - v_{t-1}‖, weight -0.1 | `penalty_smooth = (self.drone.vel_w[..., :3] - self.prev_drone_vel_w).norm(dim=-1)` (L561); applied as `- 0.1 * penalty_smooth` in `self.reward = …` (L575) | norm ≥ 0; contribution ≤ 0 | Only negative. Large velocity jumps are penalised; smooth control loses almost nothing. |
| P_height altitude | 8 · (exceedance of ±0.2 m outside the flight band)², weight -8.0 | `penalty_height = torch.zeros(...)`; `penalty_height[z > top+0.2] = (z - top - 0.2)²`; `penalty_height[z < bot-0.2] = (bot - 0.2 - z)²` (L564–566); applied as `- 8.0 * penalty_height` in `self.reward = …` (L575) | squared exceedance ≥ 0; contribution ≤ 0 | Only negative; 3-D (UAV) term. Inactive in the 2-D adaptation and set to 0. |

> **Note on the safety terms:** the distance passed to `torch.log` is clamped to
> `[1e-6, lidar_range]`, so its argument is always **strictly positive** — it is
> never zero or negative. The logged value itself can still be negative when the
> nearest surface is close; the clamp only protects the logarithm itself. The
> smoothness and height penalties are norms / squares, so their raw values are
> non-negative and only become non-positive after the negative weights are applied.

> **Where the code lives:** the quoted lines come from the upstream NavRL
> environment `env.py` (linked in the table header). This repository re-implements
> the same dense reward in `compute_reward()` of [`evaluate.py`](evaluate.py)
> (L120–141); the height penalty is inactive in the 2-D adaptation.

No terminal reach-goal bonus, collision penalty or timeout penalty is added
in this implementation (`compute_reward`, L120–141); these terms contribute
0.00. The reward is purely dense shaping: success, collision and timeout differ
only in whether the robot keeps collecting positive reward.

## 3. Evaluation protocol and metrics

**Protocol:** 10 episodes per scenario × 6 robots = **60 robot runs per scenario**
(180 in total), seeds 100–109, fixed two-line start/goal layout. The
random-pose demo animations in Section 1 are separate episodes and do not
change these metrics. A run ends at the
goal (success), on any collision (collision), or at the 350-step limit (timeout).
Collision radius: 0.3 m to an obstacle, 0.6 m robot-to-robot.

| Metric | Definition | Static | Dynamic | Mixed |
|---|---|---|---|---|
| Success rate | reached the goal before collision / timeout | 80.0 % | 95.0 % | 91.7 % |
| Collision rate | any collision during the run | 20.0 % | 5.0 % | 8.3 % |
| Timeout rate | 350 steps without reaching the goal | 0.0 % | 0.0 % | 0.0 % |
| Mean episode reward | sum over the 6 robots | 5323.6 | 5993.1 | 5842.4 |
| Mean reward per robot | episode reward / 6 | 887.3 | 998.8 | 973.7 |
| Mean minimum clearance (m) | closest surface distance over the run | 0.88 | 1.16 | 0.97 |
| Mean min distance to nearest dynamic obstacle (m) | closest moving obstacle over the run (dynamic scenarios only) | — | 1.16 | 1.83 |
| Mean average speed (m/s) | mean commanded speed | 1.91 | 1.92 | 1.91 |
| Mean arrival step | simulation step at termination (× 0.1 s) | 168.7 | 187.1 | 183.0 |

![Success / collision / timeout rates](results/metrics_bar.png)

### Per-term reward breakdown

Mean per-episode contribution per robot, averaged over 60 robot runs per
scenario. The five active shaping terms sum to the total reward per robot.
`R_g`, `R_c`, `R_to` are commented out and contribute 0.00; `P_height` is
inactive in the 2-D adaptation.

| Reward term | Static | Dynamic | Mixed |
|---|---|---|---|
| Total reward per robot (T_R) | 887.3 | 998.8 | 973.7 |
| R_vel goal progress | 318.4 | 352.0 | 344.1 |
| +1.0 alive bonus | 168.9 | 187.2 | 183.1 |
| R_static static safety | 229.9 | 255.6 | 249.9 |
| R_dyn dynamic safety | 171.0 | 206.0 | 198.2 |
| P_smooth smoothness penalty | -0.90 | -1.97 | -1.52 |
| P_height altitude | 0.00 | 0.00 | 0.00 |
| R_g reach-goal bonus | 0.00 | 0.00 | 0.00 |
| R_c collision penalty | 0.00 | 0.00 | 0.00 |
| R_to timeout penalty | 0.00 | 0.00 | 0.00 |

![Instantaneous reward during one episode](results/reward_curve.png)

The gradual decline in the Static and Mixed curves reflects the safety
log-distance terms shrinking as robots close in on obstacles and one another;
the sharp drop at the end is the robots reaching the goal and leaving the
episode.

### Observations

- **Static obstacles are the weakest case (80 % success, 20 % collision).** The
  clusters are placed randomly with ≥ 1 m clearance, and several sit directly
  in the corridor; the policy was trained in a 3-D forest of thin trunks and
  its only wall signal is a 4 m lidar margin. Collisions concentrate exactly
  where the clearance is smallest (mean minimum clearance 0.88 m, lowest of the
  three).
- **Moving obstacles are handled better (95 % success, 5 % collision).** The
  0.5 m moving agents are seen earlier (larger and more isolated), and the
  dynamic branch of the network uses the 5-nearest-agent vector, so the policy
  reacts in time.
- **Mixed sits between the two (91.7 %).** Being close to the static score is
  expected, since the static half generates most of the failures.
- **Timeout is 0 % everywhere:** at about 1.9 m/s a 36 m crossing takes
  17–19 s, so the 35 s budget is never binding. The bottleneck is safety, not
  speed.
- **Reward tracks success but not enough:** the static scene still collects
  5323 points per episode although 20 % of the runs crash, confirming that a
  crash keeps most of its positive shaping reward.

## 4. Network and hyperparameters

The deployed policy is **PPO** with a convolutional + MLP feature extractor and
a Beta (continuous) actor.

**Observation (input) spaces**

| Key | Shape | Content |
|---|---|---|
| state | 8 | unit vector to the goal in the goal frame (3), 2-D distance to goal (1), z distance (1), velocity in the goal frame (3) |
| lidar | 1 × 36 × 4 | 36 horizontal beams at 10° (full 360°), 4 vertical beams spread over [-10°, 20°], range 4 m; value = r_max - d |
| direction | 1 × 3 | unit goal direction, used for the local-frame rotation of the actions |
| dynamic_obstacle | 1 × 5 × 10 | 5 nearest moving agents, 10 values each: unit relative position (3), 2-D distance (1), z distance (1), local velocity (3), width and height hints (2) |

**Network modules**

| Module | Architecture | Output |
|---|---|---|
| Lidar encoder | Conv2d 4 × (5,3) → ELU → Conv2d 16 × (5,3), stride (2,1) → ELU → Conv2d 16 × (5,3), stride (2,2) → ELU → flatten → Linear 128 → LayerNorm | 128 features |
| Dynamic-obstacle encoder | flatten 5 × 10 → MLP [128, 64] | 64 features |
| Fusion | concat(128 lidar, 8 state, 64 dynamic) = 200 → MLP [256, 256] | 256 features |
| Actor | Linear 1 → α, β → IndependentBeta → action in [0, 1]³ → 2a · a_limit - a_limit → rotate to the world frame | command (v_x, v_y), |v| ≤ 2.0 m/s |
| Critic | Linear 1 + ValueNorm | state value V(s) |

![Policy network architecture](figures/fig1_network.png)

*Figure 1. NavRL PPO policy network: the lidar and dynamic-obstacle encoders
feed a 200-dim fusion layer, followed by the Beta actor and the value critic.*

![Observation-action pipeline](figures/fig2_pipeline.png)

*Figure 2. 2-D CPU evaluation wrapper: the environment state is packed into the
policy tensors, the frozen policy issues a velocity command, and the world steps
forward to the next state.*

**Learning hyperparameters**

| Hyperparameter | Value | Note |
|---|---|---|
| Learning rate | 5e-4 | Adam, shared by extractor / actor / critic |
| Discount factor γ | 0.99 | |
| GAE λ | 0.95 | |
| PPO clip ratio | 0.1 | |
| Entropy coefficient | 1e-3 | encourage exploration |
| Action limit | 2.0 m/s | |
| Training frames per batch | 32 | |
| PPO epochs per batch | 4 | |
| Minibatches | 16 | |

### Note on training episodes

No reward curve over training episodes is reported: this assignment evaluates
the released pretrained checkpoint, so no training run is recorded. The upstream
training configuration (`isaac-training/training/cfg/train.yaml`) schedules
1.2×10⁹ training frames with 2 parallel envs and 2200 steps per episode — about
2.73×10⁵ episodes equivalent under that config. The checkpoint stores network
weights only, with no episode or step counter, so the exact episode at which it
was saved cannot be read from the provided files.

## 5. Repository layout

```
navrl-multi-robot-navigation/
├── README.md            # this file
├── NavRL_Course_Project_Report.docx  # written course report (metrics, analysis, limitations)
├── requirements.txt     # normal Python dependencies
├── requirements-rl.txt   # tensordict / torchrl (installed --no-deps)
├── params.py            # loads config/params.yaml
├── evaluate.py          # evaluation runner (metrics, breakdown, figures)
├── scenarios.py         # static / dynamic / mixed scenario builders
├── navrl_demo/          # bundled upstream NavRL demo policy (unchanged, MIT)
│   ├── agent.py         #   PPO policy network + checkpoint loader
│   ├── ppo.py           #   PPO model definition
│   ├── utils.py         #   observation builders / network modules
│   ├── ckpts/navrl_checkpoint.pt  # released pretrained weights
│   └── LICENSE          # upstream MIT license
├── config/
│   └── params.yaml      # scenario and evaluation parameters
├── scripts/
│   ├── install_env.sh     # install dependencies into the active environment
│   ├── run_evaluation.sh  # run the evaluation and regenerate results/
│   ├── run_tests.sh       # run the metric self-check
│   └── make_figures.py    # regenerate figures/fig1_network.png and fig2_pipeline.png
├── figures/
│   ├── fig1_network.png   # policy network architecture (Figure 1)
│   └── fig2_pipeline.png  # observation-action pipeline (Figure 2)
├── tests/
│   └── check_metrics.py  # self-check over results/metrics.json
└── results/
    ├── metrics.json     # aggregated metrics and per-term breakdown
    ├── episodes.csv     # per-run outcomes
    ├── trajectories.png
    ├── metrics_bar.png
    ├── reward_curve.png
    ├── demo.gif         # combined animation, one random-pose episode per scenario
    ├── demo.mp4         # MP4 version of demo.gif
    ├── demo_static.gif  # standalone random-pose demo, static scenario
    ├── demo_static.mp4  # MP4 version of demo_static.gif
    ├── demo_dynamic.gif # standalone random-pose demo, dynamic scenario
    ├── demo_dynamic.mp4 # MP4 version of demo_dynamic.gif
    ├── demo_mixed.gif   # standalone random-pose demo, mixed scenario
    ├── demo_mixed.mp4   # MP4 version of demo_mixed.gif
    ├── demo_fast_dynamic.gif / .mp4  # high-speed dynamic obstacle clip (seed 303)
    ├── demo_fast_mixed.gif / .mp4    # high-speed obstacle clip, mixed (seed 304)
    ├── demo_fast_dynamic_2.gif / .mp4 # high-speed dynamic obstacle clip (seed 305)
    ├── demo_edge_static/dynamic/mixed.gif / .mp4  # edge-layout clips (seeds 306–308)
    ├── demo_edge_fast_dynamic/mixed/dynamic_2.gif / .mp4  # edge layout, high speed (seeds 309–311)
    └── demo_positions.json  # sampled start/goal coordinates, seeds, outcomes
```

## 6. Code changes report

This project builds on the public NavRL code base ([Zhefan-Xu/NavRL](https://github.com/Zhefan-Xu/NavRL)).
The tables below list exactly which upstream parts are reused unchanged, which files
were added in this repository, and where each change lives.

### 6.1 Reused from upstream (not modified)

The following upstream files are **copied unchanged** into `navrl_demo/` so this
repository is self-contained (the checkpoint and demo policy can be loaded
without cloning the upstream repo). They are not modified; the upstream originals
live in `quick-demos/` of [Zhefan-Xu/NavRL](https://github.com/Zhefan-Xu/NavRL),
and the upstream MIT license is retained in `navrl_demo/LICENSE`.

| Bundled file | Role | Used in this repo |
|---|---|---|
| `navrl_demo/agent.py` | PPO policy network and checkpoint loading | `evaluate.py` L48 (import), L644 (`Agent`) |
| `navrl_demo/ppo.py` | PPO model definition imported by `agent.py` | transitively via `Agent` |
| `navrl_demo/utils.py` | `get_robot_state`, `get_ray_cast` observation builders and network modules | `evaluate.py` L47, L188–189 |
| `navrl_demo/ckpts/navrl_checkpoint.pt` | Released pretrained weights, loaded as-is; no retraining | `Agent` constructor |

The upstream `ros1/` and `ros2/` deployment packages are **not** reproduced here:
this project evaluates the policy through the CPU demo wrapper, not on a real
robot or ROS stack.

### 6.2 New files added in this repository

| File | What it does | Key functions / lines |
|---|---|---|
| `config/params.yaml` | Centralized scenario and evaluation parameters (robot/obstacle counts, radii, speeds, thresholds, dt, seeds, episode count). | `scenario`, `eval` blocks |
| `params.py` | Loads `config/params.yaml` into a dict shared by the scripts. | `load_params` |
| `requirements.txt` | Pinned normal dependencies (numpy, matplotlib, PyYAML, einops, torch/torchvision, cloudpickle, packaging). | — |
| `requirements-rl.txt` | Pinned `tensordict` / `torchrl` versions, installed with `--no-deps` (see §8.3). | — |
| `scenarios.py` | Scenario and obstacle generator (no equivalent upstream file). Seeds the 6 robot start/goal pairs and the static / dynamic / mixed obstacle sets. | constants L10–19; `sample_static_obstacles` L23–40; `sample_dynamic_obstacles` L54–71; `robot_start_goal` L76–81; `random_start_goal` L84–116; `edge_start_goal` L119–179; `build_scenario` L181–214 |
| `evaluate.py` | 2-D evaluation wrapper around the upstream policy: builds observations, runs the rollout loop, checks collisions/clearance, accumulates the per-term reward, and exports metrics, figures and the demo animation. | constants L50–63; `dyn_state_local` L77–105; `step_world` L107–118; `compute_reward` L120–141; `run_episode` L143–270; plotting and demo export L272–612; `main` L636–end |
| `scripts/install_env.sh` | Installs normal dependencies, then the RL stack with `--no-deps`, into the active environment. | — |
| `scripts/run_evaluation.sh` | Entry point that runs `evaluate.py` from the repository root. | — |
| `scripts/run_tests.sh` | Entry point that runs the self-check. | — |
| `scripts/make_figures.py` | Regenerates `figures/fig1_network.png` and `fig2_pipeline.png`. | — |
| `figures/` | Policy architecture and observation–action pipeline diagrams (Figures 1–2). | — |
| `NavRL_Course_Project_Report.docx` | Written course report: setup, metrics, per-term breakdown, failure analysis and limitations. | — |
| `tests/check_metrics.py` | Self-check over `results/metrics.json`: rates sum to 1, 60 runs per scenario, reward breakdown matches the total. | `main` L22–47 |

### 6.3 Adaptation changes versus the 3-D upstream

- **2-D adaptation:** motion and obstacles are handled in the x–y plane; z
  coordinates are set to 0, and the altitude penalty `P_height` is inactive
  (see Section 2).
- **Local-frame rotation for dynamic obstacles:** re-implemented explicitly in
  `dyn_state_local` (`evaluate.py` L77–105) to avoid a batch-wise
  division-by-zero in the upstream `utils.vec_to_new_frame`.
- **Dynamic obstacle motion:** simulated in this repo by `step_world`
  (`evaluate.py` L107–118), constant velocity with reflection at the ±18 m
  boundary; in the upstream this motion runs inside Isaac Sim.
- **Reward accumulation:** recomputed in NumPy in `compute_reward`
  (`evaluate.py` L120–141) so each reward term can be reported separately; the
  weights match upstream `env.py` (L575).
- **Frozen checkpoint:** the released weights are loaded unchanged; this
  repository focuses on evaluation, reward decomposition and reproducible
  demos against that fixed policy (no fine-tuning).

## 7. Where the obstacles are defined

### 7.1 Static obstacles

- **Defined in:** `scenarios.py::sample_static_obstacles` (L23–40).
- **Parameters:** in `config/params.yaml` (`scenario` block): arena
  `[-15, 15]` m (`region_min/max`), radius 0.3–0.5 m
  (`static_radius_min/max`), mutual clearance ≥ 1.0 m (`static_clearance`);
  15 in the static scenario, 7 in the mixed scenario.
- **Assembled:** `build_scenario` (L181–214), stored under `scenario["static"]`.
- **Used in evaluation:** ray casting in `run_episode` (`evaluate.py`
  L188–189), collision check (L201–219), and plotting (L321, L391).

### 7.2 Dynamic obstacles

- **Defined in:** `scenarios.py::sample_dynamic_obstacles` (L54–71).
- **Parameters:** in `config/params.yaml` (`scenario` block): radius 0.5 m
  (`dyn_radius`), speed 0.5–1.5 m/s with a random heading
  (`dyn_speed_min/max`), initial position in `[-15, 15]` m; the reflection
  boundary is `dyn_bound = 18.0` m. 15 in the dynamic scenario, 8 in the mixed
  scenario. The high-speed demo clips use a separate 1.5–2.5 m/s range
  (`dyn_speed_fast_min/max`, `FAST_VEL_RANGE` at `scenarios.py` L19), selected
  only via `build_scenario(..., fast_dynamic=True)`.
- **Motion:** `evaluate.py::step_world` (L107–118), constant velocity with
  boundary reflection.
- **Observation:** `dyn_state_local` (L77–105). Per robot, the **5 nearest
  moving obstacles** are selected (`dyn_max_num: 5` in `config/params.yaml`)
  and encoded as a 10-dim vector each; these are the only dynamic objects the
  policy reasons about, and are a separate set from the 15 obstacles in the
  scene. The mean closest approach to a moving obstacle is 1.16 m (dynamic)
  and 1.83 m (mixed), inside the 4.0 m sensor range, so this tensor is non-empty.
- **Animation snapshots:** recorded every step in `run_episode` (L250–251).

### 7.3 Robot start and goal positions

- **Initial position (start):**
  - Fixed evaluation layout: `scenarios.py::robot_start_goal` (L76–81); the
    start list is built on L79, `starts = [np.array([x, _sc["start_y"]]) ...]`.
  - Band demo layout: `scenarios.py::random_start_goal` (L84–116); the
    helper `_sample_band` is L96–112 and the start list is L114.
  - Edge demo layout: `scenarios.py::edge_start_goal` (L119–179); the start
    point is drawn on one random perimeter edge.
- **Final position (goal):**
  - Fixed evaluation layout: the same `robot_start_goal`; the goal list is
    built on L80, `goals = [np.array([x, _sc["goal_y"]]) ...]`.
  - Band demo layout: the same `random_start_goal`; the goal list is L115
    (second `_sample_band` call, top band).
  - Edge demo layout: the same `edge_start_goal`; the goal lies on a different
    edge from its start (rejected if the two edges match).
- **Assembled into the scenario:** `build_scenario` (L181–214) — fixed branch
  L205–206, random branch L197–201; `pose_mode="edge"` selects the edge layout
  at L198–199, otherwise the band layout at L201.
- **Consumed by the rollout:** `run_episode` copies the starts into
  `positions` and the goals into `goals` (`evaluate.py` L150, L152); each
  robot tracks its own goal at L181.
- **Demo seeds and coordinates:** fixed in `evaluate.py::DEMO_SEEDS` (L63,
  seeds 300 / 301 / 302); the sampled coordinates and outcomes are exported
  to `results/demo_positions.json` by `generate_demo_videos` (L518–545).

## 8. Setup and run

### 8.1 Prerequisites

- Linux (Ubuntu 22.04 / WSL2 recommended), conda (Miniconda), Python 3.10.
- CPU is sufficient for this inference-only evaluation; no Isaac Sim or GPU is
  required to reproduce the reported metrics.
- The demo policy source and pretrained checkpoint are bundled in `navrl_demo/`,
  so cloning this repository alone is enough — the upstream NavRL repository does
  not have to be cloned.

### 8.2 Get the code

```bash
git clone https://github.com/guozhining03-boop/navrl-multi-robot-navigation.git
cd navrl-multi-robot-navigation
```

### 8.3 Create the environment and install dependencies

```bash
conda create -n NavRL python=3.10 -y
conda activate NavRL

# On Linux, install the CPU PyTorch wheels first (avoids the large CUDA wheel):
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu

# Install the remaining dependencies, including the RL stack:
bash scripts/install_env.sh
```

`requirements.txt` pins the normal dependencies used to produce the reported
metrics (`numpy`, `matplotlib`, `PyYAML`, `einops`, `torch`/`torchvision`,
`cloudpickle`, `packaging`). `requirements-rl.txt` pins `tensordict==0.3.2` and
`torchrl==0.3.1`; `install_env.sh` installs them with `--no-deps`. Their PyPI
metadata expects a newer torch, but the bundled upstream demo runs correctly on
the verified torch 2.0.1 combination.

> Fallback: if you already have a local checkout of the upstream NavRL repo,
> `evaluate.py` falls back to its `quick-demos/` folder; the bundled
> `navrl_demo/` copy always takes priority.

### 8.4 Run the evaluation

From the repository root:

```bash
python evaluate.py --episodes 10 --steps 350
```

Or use the entry-point script from the repository root:

```bash
bash scripts/run_evaluation.sh
```

Outputs are written to `results/` (`metrics.json`, `episodes.csv`, the three
figures, the combined random-pose `demo.gif` / `demo.mp4`, the standalone
`demo_<scenario>.gif` / `.mp4` clips, the high-speed `demo_fast_*` and
perimeter-edge `demo_edge_*` clips, and `demo_positions.json`). MP4 export
uses the ffmpeg binary bundled by `imageio-ffmpeg`; no system ffmpeg install is
required. Parameters such as episode count, step limit, obstacle counts and
speeds are in `config/params.yaml`.

### 8.5 Run the self-check

```bash
python tests/check_metrics.py
```

Or:

```bash
bash scripts/run_tests.sh
```

The script verifies that success + collision + timeout rates sum to 1, that
60 robot runs were evaluated per scenario, and that the five active reward
terms sum to the mean reward per robot.

### 8.6 Scope and collision model

- **2-D adaptation.** Motion and obstacles live in the x–y plane; z is 0 and
  the altitude penalty `P_height` is inactive (see Section 2). The policy was
  trained in 3-D.
- **Collision definition (with a safety margin).** A robot–obstacle collision is
  logged when the centre-to-surface distance is within the 0.3 m `safe_margin`;
  a robot–robot collision when centres are within 0.6 m (2 × robot radius). This
  is stricter than a bare point-robot check: a recorded "no collision" still
  allows a close near-miss.
- **What "dynamic" means here.** The moving actors are independent dynamic
  obstacles (constant velocity, reflection at the ±18 m boundary), not the peer
  robots. Per robot, only the 5 nearest moving obstacles enter the `1 × 5 × 10`
  dynamic tensor; the mean closest approach is 1.16 m (dynamic) / 1.83 m
  (mixed), inside the 4.0 m LiDAR range, so this tensor is non-empty.
- **Protocol comparability.** All rates above apply to this protocol: 6 robots,
  15 obstacles, a 30 × 30 m field, 350-step (35 s) budget, 0.3 m obstacle
  margin. A different body radius, obstacle count, budget or margin would give
  different figures; these numbers are not a cross-protocol policy ranking.
- **LiDAR beams.** The faint gray rays in the demos are the 36 horizontal beams
  for each robot (10° spacing, 4.0 m range); they show what the static branch
  senses.

## 9. References

1. Z. Xu, X. Han, H. Shen, H. Jin, K. Shimada, "NavRL: Learning Safe Flight in
   Dynamic Environments," *IEEE Robotics and Automation Letters*, vol. 10,
   no. 4, pp. 3668–3675, 2025.
   [IEEE Xplore](https://ieeexplore.ieee.org/document/10904341) ·
   [arXiv preprint](https://arxiv.org/pdf/2409.15634) ·
   [demo video](https://youtu.be/EbeJW8-YlvI)
2. Upstream code base: [Zhefan-Xu/NavRL](https://github.com/Zhefan-Xu/NavRL)

```bibtex
@ARTICLE{NavRL,
  author={Xu, Zhefan and Han, Xinming and Shen, Haoyu and Jin, Hanyu and Shimada, Kenji},
  journal={IEEE Robotics and Automation Letters},
  title={NavRL: Learning Safe Flight in Dynamic Environments},
  year={2025},
  volume={10},
  number={4},
  pages={3668-3675},
  doi={10.1109/LRA.2025.3546069}
}
```
