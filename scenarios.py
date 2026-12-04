"""
Scenario builders for the course project.
Requirement #1: three different scenarios, multi-robot navigation,
6 robots and 15 static / dynamic / mixed obstacles.
"""
import numpy as np

from params import PARAMS

_sc = PARAMS["scenario"]
ROBOT_RADIUS = _sc["robot_radius"]
REGION_MIN, REGION_MAX = _sc["region_min"], _sc["region_max"]
DYN_BOUND = _sc["dyn_bound"]
MIN_RADIUS, MAX_RADIUS = _sc["static_radius_min"], _sc["static_radius_max"]
N_ROBOTS = _sc["n_robots"]
N_OBSTACLES = _sc["n_obstacles"]
DYN_RADIUS = _sc["dyn_radius"]
DYN_VEL_RANGE = (_sc["dyn_speed_min"], _sc["dyn_speed_max"])
FAST_VEL_RANGE = (_sc["dyn_speed_fast_min"], _sc["dyn_speed_fast_max"])
STATIC_CLEARANCE = _sc["static_clearance"]


def sample_static_obstacles(rng, n, existing=None, clearance=STATIC_CLEARANCE, tries=5000):
    existing = list(existing or [])
    out = []
    for _ in range(n):
        placed = False
        for _ in range(tries):
            r = rng.uniform(MIN_RADIUS, MAX_RADIUS)
            x = rng.uniform(REGION_MIN + r, REGION_MAX - r)
            y = rng.uniform(REGION_MIN + r, REGION_MAX - r)
            ok = all(np.hypot(x - ox, y - oy) >= r + orr + clearance
                     for ox, oy, orr in existing + out)
            if ok:
                out.append((float(x), float(y), float(r)))
                placed = True
                break
        if not placed:
            raise RuntimeError("failed to place a static obstacle after %d tries" % tries)
    return out


def _centers(obstacles):
    """Accept both (x, y, r) tuples and dict obstacles and return (x, y, r) tuples."""
    out = []
    for o in obstacles:
        if isinstance(o, dict):
            out.append((o["pos"][0], o["pos"][1], o["radius"]))
        else:
            out.append((o[0], o[1], o[2]))
    return out


def sample_dynamic_obstacles(rng, n, existing=None, clearance=1.0,
                             speed_range=None):
    existing = _centers(existing or [])
    speed_range = speed_range or DYN_VEL_RANGE
    out = []
    for _ in range(n):
        for _ in range(5000):
            x = rng.uniform(REGION_MIN, REGION_MAX)
            y = rng.uniform(REGION_MIN, REGION_MAX)
            if all(np.hypot(x - ox, y - oy) >= DYN_RADIUS + orr + clearance
                   for ox, oy, orr in existing + _centers(out)):
                speed = rng.uniform(*speed_range)
                heading = rng.uniform(0, 2 * np.pi)
                out.append({
                    "pos": np.array([x, y], dtype=float),
                    "vel": np.array([speed * np.cos(heading), speed * np.sin(heading)]),
                    "radius": DYN_RADIUS,
                })
                break
    return out


def robot_start_goal(seed_shift=0.0):
    """Fixed two-line layout used by the 10-episode evaluation protocol."""
    xs = np.linspace(-10.0, 10.0, N_ROBOTS) + seed_shift
    starts = [np.array([x, _sc["start_y"]]) for x in xs]
    goals = [np.array([x, _sc["goal_y"]]) for x in xs]
    return starts, goals


def random_start_goal(rng, obstacles, n=N_ROBOTS, tries=3000):
    """Randomised start/goal poses for the demo episodes.

    Starts are sampled in the bottom band, goals in the top band; a pose is
    rejected if it falls inside an obstacle or too close to another pose.
    """
    obs = _centers(obstacles)
    x0, x1 = _sc["pose_x_range"]
    sy0, sy1 = _sc["start_band_y"]
    gy0, gy1 = _sc["goal_band_y"]
    margin = ROBOT_RADIUS + _sc["pose_clearance"]

    def _sample_band(y0, y1, existing):
        placed = []
        for _ in range(n):
            for _ in range(tries):
                x = rng.uniform(x0, x1)
                y = rng.uniform(y0, y1)
                clear_obs = all(np.hypot(x - ox, y - oy) >= orr + margin
                                for ox, oy, orr in obs)
                clear_robot = all(np.hypot(x - px, y - py)
                                  >= 2 * ROBOT_RADIUS + _sc["pose_clearance"]
                                  for px, py in existing + placed)
                if clear_obs and clear_robot:
                    placed.append(np.array([x, y], dtype=float))
                    break
            else:
                raise RuntimeError("failed to place a robot pose after %d tries" % tries)
        return placed

    starts = _sample_band(sy0, sy1, [])
    goals = _sample_band(gy0, gy1, starts)
    return starts, goals


def edge_start_goal(rng, obstacles, n=N_ROBOTS, tries=3000):
    """Perimeter-edge poses: each robot's start and goal lie on two different
    edges of the arena (top / bottom / left / right), giving varied approach
    directions instead of the bottom-to-top band layout.
    """
    obs = _centers(obstacles)
    margin = ROBOT_RADIUS + _sc["pose_clearance"]
    edges = ("top", "bottom", "left", "right")
    bound = 17.0

    def _point(edge):
        lo, hi = REGION_MIN, REGION_MAX
        if edge == "top":
            return np.array([rng.uniform(lo, hi), bound])
        if edge == "bottom":
            return np.array([rng.uniform(lo, hi), -bound])
        if edge == "left":
            return np.array([-bound, rng.uniform(lo, hi)])
        return np.array([bound, rng.uniform(lo, hi)])

    def _clear(pos, placed):
        if any(np.hypot(pos[0] - ox, pos[1] - oy) < orr + margin
               for ox, oy, orr in obs):
            return False
        return all(np.hypot(pos[0] - px, pos[1] - py)
                   >= 2 * ROBOT_RADIUS + _sc["pose_clearance"]
                   for px, py in placed)

    starts, goals = [], []
    for _ in range(n):
        for _ in range(tries):
            se = edges[int(rng.integers(0, 4))]
            ge = edges[int(rng.integers(0, 4))]
            if ge == se:
                continue
            sp, gp = _point(se), _point(ge)
            if not _clear(sp, starts) or not _clear(gp, goals):
                continue
            if np.hypot(sp[0] - gp[0], sp[1] - gp[1]) < 2 * ROBOT_RADIUS + _sc["pose_clearance"]:
                continue
            starts.append(sp)
            goals.append(gp)
            break
        else:
            raise RuntimeError("failed to place an edge pose after %d tries" % tries)
    return starts, goals


def _sample_obstacles(kind, rng, speed_range=None):
    if kind == "static":
        return sample_static_obstacles(rng, N_OBSTACLES), []
    if kind == "dynamic":
        return [], sample_dynamic_obstacles(rng, N_OBSTACLES,
                                            speed_range=speed_range)
    if kind == "mixed":
        n_static = N_OBSTACLES // 2
        return (sample_static_obstacles(rng, n_static),
                sample_dynamic_obstacles(rng, N_OBSTACLES - n_static,
                                         speed_range=speed_range))
    raise ValueError(kind)


def build_scenario(kind, seed=0, random_pose=False, fast_dynamic=False,
                   pose_mode="band"):
    """kind in {'static', 'dynamic', 'mixed'}.

    random_pose=False keeps the fixed two-line layout for the evaluation
    protocol; random_pose=True samples distinct random start/goal poses used
    by the demo animations. fast_dynamic=True uses the higher obstacle speed
    range for the high-speed demo clips only; it does not affect baseline eval.
    pose_mode='band' keeps starts/goal on the top/bottom bands; 'edge' places
    them on distinct perimeter edges.
    """
    rng = np.random.default_rng(seed)
    speed_range = FAST_VEL_RANGE if fast_dynamic else None

    if random_pose:
        # Obstacles first so poses can be rejected against them.
        static, dynamic = _sample_obstacles(kind, rng, speed_range)
        if pose_mode == "edge":
            starts, goals = edge_start_goal(rng, static + dynamic)
        else:
            starts, goals = random_start_goal(rng, static + dynamic)
    else:
        # Original RNG order (seed shift before obstacle placement) so the
        # 10-episode evaluation protocol reproduces the locked metrics.
        starts, goals = robot_start_goal(seed_shift=rng.uniform(-1.0, 1.0))
        static, dynamic = _sample_obstacles(kind, rng, speed_range)

    return {
        "kind": kind,
        "seed": seed,
        "starts": starts,
        "goals": goals,
        "static": static,
        "dynamic": dynamic,
        "n_obstacles": len(static) + len(dynamic),
    }
