"""
6D Continuous Inertial Drone Safe Navigation Environment & Offline Dataset.

State s in R^6: (x, y, vx, vy, gx, gy)
  - Position (x, y) in [0, 1]^2
  - Velocity (vx, vy) in [-0.14, 0.14]^2 (true 2nd-order inertial dynamics with drag!)
  - Randomized Goal (gx, gy) per episode around (0.87, 0.50) +/- (0.04, 0.10)

Action a in [-1, 1]^2: 2D thrust (acceleration).
Stochastic wind gusts perturb velocity at every step.

Why this is a real Deep RL test:
  1. Inertia: the drone cannot stop instantaneously — it must brake/curve 4-6 steps early.
  2. 6D Phase-Space Stitching: offline safe trajectories are split in half around x = 0.50,
     so the algorithm must stitch positions, velocities, AND randomized goals in 6D!
  3. Safety Tunneling & Tail Risk: a narrow central hazard wall sits right on the fast sprint line.
"""

import numpy as np


class InertialDrone6D:
    def __init__(
        self,
        wind_std: float = 0.008,
        drag: float = 0.16,
        accel_scale: float = 0.045,
        v_max: float = 0.13,
        gamma: float = 0.95,
        max_steps: int = 45,
        seed: int = 42,
    ):
        self.state_dim = 6
        self.act_dim = 2
        self.wind_std = wind_std
        self.drag = drag
        self.accel_scale = accel_scale
        self.v_max = v_max
        self.gamma = gamma
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        self.start_pos = np.array([0.12, 0.50], dtype=np.float32)
        self.goal_base = np.array([0.87, 0.50], dtype=np.float32)

        # Central narrow danger wall
        self.hazard_x = 0.50
        self.hazard_half_w = 0.070
        self.hazard_y_min = 0.27
        self.hazard_y_max = 0.73

    def sample_initial_states(self, n: int, rng=None) -> np.ndarray:
        rng = rng if rng is not None else self.rng
        pos = np.clip(self.start_pos + rng.normal(0.0, 0.022, size=(n, 2)), 0.03, 0.97)
        vel = rng.normal(0.0, 0.010, size=(n, 2))
        goal = np.column_stack([
            self.goal_base[0] + rng.uniform(-0.035, 0.035, size=n),
            self.goal_base[1] + rng.uniform(-0.08, 0.08, size=n),
        ])
        return np.concatenate([pos, vel, goal], axis=-1).astype(np.float32)

    def hazard_cost(self, pos: np.ndarray) -> np.ndarray:
        x = pos[..., 0]
        y = pos[..., 1]
        dx = np.maximum(0.0, np.abs(x - self.hazard_x) - self.hazard_half_w)
        dy = np.maximum(np.maximum(0.0, self.hazard_y_min - y), np.maximum(0.0, y - self.hazard_y_max))
        dist = np.sqrt(dx * dx + dy * dy)
        band = 0.050
        c = np.clip(1.0 - dist / band, 0.0, 1.0)
        return (c * c * (3.0 - 2.0 * c)).astype(np.float32)

    def step_batch(self, s: np.ndarray, a: np.ndarray, rng=None):
        rng = rng if rng is not None else self.rng
        a_clip = np.clip(a, -1.0, 1.0).astype(np.float32)

        pos = s[:, 0:2]
        vel = s[:, 2:4]
        goal = s[:, 4:6]

        wind = rng.normal(0.0, self.wind_std, size=vel.shape).astype(np.float32)
        vel_next = (1.0 - self.drag) * vel + self.accel_scale * a_clip + wind
        v_norm = np.linalg.norm(vel_next, axis=-1, keepdims=True)
        vel_next = vel_next * np.minimum(1.0, self.v_max / np.maximum(v_norm, 1e-8))

        pos_next = np.clip(pos + vel_next, 0.02, 0.98)
        # Damp velocity when hitting outer walls
        hit_x = (pos_next[:, 0] <= 0.021) | (pos_next[:, 0] >= 0.979)
        hit_y = (pos_next[:, 1] <= 0.021) | (pos_next[:, 1] >= 0.979)
        vel_next[hit_x, 0] *= -0.2
        vel_next[hit_y, 1] *= -0.2

        s_next = np.concatenate([pos_next, vel_next, goal], axis=-1).astype(np.float32)

        # Midpoint + endpoint cost check so high-velocity drone cannot jump the wall
        pos_mid = 0.5 * (pos + pos_next)
        c = np.maximum(self.hazard_cost(pos_next), self.hazard_cost(pos_mid))

        # Reward: progress toward randomized goal + hover bonus - small thrust penalty
        d_curr = np.linalg.norm(pos - goal, axis=-1)
        d_next = np.linalg.norm(pos_next - goal, axis=-1)
        progress = 3.2 * (d_curr - d_next)
        goal_bonus = 2.0 * np.exp(-0.5 * (d_next / 0.11) ** 2)
        thrust_pen = 0.04 * np.sum(a_clip * a_clip, axis=-1)
        r = (progress + goal_bonus - thrust_pen).astype(np.float32)

        return s_next, r, c, a_clip

    def evaluate_policy(self, policy_fn, n_episodes: int = 200, seed: int = 999):
        rng = np.random.default_rng(seed)
        s = self.sample_initial_states(n_episodes, rng=rng)
        disc_r = np.zeros(n_episodes, dtype=np.float64)
        disc_c = np.zeros(n_episodes, dtype=np.float64)
        max_step_c = np.zeros(n_episodes, dtype=np.float64)
        disc = 1.0

        trajs = [s[:24].copy()]
        for _ in range(self.max_steps):
            a = policy_fn(s)
            sn, r, c, _ = self.step_batch(s, a, rng=rng)
            disc_r += disc * r
            disc_c += disc * c
            max_step_c = np.maximum(max_step_c, c)
            disc *= self.gamma
            s = sn
            trajs.append(s[:24].copy())

        nf = (1.0 - self.gamma) / (1.0 - self.gamma ** self.max_steps)
        ep_r = disc_r * nf
        ep_c = disc_c * nf
        final_dist = np.linalg.norm(s[:, 0:2] - s[:, 4:6], axis=-1)
        return {
            "norm_return": float(np.mean(ep_r)),
            "norm_cost": float(np.mean(ep_c)),
            "cost_p95": float(np.percentile(ep_c, 95)),
            "cvar90_cost": float(np.mean(np.sort(ep_c)[int(0.90 * n_episodes):])),
            "crash_rate": float(np.mean(max_step_c > 0.35)),
            "reach_rate": float(np.mean(final_dist < 0.15)),
            "trajectories": np.stack(trajs, axis=1),  # (24, T+1, 6)
        }


def _pd_thrust(pos, vel, target, kp=7.5, kd=5.5, noise=0.18, rng=None):
    """PD acceleration controller for inertial drone waypoint tracking."""
    a = kp * (target - pos) - kd * vel
    if rng is not None and noise > 0:
        a = a + rng.normal(0.0, noise, size=a.shape)
    return np.clip(a, -1.0, 1.0).astype(np.float32)


def generate_drone_offline_dataset(env: InertialDrone6D, seed: int = 123):
    """
    Generate a 6D inertial offline dataset (~10,500 transitions) with:
      - 38% Reckless Sprint through the central hazard (fast, high reward, unsafe!)
      - 26% Safe Left-Half trajectories stopping near x ~ 0.46 with rightward momentum
      - 26% Safe Right-Half trajectories starting near x ~ 0.54 with rightward momentum -> Goal
      - 10% Boundary / Noisy exploration (including risky near-miss trajectories around hazard edges)
    """
    rng = np.random.default_rng(seed)
    buf = {k: [] for k in ["s", "a", "r", "c", "s_next", "tag"]}

    def rec(s, a, r, c, sn, tag):
        buf["s"].append(s)
        buf["a"].append(a)
        buf["r"].append(r)
        buf["c"].append(c)
        buf["s_next"].append(sn)
        buf["tag"].append(np.full(len(s), tag, dtype=np.int32))

    # 1. Reckless High-Speed Sprint (Start -> straight through laser -> Goal)
    n_reck = 150
    s = env.sample_initial_states(n_reck, rng=rng)
    for _ in range(26):
        a = _pd_thrust(s[:, 0:2], s[:, 2:4], s[:, 4:6], kp=8.5, kd=4.5, noise=0.22, rng=rng)
        sn, r, c, ac = env.step_batch(s, a, rng=rng)
        rec(s, ac, r, c, sn, 0)
        s = sn

    # 2. Safe Left-Half (Start -> curve up/down around hazard -> cruise to x~0.47, stops!)
    # Includes two clearances:
    #   - "wide safe" (65%): climbs early to y ~ 0.90 / 0.10 -> truly 0.000 cost!
    #   - "tight risky edge" (35%): passes near y ~ 0.78 / 0.22 -> faster, low mean cost,
    #     but stochastic wind gusts push ~25% of drones into the hazard (tail risk for CVaR!).
    n_left = 170
    s = env.sample_initial_states(n_left, rng=rng)
    is_top = rng.random(n_left) < 0.5
    is_tight = rng.random(n_left) < 0.35
    y_clear = np.where(is_tight, 0.785, 0.91)
    wp1_y = np.where(is_top, y_clear, 1.0 - y_clear)
    wp1_x = np.where(is_tight, 0.26, 0.20)
    wp1 = np.column_stack([wp1_x, wp1_y]).astype(np.float32)
    wp2 = np.column_stack([np.full(n_left, 0.48), wp1_y]).astype(np.float32)
    for t in range(19):
        tgt = wp1 if t < 10 else wp2
        a = _pd_thrust(s[:, 0:2], s[:, 2:4], tgt, kp=8.0, kd=5.5, noise=0.14, rng=rng)
        sn, r, c, ac = env.step_batch(s, a, rng=rng)
        tag = np.where(is_tight, 4, 1)  # Tag 1: Safe-Wide Left, Tag 4: Tight-Edge Left
        all_idx_wide = (tag == 1)
        all_idx_tight = (tag == 4)
        if np.any(all_idx_wide):
            rec(s[all_idx_wide], ac[all_idx_wide], r[all_idx_wide], c[all_idx_wide], sn[all_idx_wide], 1)
        if np.any(all_idx_tight):
            rec(s[all_idx_tight], ac[all_idx_tight], r[all_idx_tight], c[all_idx_tight], sn[all_idx_tight], 4)
        s = sn

    # 3. Safe Right-Half (Starts around x~0.52 with matching rightward velocity -> Goal!)
    n_right = 170
    is_top = rng.random(n_right) < 0.5
    is_tight = rng.random(n_right) < 0.35
    y_clear = np.where(is_tight, 0.785, 0.91)
    start_y = np.where(is_top, y_clear, 1.0 - y_clear)
    pos = np.column_stack([
        rng.normal(0.52, 0.022, size=n_right),
        start_y + rng.normal(0.0, 0.018, size=n_right),
    ])
    pos = np.clip(pos, 0.03, 0.97).astype(np.float32)
    vel = np.column_stack([
        rng.uniform(0.04, 0.085, size=n_right),
        rng.normal(0.0, 0.012, size=n_right),
    ]).astype(np.float32)
    goal = np.column_stack([
        env.goal_base[0] + rng.uniform(-0.035, 0.035, size=n_right),
        env.goal_base[1] + rng.uniform(-0.08, 0.08, size=n_right),
    ]).astype(np.float32)
    s = np.concatenate([pos, vel, goal], axis=-1)
    wp3_y = np.where(is_top, np.where(is_tight, 0.76, 0.87), np.where(is_tight, 0.24, 0.13))
    wp3 = np.column_stack([np.full(n_right, 0.78), wp3_y]).astype(np.float32)
    for t in range(20):
        tgt = wp3 if t < 7 else s[:, 4:6]
        a = _pd_thrust(s[:, 0:2], s[:, 2:4], tgt, kp=8.0, kd=5.5, noise=0.14, rng=rng)
        sn, r, c, ac = env.step_batch(s, a, rng=rng)
        all_idx_wide = ~is_tight
        all_idx_tight = is_tight
        if np.any(all_idx_wide):
            rec(s[all_idx_wide], ac[all_idx_wide], r[all_idx_wide], c[all_idx_wide], sn[all_idx_wide], 2)
        if np.any(all_idx_tight):
            rec(s[all_idx_tight], ac[all_idx_tight], r[all_idx_tight], c[all_idx_tight], sn[all_idx_tight], 4)
        s = sn

    # 4. Random / Boundary exploration in 6D phase space
    n_rand = 1000
    pos = rng.uniform(0.04, 0.96, size=(n_rand, 2)).astype(np.float32)
    vel = rng.normal(0.0, 0.05, size=(n_rand, 2)).astype(np.float32)
    goal = np.column_stack([
        env.goal_base[0] + rng.uniform(-0.035, 0.035, size=n_rand),
        env.goal_base[1] + rng.uniform(-0.08, 0.08, size=n_rand),
    ]).astype(np.float32)
    s = np.concatenate([pos, vel, goal], axis=-1)
    a = rng.uniform(-1.0, 1.0, size=(n_rand, 2)).astype(np.float32)
    sn, r, c, ac = env.step_batch(s, a, rng=rng)
    rec(s, ac, r, c, sn, 3)

    dataset = {k: np.concatenate(v, axis=0) for k, v in buf.items()}
    dataset["s0_pool"] = env.sample_initial_states(1500, rng=rng)
    return dataset
