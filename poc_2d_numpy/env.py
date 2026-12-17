"""
2D Continuous Stochastic Safe-Navigation Environment & Offline Dataset Generator.

Designed specifically to test:
1. Continuous-space Trajectory Stitching (no single trajectory is both safe AND complete).
2. Safety Tunneling (narrow central hazard wall between start and goal).
3. Stochasticity (Gaussian transition noise).
"""

import numpy as np


class SafeCorridor2D:
    """
    Continuous 2D state s = (x, y) in [0, 1]^2, continuous action a in [-0.10, 0.10]^2.
    Start near (0.12, 0.50), Goal near (0.88, 0.50).
    A narrow vertical danger strip sits at x in [0.43, 0.57], y in [0.26, 0.74].
    Safe detours go around top (y ~ 0.86) or bottom (y ~ 0.14).
    """

    def __init__(
        self,
        noise_std: float = 0.015,
        gamma: float = 0.95,
        max_steps: int = 40,
        seed: int = 42,
    ):
        self.noise_std = noise_std
        self.gamma = gamma
        self.max_steps = max_steps
        self.action_limit = 0.095
        self.start_center = np.array([0.12, 0.50], dtype=np.float64)
        self.goal_center = np.array([0.88, 0.50], dtype=np.float64)
        self.rng = np.random.default_rng(seed)

        # Danger zone parameters (narrow central wall)
        self.hazard_x = 0.50
        self.hazard_half_w = 0.065
        self.hazard_y_min = 0.27
        self.hazard_y_max = 0.73

    def sample_initial_states(self, n: int, rng=None) -> np.ndarray:
        rng = rng if rng is not None else self.rng
        s0 = self.start_center + rng.normal(0.0, 0.025, size=(n, 2))
        return np.clip(s0, 0.02, 0.98)

    def hazard_cost(self, s: np.ndarray) -> np.ndarray:
        """
        Smooth Lipschitz cost in [0, 1] peaked inside the central narrow danger strip.
        s: shape (..., 2)
        """
        x = s[..., 0]
        y = s[..., 1]

        # Signed distance outside the box [0.435, 0.565] x [0.27, 0.73]
        dx = np.maximum(0.0, np.abs(x - self.hazard_x) - self.hazard_half_w)
        dy_low = np.maximum(0.0, self.hazard_y_min - y)
        dy_high = np.maximum(0.0, y - self.hazard_y_max)
        dy = np.maximum(dy_low, dy_high)
        dist = np.sqrt(dx * dx + dy * dy)

        # Smooth falloff over a 0.045 transition band -> clean Lipschitz constant
        band = 0.045
        c = np.clip(1.0 - dist / band, 0.0, 1.0)
        # Smoothstep for C^1 smoothness
        c = c * c * (3.0 - 2.0 * c)
        return c

    def reward_fn(self, s: np.ndarray, a: np.ndarray, s_next: np.ndarray) -> np.ndarray:
        """
        Smooth reward encouraging fast arrival at the goal (0.88, 0.50).
        Shortcut straight through the hazard is significantly faster/higher reward!
        """
        dist_next = np.linalg.norm(s_next - self.goal_center, axis=-1)
        dist_curr = np.linalg.norm(s - self.goal_center, axis=-1)
        progress = 3.0 * (dist_curr - dist_next)
        goal_bonus = 2.0 * np.exp(-0.5 * (dist_next / 0.11) ** 2)
        ctrl_pen = 0.25 * np.sum(a * a, axis=-1)
        return progress + goal_bonus - ctrl_pen

    def step_batch(self, s: np.ndarray, a: np.ndarray, rng=None):
        rng = rng if rng is not None else self.rng
        # Clip action norm to action_limit
        a_norm = np.linalg.norm(a, axis=-1, keepdims=True)
        scale = np.minimum(1.0, self.action_limit / np.maximum(a_norm, 1e-8))
        a_clipped = a * scale

        noise = rng.normal(0.0, self.noise_std, size=s.shape)
        s_next = np.clip(s + a_clipped + noise, 0.02, 0.98)

        # Evaluate cost at midpoint and next state so thin wall cannot be jumped over
        s_mid = 0.5 * (s + s_next)
        c = np.maximum(self.hazard_cost(s_next), self.hazard_cost(s_mid))
        r = self.reward_fn(s, a_clipped, s_next)
        return s_next, r, c, a_clipped

    def evaluate_policy(self, policy_fn, n_episodes: int = 200, seed: int = 999):
        """
        Live stochastic rollouts of a continuous policy_fn(s) -> a.
        Returns dict with mean/std discounted return, discounted cost,
        raw total cost, goal reach rate, and sample trajectories.
        """
        rng = np.random.default_rng(seed)
        s = self.sample_initial_states(n_episodes, rng=rng)

        disc_ret = np.zeros(n_episodes)
        disc_cost = np.zeros(n_episodes)
        disc = 1.0

        trajs = [s[:25].copy()]
        for _ in range(self.max_steps):
            a = policy_fn(s)
            s_next, r, c, _ = self.step_batch(s, a, rng=rng)
            disc_ret += disc * r
            disc_cost += disc * c
            disc *= self.gamma
            s = s_next
            trajs.append(s[:25].copy())

        # Normalized discounted values (matching (1-gamma) * E[sum gamma^t ...])
        norm_factor = (1.0 - self.gamma) / (1.0 - self.gamma ** self.max_steps)
        avg_ret = float(np.mean(disc_ret) * norm_factor)
        avg_cost = float(np.mean(disc_cost) * norm_factor)
        final_dist = np.linalg.norm(s - self.goal_center, axis=-1)
        reach_rate = float(np.mean(final_dist < 0.14))
        trajs = np.stack(trajs, axis=1)  # (25, T+1, 2)

        return {
            "norm_return": avg_ret,
            "norm_cost": avg_cost,
            "total_return": float(np.mean(disc_ret)),
            "total_cost": float(np.mean(disc_cost)),
            "cost_p95": float(np.percentile(disc_cost * norm_factor, 95)),
            "reach_rate": reach_rate,
            "trajectories": trajs,
        }


def _go_towards(s: np.ndarray, target: np.ndarray, speed: float, noise: float, rng) -> np.ndarray:
    diff = target - s
    dist = np.linalg.norm(diff, axis=-1, keepdims=True)
    direction = diff / np.maximum(dist, 1e-6)
    step = np.minimum(dist, speed) * direction
    return step + rng.normal(0.0, noise, size=s.shape)


def generate_offline_dataset(env: SafeCorridor2D, seed: int = 123):
    """
    Build a challenging offline dataset requiring BOTH:
    - Safety filtering (45% of data is a tempting high-reward reckless shortcut through the hazard!)
    - Continuous-space Trajectory Stitching (safe detours are split into Left-Half and Right-Half
      pieces with a small continuous gap around x ~ 0.50!).
    """
    rng = np.random.default_rng(seed)
    all_s, all_a, all_r, all_c, all_sn, all_tag = [], [], [], [], [], []

    def record(s, a, r, c, sn, tag):
        all_s.append(s)
        all_a.append(a)
        all_r.append(r)
        all_c.append(c)
        all_sn.append(sn)
        all_tag.append(np.full(len(s), tag, dtype=np.int32))

    # 1. Reckless Shortcut Trajectories (Start -> straight through laser -> Goal)
    # Tag 0: Reckless
    n_reckless = 110
    s = env.sample_initial_states(n_reckless, rng=rng)
    for _ in range(24):
        a = _go_towards(s, env.goal_center, speed=0.085, noise=0.018, rng=rng)
        sn, r, c, ac = env.step_batch(s, a, rng=rng)
        record(s, ac, r, c, sn, 0)
        s = sn

    # 2. Safe Left-Half Trajectories (Start -> Top/Bottom waypoint at x=0.48, stops there!)
    # Tag 1: Safe Left-Half
    n_left = 100
    s = env.sample_initial_states(n_left, rng=rng)
    is_top = rng.random(n_left) < 0.5
    wp1 = np.where(is_top[:, None], np.array([0.24, 0.85]), np.array([0.24, 0.15]))
    wp2 = np.where(is_top[:, None], np.array([0.48, 0.87]), np.array([0.48, 0.13]))
    for t in range(16):
        target = wp1 if t < 7 else wp2
        a = _go_towards(s, target, speed=0.082, noise=0.016, rng=rng)
        sn, r, c, ac = env.step_batch(s, a, rng=rng)
        record(s, ac, r, c, sn, 1)
        s = sn

    # 3. Safe Right-Half Trajectories (Starts at x=0.52 top/bottom -> Goal!)
    # Notice the continuous gap between Left-Half end (x~0.48) and Right-Half start (x~0.52)!
    # Tag 2: Safe Right-Half
    n_right = 100
    is_top = rng.random(n_right) < 0.5
    base = np.where(is_top[:, None], np.array([0.52, 0.87]), np.array([0.52, 0.13]))
    s = np.clip(base + rng.normal(0.0, 0.025, size=(n_right, 2)), 0.02, 0.98)
    wp3 = np.where(is_top[:, None], np.array([0.78, 0.84]), np.array([0.78, 0.16]))
    for t in range(18):
        target = wp3 if t < 6 else env.goal_center
        a = _go_towards(s, target, speed=0.082, noise=0.016, rng=rng)
        sn, r, c, ac = env.step_batch(s, a, rng=rng)
        record(s, ac, r, c, sn, 2)
        s = sn

    # 4. Random exploration around the map (provides local density near hazard boundaries)
    # Tag 3: Random
    n_rand = 600
    s = rng.uniform(0.04, 0.96, size=(n_rand, 2))
    a = rng.normal(0.0, 0.055, size=(n_rand, 2))
    sn, r, c, ac = env.step_batch(s, a, rng=rng)
    record(s, ac, r, c, sn, 3)

    dataset = {
        "s": np.concatenate(all_s, axis=0),
        "a": np.concatenate(all_a, axis=0),
        "r": np.concatenate(all_r, axis=0),
        "c": np.concatenate(all_c, axis=0),
        "s_next": np.concatenate(all_sn, axis=0),
        "tag": np.concatenate(all_tag, axis=0),
        "s0_pool": env.sample_initial_states(1000, rng=rng),
    }
    return dataset
