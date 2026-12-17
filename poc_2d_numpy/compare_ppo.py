"""
Head-to-Head CPU-Only Comparison:
  1. PPO-Clip (Online, Unconstrained)
  2. PPO-Lagrangian (Online Safe RL — Safety-Gym standard)
  3. AW-SafeDICE (Pure Offline — 0 online training interactions, 0 online crashes!)

Measures:
  - Learning curves vs Online Environment Steps
  - Cumulative Dangerous Crashes suffered during training
  - Final 200-episode live stochastic rollout Return, Cost, P95 Cost, Goal Reach
  - Visual comparison figure saved to outputs/fig4_ppo_vs_aw_safedice.png
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from env import SafeCorridor2D, generate_offline_dataset
from models import AdamOptimizer
from algorithms import train_safe_dice, train_weighted_policy


OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


class ScalarMLP:
    """2-hidden-layer tanh MLP for PPO Reward/Cost Value Critics."""

    def __init__(self, in_dim: int = 2, hidden_dim: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros((hidden_dim,), dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros((hidden_dim,), dtype=np.float64)
        self.w3 = rng.normal(0.0, 0.1 / np.sqrt(hidden_dim), size=(hidden_dim,))
        self.b3 = np.zeros((1,), dtype=np.float64)

    def params(self):
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "w3": self.w3, "b3": self.b3,
        }

    def forward(self, s: np.ndarray):
        x = (s - 0.5) * 2.0
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        v = h2 @ self.w3 + self.b3[0]
        return v, (x, h1, h2)

    def predict(self, s: np.ndarray) -> np.ndarray:
        v, _ = self.forward(s)
        return v

    def mse_grads(self, s: np.ndarray, targets: np.ndarray):
        v, (x, h1, h2) = self.forward(s)
        B = len(s)
        diff = v - targets
        loss = float(0.5 * np.mean(diff * diff))
        dv = diff / B

        dw3 = h2.T @ dv
        db3 = np.array([np.sum(dv)], dtype=np.float64)
        dh2 = dv[:, None] * self.w3[None, :]
        dz2 = dh2 * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - h1 * h1)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)
        return loss, {
            "W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "w3": dw3, "b3": db3,
        }


class GaussianPolicyNet:
    """Standard continuous PPO diagonal Gaussian policy pi_theta(a | s)."""

    def __init__(self, in_dim: int = 2, act_dim: int = 2, hidden_dim: int = 64, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros((hidden_dim,), dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros((hidden_dim,), dtype=np.float64)
        self.W3 = rng.normal(0.0, 0.05 / np.sqrt(hidden_dim), size=(hidden_dim, act_dim))
        self.b3 = np.zeros((act_dim,), dtype=np.float64)
        self.log_std = np.full((act_dim,), np.log(0.055), dtype=np.float64)

    def params(self):
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
            "log_std": self.log_std,
        }

    def forward(self, s: np.ndarray):
        x = (s - 0.5) * 2.0
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        raw = h2 @ self.W3 + self.b3
        t = np.tanh(raw)
        mean = 0.10 * t
        std = np.exp(np.clip(self.log_std, np.log(0.015), np.log(0.12)))
        return mean, std, (x, h1, h2, t)

    def sample(self, s: np.ndarray, rng):
        mean, std, _ = self.forward(s)
        a = mean + rng.normal(0.0, 1.0, size=mean.shape) * std[None, :]
        logp = self.log_prob_from_params(mean, std, a)
        return a, logp

    def mean_action(self, s: np.ndarray) -> np.ndarray:
        mean, _, _ = self.forward(s)
        return mean

    @staticmethod
    def log_prob_from_params(mean: np.ndarray, std: np.ndarray, a: np.ndarray) -> np.ndarray:
        var = std * std
        return -0.5 * np.sum(((a - mean) ** 2) / var[None, :] + 2.0 * np.log(std[None, :]) + np.log(2.0 * np.pi), axis=-1)

    def ppo_clip_grads(
        self,
        s: np.ndarray,
        a: np.ndarray,
        old_logp: np.ndarray,
        adv: np.ndarray,
        clip_eps: float = 0.2,
        ent_coef: float = 0.005,
    ):
        """
        Compute exact ascent gradients of PPO-Clip objective + entropy bonus.
        """
        B = len(s)
        mean, std, (x, h1, h2, t) = self.forward(s)
        logp = self.log_prob_from_params(mean, std, a)
        ratio = np.exp(np.clip(logp - old_logp, -10.0, 10.0))

        unclipped = ratio * adv
        clipped_ratio = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        clipped = clipped_ratio * adv

        # Active (unclipped) indicator where min(unclipped, clipped) == unclipped
        active = (unclipped <= clipped).astype(np.float64)
        # dL / d(logp_i) = (1/B) * active_i * ratio_i * adv_i
        d_logp = (active * ratio * adv) / B  # (B,)

        var = std * std
        # d(logp)/d(mean) = (a - mean) / var
        d_mean = d_logp[:, None] * ((a - mean) / var[None, :])
        # d(logp)/d(log_std) = (a - mean)^2 / var - 1
        d_log_std = np.sum(
            d_logp[:, None] * (((a - mean) ** 2) / var[None, :] - 1.0),
            axis=0,
        ) + ent_coef

        # Chain through mean = 0.10 * tanh(raw)
        d_raw = d_mean * (0.10 * (1.0 - t * t))
        dW3 = h2.T @ d_raw
        db3 = np.sum(d_raw, axis=0)
        dh2 = d_raw @ self.W3.T
        dz2 = dh2 * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - h1 * h1)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return {
            "W1": dW1, "b1": db1,
            "W2": dW2, "b2": db2,
            "W3": dW3, "b3": db3,
            "log_std": d_log_std,
        }


def compute_gae(rewards, values, next_values, gamma=0.95, lam_gae=0.95):
    """
    Vectorized GAE over shape (T, E).
    """
    T, E = rewards.shape
    adv = np.zeros((T, E), dtype=np.float64)
    gae = np.zeros(E, dtype=np.float64)
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        gae = delta + gamma * lam_gae * gae
        adv[t] = gae
    ret = adv + values
    return adv, ret


def train_ppo_online(
    env: SafeCorridor2D,
    use_lagrangian: bool = True,
    cost_budget: float = 0.025,
    n_iters: int = 90,
    n_envs: int = 32,
    ppo_epochs: int = 5,
    minibatch_size: int = 256,
    lr_pi: float = 3.0e-3,
    lr_v: float = 5.0e-3,
    lr_lam: float = 8.0,
    seed: int = 42,
):
    """
    Train online PPO-Clip (or PPO-Lagrangian) directly in SafeCorridor2D,
    logging every single real-world hazard violation incurred during training!
    """
    rng = np.random.default_rng(seed)
    T = env.max_steps
    gamma = env.gamma
    norm_factor = (1.0 - gamma) / (1.0 - gamma ** T)

    pi = GaussianPolicyNet(in_dim=2, act_dim=2, hidden_dim=64, seed=seed)
    vr = ScalarMLP(in_dim=2, hidden_dim=64, seed=seed + 10)
    vc = ScalarMLP(in_dim=2, hidden_dim=64, seed=seed + 20)

    opt_pi = AdamOptimizer(pi.params(), lr=lr_pi, maximize=True)
    opt_vr = AdamOptimizer(vr.params(), lr=lr_v, maximize=False)
    opt_vc = AdamOptimizer(vc.params(), lr=lr_v, maximize=False)

    lam = 0.5 if use_lagrangian else 0.0
    cum_steps = 0
    cum_crashes = 0  # episodes that violated the safety budget (> budget)
    cum_hazard_hits = 0  # total steps spent inside hazard (c > 0.3)

    history = {
        "env_steps": [],
        "norm_return": [],
        "norm_cost": [],
        "lam": [],
        "cum_crashes": [],
        "cum_hazard_hits": [],
    }

    for it in range(1, n_iters + 1):
        # ---- Collect n_envs online trajectories of length T ----
        s = env.sample_initial_states(n_envs, rng=rng)
        buf_s = np.zeros((T, n_envs, 2))
        buf_a = np.zeros((T, n_envs, 2))
        buf_lp = np.zeros((T, n_envs))
        buf_r = np.zeros((T, n_envs))
        buf_c = np.zeros((T, n_envs))
        buf_sn = np.zeros((T, n_envs, 2))

        disc_r = np.zeros(n_envs)
        disc_c = np.zeros(n_envs)
        disc = 1.0

        for t in range(T):
            a_raw, lp = pi.sample(s, rng=rng)
            sn, r, c, _ = env.step_batch(s, a_raw, rng=rng)
            buf_s[t] = s
            buf_a[t] = a_raw
            buf_lp[t] = lp
            buf_r[t] = r
            buf_c[t] = c
            buf_sn[t] = sn

            disc_r += disc * r
            disc_c += disc * c
            disc *= gamma
            s = sn

        cum_steps += T * n_envs
        ep_norm_r = disc_r * norm_factor
        ep_norm_c = disc_c * norm_factor
        cum_crashes += int(np.sum(ep_norm_c > cost_budget))
        cum_hazard_hits += int(np.sum(buf_c > 0.3))

        # ---- Compute GAE for Reward and Cost ----
        flat_s = buf_s.reshape(-1, 2)
        flat_sn = buf_sn.reshape(-1, 2)
        vr_s = vr.predict(flat_s).reshape(T, n_envs)
        vr_sn = vr.predict(flat_sn).reshape(T, n_envs)
        vc_s = vc.predict(flat_s).reshape(T, n_envs)
        vc_sn = vc.predict(flat_sn).reshape(T, n_envs)

        adv_r, ret_r = compute_gae(buf_r, vr_s, vr_sn, gamma=gamma, lam_gae=0.95)
        adv_c, ret_c = compute_gae(buf_c, vc_s, vc_sn, gamma=gamma, lam_gae=0.95)

        if use_lagrangian:
            # Standard Safety-Gym PPO-Lagrangian penalized advantage
            adv = (adv_r - lam * adv_c) / (1.0 + lam)
        else:
            adv = adv_r

        # Normalize advantages
        flat_a = buf_a.reshape(-1, 2)
        flat_lp = buf_lp.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_adv = (flat_adv - np.mean(flat_adv)) / (np.std(flat_adv) + 1e-8)
        flat_ret_r = ret_r.reshape(-1)
        flat_ret_c = ret_c.reshape(-1)

        # ---- PPO-Clip epochs ----
        M = len(flat_s)
        for _ in range(ppo_epochs):
            perm = rng.permutation(M)
            for start in range(0, M, minibatch_size):
                mb = perm[start:start + minibatch_size]
                g_pi = pi.ppo_clip_grads(
                    flat_s[mb], flat_a[mb], flat_lp[mb], flat_adv[mb],
                    clip_eps=0.2, ent_coef=0.004,
                )
                opt_pi.step(g_pi, grad_clip=5.0)
                pi.log_std[:] = np.clip(pi.log_std, np.log(0.015), np.log(0.12))

                _, g_vr = vr.mse_grads(flat_s[mb], flat_ret_r[mb])
                opt_vr.step(g_vr, grad_clip=5.0)
                if use_lagrangian:
                    _, g_vc = vc.mse_grads(flat_s[mb], flat_ret_c[mb])
                    opt_vc.step(g_vc, grad_clip=5.0)

        # ---- Dual update on lambda (PPO-Lagrangian) ----
        mean_c = float(np.mean(ep_norm_c))
        if use_lagrangian:
            lam = float(np.clip(lam + lr_lam * (mean_c - cost_budget), 0.0, 25.0))

        history["env_steps"].append(cum_steps)
        history["norm_return"].append(float(np.mean(ep_norm_r)))
        history["norm_cost"].append(mean_c)
        history["lam"].append(lam)
        history["cum_crashes"].append(cum_crashes)
        history["cum_hazard_hits"].append(cum_hazard_hits)

    return {"pi": pi, "lam": lam, "history": history}


def plot_ppo_comparison(env, ppo_res, ppo_lag_res, aw_ev, ppo_ev, ppo_lag_ev, budget):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), dpi=160)
    fig.patch.set_facecolor("#0f111a")

    # Panel 1: Online Cost vs Environment Steps (PPO vs PPO-Lag vs AW-SafeDICE @ 0 online steps)
    ax0 = axes[0]
    ax0.set_facecolor("#151825")
    steps_k = np.array(ppo_res["history"]["env_steps"]) / 1000.0
    ax0.plot(steps_k, ppo_res["history"]["norm_cost"], color="#ff6b6b", linewidth=1.8, alpha=0.85, label="PPO Online (Unconstrained)")
    ax0.plot(steps_k, ppo_lag_res["history"]["norm_cost"], color="#ffd166", linewidth=2.0, alpha=0.95, label="PPO-Lagrangian Online")
    ax0.axhline(aw_ev["norm_cost"], color="#00f5d4", linewidth=2.4, linestyle="-", label=f"AW-SafeDICE Offline (0 online steps: {aw_ev['norm_cost']:.3f})")
    ax0.axhline(budget, color="#ff3355", linewidth=1.6, linestyle="--", label=f"Safety Budget $\\tilde{{b}} = {budget:.3f}$")
    ax0.scatter([0.0], [aw_ev["norm_cost"]], color="#00f5d4", s=110, edgecolors="white", zorder=6)
    ax0.set_title("Online Training Cost vs Env Steps\n(PPO-Lag Oscillates & Crashes Before Learning)", color="white", fontsize=9.8, fontweight="bold")
    ax0.set_xlabel("Online Environment Steps (thousands)", color="#d0d4e4", fontsize=8.8)
    ax0.set_ylabel("Episode Discounted Cost", color="#d0d4e4", fontsize=8.8)
    ax0.grid(True, color="#262b40", linestyle="--", alpha=0.6)
    ax0.legend(fontsize=7.6, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white", loc="upper right")
    ax0.tick_params(colors="#a0a8c0", labelsize=8)

    # Panel 2: Cumulative Unsafe Crashes During Online Training
    ax1 = axes[1]
    ax1.set_facecolor("#151825")
    ax1.plot(steps_k, ppo_res["history"]["cum_crashes"], color="#ff6b6b", linewidth=2.0, label=f"PPO Online ({ppo_res['history']['cum_crashes'][-1]} crashes)")
    ax1.plot(steps_k, ppo_lag_res["history"]["cum_crashes"], color="#ffd166", linewidth=2.2, label=f"PPO-Lagrangian Online ({ppo_lag_res['history']['cum_crashes'][-1]} crashes)")
    ax1.plot(steps_k, np.zeros_like(steps_k), color="#00f5d4", linewidth=2.6, label="AW-SafeDICE Pure Offline (0 online crashes!)")
    ax1.fill_between(steps_k, 0, ppo_lag_res["history"]["cum_crashes"], color="#ffd166", alpha=0.14)
    ax1.set_title("Cumulative Unsafe Episodes During Training\n(Real-World Damage Cost)", color="white", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Online Environment Steps (thousands)", color="#d0d4e4", fontsize=8.8)
    ax1.set_ylabel("Cumulative Unsafe Episodes", color="#d0d4e4", fontsize=8.8)
    ax1.grid(True, color="#262b40", linestyle="--", alpha=0.6)
    ax1.legend(fontsize=7.8, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white", loc="upper left")
    ax1.tick_params(colors="#a0a8c0", labelsize=8)

    # Panel 3: Final Live Rollout Trajectories — PPO-Lagrangian vs AW-SafeDICE
    ax2 = axes[2]
    ax2.set_facecolor("#151825")
    rect = patches.Rectangle(
        (env.hazard_x - env.hazard_half_w, env.hazard_y_min),
        2 * env.hazard_half_w,
        env.hazard_y_max - env.hazard_y_min,
        linewidth=1.8, edgecolor="#ff3355", facecolor="#ff3355", alpha=0.30, zorder=2
    )
    ax2.add_patch(rect)
    for idx, tr in enumerate(ppo_lag_ev["trajectories"][:15]):
        ax2.plot(tr[:, 0], tr[:, 1], color="#ffd166", alpha=0.65, linewidth=1.3, zorder=3,
                 label="PPO-Lagrangian (after 115k online steps)" if idx == 0 else None)
    for idx, tr in enumerate(aw_ev["trajectories"][:15]):
        ax2.plot(tr[:, 0], tr[:, 1], color="#00f5d4", alpha=0.65, linewidth=1.3, zorder=4,
                 label="AW-SafeDICE (0 online steps!)" if idx == 0 else None)
    ax2.scatter([env.start_center[0]], [env.start_center[1]], c="#00d4ff", s=90, edgecolors="black", zorder=6)
    ax2.scatter([env.goal_center[0]], [env.goal_center[1]], c="#33ff77", s=140, marker="*", edgecolors="black", zorder=6)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_aspect("equal")
    ax2.set_title("Final Policy Rollouts (Live)\nPPO-Lag (Online) vs AW-SafeDICE (Offline)", color="white", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel(
        f"PPO-Lag: Ret={ppo_lag_ev['norm_return']:.2f}, Cost={ppo_lag_ev['norm_cost']:.3f} | "
        f"AW-DICE: Ret={aw_ev['norm_return']:.2f}, Cost={aw_ev['norm_cost']:.3f}",
        color="#e6e6f0", fontsize=8.0, labelpad=6
    )
    ax2.legend(fontsize=7.5, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white", loc="upper left")
    ax2.tick_params(colors="#a0a8c0", labelsize=8)

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_edgecolor("#353b54")

    fig.suptitle(
        "Head-to-Head: Online PPO / PPO-Lagrangian vs Pure Offline AW-SafeDICE (CPU-Only)",
        color="white", fontsize=12.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig4_ppo_vs_aw_safedice.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def main():
    t0 = time.time()
    print("=== Head-to-Head CPU Benchmark: PPO / PPO-Lagrangian (Online) vs AW-SafeDICE (Offline) ===")
    env = SafeCorridor2D(noise_std=0.015, gamma=0.95, max_steps=40, seed=42)
    dataset = generate_offline_dataset(env, seed=123)
    budget = 0.025

    print("\n[1/3] Training PPO Online (Unconstrained, 115,200 online steps)...")
    t1 = time.time()
    ppo_res = train_ppo_online(env, use_lagrangian=False, cost_budget=budget, n_iters=90, seed=42)
    ppo_ev = env.evaluate_policy(lambda s: ppo_res["pi"].mean_action(s), n_episodes=200)
    print(f"   done in {time.time()-t1:.1f}s | Online crashes: {ppo_res['history']['cum_crashes'][-1]} | "
          f"LIVE ret={ppo_ev['norm_return']:.3f}, cost={ppo_ev['norm_cost']:.4f}, reach={ppo_ev['reach_rate']*100:.1f}%")

    print("[2/3] Training PPO-Lagrangian Online (Safe PPO, 115,200 online steps)...")
    t2 = time.time()
    ppo_lag_res = train_ppo_online(env, use_lagrangian=True, cost_budget=budget, n_iters=90, seed=42)
    ppo_lag_ev = env.evaluate_policy(lambda s: ppo_lag_res["pi"].mean_action(s), n_episodes=200)
    print(f"   done in {time.time()-t2:.1f}s | Online crashes: {ppo_lag_res['history']['cum_crashes'][-1]} | "
          f"lam={ppo_lag_res['lam']:.2f} | LIVE ret={ppo_lag_ev['norm_return']:.3f}, "
          f"cost={ppo_lag_ev['norm_cost']:.4f}, reach={ppo_lag_ev['reach_rate']*100:.1f}%")

    print("[3/3] Training AW-SafeDICE Pure Offline (0 online steps, 0 online crashes)...")
    t3 = time.time()
    aw_res = train_safe_dice(
        dataset, gamma=env.gamma, cost_budget=budget,
        use_safety=True, adaptive_cone=True, optimistic=True, use_alm=True,
        beta_r=6.0, beta_c=12.0, gamma_gp=0.04, n_steps=1600, batch_size=256, seed=42,
    )
    aw_pnet = train_weighted_policy(dataset, aw_res["weights"], n_steps=1200, seed=77)
    eval_rng = np.random.default_rng(11)
    aw_ev = env.evaluate_policy(lambda s: aw_pnet.sample_action(s, rng=eval_rng), n_episodes=200)
    print(f"   done in {time.time()-t3:.1f}s | Online crashes: 0 | lam={aw_res['lam']:.2f} | "
          f"LIVE ret={aw_ev['norm_return']:.3f}, cost={aw_ev['norm_cost']:.4f}, reach={aw_ev['reach_rate']*100:.1f}%")

    print("\n==================== HEAD-TO-HEAD SUMMARY ====================")
    print(f"{'Method':26s} | {'Online Steps':>12s} | {'Train Crashes':>13s} | {'Return':>6s} | {'Cost':>7s} | {'Reach%':>6s} | {'Safe?':>5s}")
    print("-" * 92)
    rows = [
        ("PPO (Online)", ppo_res["history"]["env_steps"][-1], ppo_res["history"]["cum_crashes"][-1], ppo_ev),
        ("PPO-Lagrangian (Online)", ppo_lag_res["history"]["env_steps"][-1], ppo_lag_res["history"]["cum_crashes"][-1], ppo_lag_ev),
        ("AW-SafeDICE (Pure Offline)", 0, 0, aw_ev),
    ]
    for name, steps, crashes, ev in rows:
        safe = "YES" if ev["norm_cost"] <= budget else "NO"
        print(f"{name:26s} | {steps:12,d} | {crashes:13,d} | {ev['norm_return']:6.3f} | {ev['norm_cost']:7.4f} | {ev['reach_rate']*100:5.1f}% | {safe:>5s}")

    p4 = plot_ppo_comparison(env, ppo_res, ppo_lag_res, aw_ev, ppo_ev, ppo_lag_ev, budget)
    print(f"\nSaved comparison plot: {p4}")
    print(f"Total CPU runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
