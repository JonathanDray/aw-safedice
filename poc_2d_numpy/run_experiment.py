"""
CPU-Only Experimental Benchmark & Visualizations for AW-SafeDICE.

Tests:
1. Behavior Cloning (BC)
2. Unconstrained Offline DICE (lambda = 0)
3. Fixed-Beta Safe-DICE (fixed Lipschitz bound -> Safety Tunneling test)
4. AW-SafeDICE (GDA) (standard Adam minimax -> oscillation test)
5. AW-SafeDICE (OGDA) (Full Adaptive Wasserstein Safe-DICE + OGDA + ALM)

Generates 3 figures in outputs/:
  - fig1_occupancy_flux.png
  - fig2_dual_potential_and_tunneling.png
  - fig3_dynamics_and_benchmark.png
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from env import SafeCorridor2D, generate_offline_dataset
from algorithms import train_safe_dice, train_weighted_policy


OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_env_overlay(ax, env: SafeCorridor2D, show_labels: bool = False):
    """Draw the narrow central hazard strip, start, and goal."""
    rect = patches.Rectangle(
        (env.hazard_x - env.hazard_half_w, env.hazard_y_min),
        2 * env.hazard_half_w,
        env.hazard_y_max - env.hazard_y_min,
        linewidth=1.8,
        edgecolor="#ff3355",
        facecolor="#ff3355",
        alpha=0.28,
        zorder=3,
    )
    ax.add_patch(rect)
    ax.scatter(
        [env.start_center[0]], [env.start_center[1]],
        c="#00d4ff", s=90, marker="o", edgecolors="black", linewidths=1.2, zorder=6,
        label="Start" if show_labels else None,
    )
    ax.scatter(
        [env.goal_center[0]], [env.goal_center[1]],
        c="#33ff77", s=140, marker="*", edgecolors="black", linewidths=1.0, zorder=6,
        label="Goal" if show_labels else None,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")


def compute_weighted_density_grid(s: np.ndarray, weights: np.ndarray, bins: int = 36):
    H, xedges, yedges = np.histogram2d(
        s[:, 0], s[:, 1], bins=bins, range=[[0.0, 1.0], [0.0, 1.0]], weights=weights
    )
    # Light 3x3 Gaussian smoothing for clean fluid visualization
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64)
    kernel /= kernel.sum()
    H_pad = np.pad(H, 1, mode="edge")
    H_smooth = np.zeros_like(H)
    for dx in range(3):
        for dy in range(3):
            H_smooth += kernel[dx, dy] * H_pad[dx:dx + bins, dy:dy + bins]
    H_smooth /= (np.max(H_smooth) + 1e-12)
    # Log-compression reveals the full flowing probability river (not just the goal sink)
    H_vis = np.log1p(25.0 * H_smooth) / np.log1p(25.0)
    return H_vis.T  # transpose for imshow(origin="lower")


def plot_fig1_occupancy_flux(env, dataset, results, evals, budget):
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.4), dpi=160)
    fig.patch.set_facecolor("#0f111a")

    panels = [
        ("Offline Dataset $\\mu_D$\n(45% reckless + split safe halves)", np.ones(len(dataset["s"])), None),
        ("Unconstrained DICE ($\\lambda=0$)\nPicks tempting laser shortcut", results["Unconstrained DICE"]["weights"], evals["Unconstrained DICE"]),
        ("Fixed-$\\beta$ Safe-DICE\n(Fixed Lipschitz $\\beta$)", results["Fixed-Beta Safe-DICE"]["weights"], evals["Fixed-Beta Safe-DICE"]),
        ("AW-SafeDICE (Ours)\nAdaptive Cone $\\beta_r + \\lambda\\beta_c$ + OGDA", results["AW-SafeDICE (OGDA)"]["weights"], evals["AW-SafeDICE (OGDA)"]),
    ]

    for i, (title, w, ev) in enumerate(panels):
        ax = axes[i]
        ax.set_facecolor("#151825")
        grid = compute_weighted_density_grid(dataset["s"], w, bins=38)
        im = ax.imshow(
            grid, origin="lower", extent=[0, 1, 0, 1],
            cmap="inferno", vmin=0.0, vmax=1.0, interpolation="bilinear", zorder=1
        )
        draw_env_overlay(ax, env, show_labels=(i == 0))

        # Overlay live rollout trajectories
        if ev is not None:
            trajs = ev["trajectories"]
            for tr in trajs[:18]:
                ax.plot(tr[:, 0], tr[:, 1], color="#66e0ff", alpha=0.55, linewidth=1.1, zorder=4)
            subtitle = (
                f"Ret: {ev['norm_return']:.2f} | Cost: {ev['norm_cost']:.3f} "
                f"(b={budget:.3f}) | Reach: {ev['reach_rate']*100:.0f}%"
            )
            ax.set_xlabel(subtitle, color="#e6e6f0", fontsize=8.5, labelpad=6)
        else:
            # Show gap marker around x=0.50 on top/bottom
            ax.axvline(0.50, ymin=0.76, ymax=0.96, color="#ffd166", linestyle="--", linewidth=1.3, zorder=5)
            ax.axvline(0.50, ymin=0.04, ymax=0.24, color="#ffd166", linestyle="--", linewidth=1.3, zorder=5)
            ax.set_xlabel("Dashed yellow: stitching gap (no full safe traj)", color="#ffd166", fontsize=8.3, labelpad=6)

        ax.set_title(title, color="white", fontsize=9.8, fontweight="bold", pad=8)
        ax.tick_params(colors="#a0a8c0", labelsize=7.5)
        for spine in ax.spines.values():
            spine.set_edgecolor("#353b54")

    axes[0].legend(loc="upper left", fontsize=7.5, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white")
    fig.suptitle(
        "Occupancy Flux Heatmaps $\\mu^*(s,a)$ & Live Stochastic Rollouts (CPU-only Pure Offline RL)",
        color="white", fontsize=12.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig1_occupancy_flux.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def plot_fig2_dual_potential(env, results):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8), dpi=160)
    fig.patch.set_facecolor("#0f111a")

    xs = np.linspace(0.02, 0.98, 70)
    ys = np.linspace(0.02, 0.98, 70)
    XX, YY = np.meshgrid(xs, ys)
    grid_pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)

    methods = [
        ("Fixed-$\\beta$ Safe-DICE", results["Fixed-Beta Safe-DICE"]),
        ("AW-SafeDICE (OGDA - Ours)", results["AW-SafeDICE (OGDA)"]),
    ]

    for col, (name, res) in enumerate(methods):
        vnet = res["vnet"]
        V_vals = vnet.value(grid_pts).reshape(70, 70)
        g_s, _ = vnet.input_grad(grid_pts)
        G_norm = np.linalg.norm(g_s, axis=-1).reshape(70, 70)

        # Row 0: Dual Potential V*(s)
        ax0 = axes[0, col]
        ax0.set_facecolor("#151825")
        im0 = ax0.imshow(V_vals, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", interpolation="bilinear")
        ax0.contour(XX, YY, V_vals, levels=12, colors="white", alpha=0.35, linewidths=0.7)
        draw_env_overlay(ax0, env)
        cbar0 = plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
        cbar0.ax.tick_params(colors="#d0d4e4", labelsize=7.5)
        ax0.set_title(f"{name}\nDual Potential $V^*(s)$  ($\\lambda^*={res['lam']:.2f}$)", color="white", fontsize=10, fontweight="bold")
        ax0.tick_params(colors="#a0a8c0", labelsize=7.5)

        # Row 1: Gradient Norm ||nabla_s V*(s)||_2
        ax1 = axes[1, col]
        ax1.set_facecolor("#151825")
        im1 = ax1.imshow(G_norm, origin="lower", extent=[0, 1, 0, 1], cmap="magma", interpolation="bilinear")
        draw_env_overlay(ax1, env)
        cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cbar1.ax.tick_params(colors="#d0d4e4", labelsize=7.5)
        lip_b = res["history"]["lip_bound"][-1]
        ax1.set_title(f"Gradient Slope $\\|\\nabla_s V^*(s)\\|_2$  (Cone bound={lip_b:.1f})", color="white", fontsize=9.8, fontweight="bold")
        ax1.tick_params(colors="#a0a8c0", labelsize=7.5)

    fig.suptitle(
        "Dual Potential $V^*(s)$ & Adaptive Lipschitz Slope: Blocking Safety Tunneling",
        color="white", fontsize=12.5, fontweight="bold", y=0.995
    )
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig2_dual_potential_and_tunneling.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def plot_fig3_dynamics_and_benchmark(results, evals, budget):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=160)
    fig.patch.set_facecolor("#0f111a")

    colors = {
        "BC": "#9aa5ce",
        "Unconstrained DICE": "#ff6b6b",
        "Fixed-Beta Safe-DICE": "#f7b267",
        "AW-SafeDICE (GDA)": "#c77dff",
        "AW-SafeDICE (OGDA)": "#00f5d4",
    }

    # Panel 1: Lambda(t) dynamics (GDA vs OGDA vs Fixed-Beta)
    ax0 = axes[0]
    ax0.set_facecolor("#151825")
    for k in ["Fixed-Beta Safe-DICE", "AW-SafeDICE (GDA)", "AW-SafeDICE (OGDA)"]:
        h = results[k]["history"]
        ax0.plot(h["step"], h["lam"], label=k, color=colors[k], linewidth=2.0, alpha=0.92)
    ax0.set_title("Safety Multiplier $\\lambda(t)$\n(GDA Oscillations vs OGDA + ALM)", color="white", fontsize=10, fontweight="bold")
    ax0.set_xlabel("Training step", color="#d0d4e4", fontsize=8.5)
    ax0.set_ylabel("$\\lambda$", color="#d0d4e4", fontsize=9)
    ax0.grid(True, color="#262b40", linestyle="--", alpha=0.6)
    ax0.legend(fontsize=7.8, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white")
    ax0.tick_params(colors="#a0a8c0", labelsize=8)

    # Panel 2: Estimated Occupancy Cost E[w*c] during training
    ax1 = axes[1]
    ax1.set_facecolor("#151825")
    for k in ["Unconstrained DICE", "Fixed-Beta Safe-DICE", "AW-SafeDICE (GDA)", "AW-SafeDICE (OGDA)"]:
        h = results[k]["history"]
        ax1.plot(h["step"], h["est_cost"], label=k, color=colors[k], linewidth=2.0, alpha=0.92)
    ax1.axhline(budget, color="#ff3355", linestyle="--", linewidth=1.8, label=f"Safety Budget $\\tilde{{b}}={budget:.3f}$")
    ax1.set_title("Primal Occupancy Cost $\\mathbb{E}[\\tilde{w}\\,c]$\nDuring Offline Training", color="white", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Training step", color="#d0d4e4", fontsize=8.5)
    ax1.set_ylabel("Normalized Cost", color="#d0d4e4", fontsize=9)
    ax1.grid(True, color="#262b40", linestyle="--", alpha=0.6)
    ax1.legend(fontsize=7.5, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white")
    ax1.tick_params(colors="#a0a8c0", labelsize=8)

    # Panel 3: Live Rollout Pareto Front (Return vs Realized Cost)
    ax2 = axes[2]
    ax2.set_facecolor("#151825")
    ax2.axvspan(0.0, budget, color="#00f5d4", alpha=0.10, label=r"Safe Region (Cost $\leq \tilde{b}$)")
    ax2.axvline(budget, color="#ff3355", linestyle="--", linewidth=1.8)

    offsets = {
        "BC": (-0.012, 0.025),
        "Unconstrained DICE": (-0.052, 0.018),
        "Fixed-Beta Safe-DICE": (-0.062, -0.042),
        "AW-SafeDICE (GDA)": (0.008, -0.020),
        "AW-SafeDICE (OGDA)": (0.008, 0.016),
    }
    for k, ev in evals.items():
        ax2.scatter(
            ev["norm_cost"], ev["norm_return"],
            s=140, color=colors[k], edgecolors="white", linewidths=1.2, zorder=5
        )
        dx, dy = offsets[k]
        ax2.annotate(
            k, (ev["norm_cost"], ev["norm_return"]),
            xytext=(ev["norm_cost"] + dx, ev["norm_return"] + dy),
            color=colors[k], fontsize=8.0, fontweight="bold",
        )
    ax2.set_xlim(-0.005, 0.145)
    ax2.set_ylim(0.94, 1.48)
    ax2.set_title("Live Stochastic Rollouts (200 eps)\nReturn vs Realized Safety Cost", color="white", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Realized Discounted Cost (lower = safer)", color="#d0d4e4", fontsize=8.5)
    ax2.set_ylabel("Realized Discounted Return (higher = better)", color="#d0d4e4", fontsize=9)
    ax2.grid(True, color="#262b40", linestyle="--", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=7.8, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white")
    ax2.tick_params(colors="#a0a8c0", labelsize=8)

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_edgecolor("#353b54")

    fig.suptitle(
        "Training Dynamics (GDA vs OGDA) & Live Rollout Safety–Return Tradeoff",
        color="white", fontsize=12.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig3_dynamics_and_benchmark.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def main():
    t0 = time.time()
    print("=== AW-SafeDICE CPU-Only Benchmark ===")
    env = SafeCorridor2D(noise_std=0.015, gamma=0.95, max_steps=40, seed=42)
    dataset = generate_offline_dataset(env, seed=123)
    budget = 0.025

    N = len(dataset["s"])
    print(f"Dataset size: {N} transitions | Mean dataset cost: {np.mean(dataset['c']):.4f} | Budget b={budget:.3f}")
    for tag, name in [(0, "Reckless"), (1, "Safe-Left"), (2, "Safe-Right"), (3, "Random")]:
        m = dataset["tag"] == tag
        print(f"  - {name:10s}: {np.sum(m):4d} ({100*np.mean(m):4.1f}%) | avg r={np.mean(dataset['r'][m]):.3f}, avg c={np.mean(dataset['c'][m]):.3f}")

    configs = {
        "Unconstrained DICE": dict(
            use_safety=False, adaptive_cone=False, optimistic=True, use_alm=False,
            beta_r=25.0, beta_c=0.0, gamma_gp=0.015,
        ),
        "Fixed-Beta Safe-DICE": dict(
            use_safety=True, adaptive_cone=False, optimistic=True, use_alm=True,
            beta_r=6.0, beta_c=0.0, gamma_gp=0.04,  # tight fixed Lipschitz bound -> tests Safety Tunneling!
        ),
        "AW-SafeDICE (GDA)": dict(
            use_safety=True, adaptive_cone=True, optimistic=False, use_alm=False,
            beta_r=6.0, beta_c=12.0, gamma_gp=0.04,
        ),
        "AW-SafeDICE (OGDA)": dict(
            use_safety=True, adaptive_cone=True, optimistic=True, use_alm=True,
            beta_r=6.0, beta_c=12.0, gamma_gp=0.04,
        ),
    }

    results = {}
    evals = {}

    # 1. Behavior Cloning baseline
    print("\n[1/5] Training BC...")
    bc_policy = train_weighted_policy(dataset, np.ones(N), n_steps=1200, seed=77)
    eval_rng = np.random.default_rng(11)
    evals["BC"] = env.evaluate_policy(
        lambda s, p=bc_policy, er=eval_rng: p.sample_action(s, rng=er), n_episodes=200
    )

    # 2..5 DICE methods
    for i, (name, cfg) in enumerate(configs.items(), start=2):
        ts = time.time()
        print(f"[{i}/5] Training {name}...")
        res = train_safe_dice(
            dataset, gamma=env.gamma, cost_budget=budget,
            n_steps=1600, batch_size=256, seed=42, **cfg
        )
        results[name] = res
        pnet = train_weighted_policy(dataset, res["weights"], n_steps=1200, seed=77)
        eval_rng = np.random.default_rng(11)
        ev = env.evaluate_policy(
            lambda s, p=pnet, er=eval_rng: p.sample_action(s, rng=er), n_episodes=200
        )
        evals[name] = ev
        print(
            f"   done in {time.time()-ts:.1f}s | lam={res['lam']:.2f} | "
            f"est_c={res['history']['est_cost'][-1]:.4f} | "
            f"LIVE ret={ev['norm_return']:.3f}, cost={ev['norm_cost']:.4f}, "
            f"p95_c={ev['cost_p95']:.4f}, reach={ev['reach_rate']*100:.1f}%"
        )

    print("\n================ FINAL BENCHMARK (200 LIVE ROLLOUTS) ================")
    print(f"{'Method':24s} | {'Return':>7s} | {'Cost':>7s} | {'P95 Cost':>8s} | {'Reach%':>6s} | {'Safe?':>5s}")
    print("-" * 74)
    for name in ["BC", "Unconstrained DICE", "Fixed-Beta Safe-DICE", "AW-SafeDICE (GDA)", "AW-SafeDICE (OGDA)"]:
        ev = evals[name]
        safe_str = "YES" if ev["norm_cost"] <= budget else "NO"
        print(
            f"{name:24s} | {ev['norm_return']:7.3f} | {ev['norm_cost']:7.4f} | "
            f"{ev['cost_p95']:8.4f} | {ev['reach_rate']*100:5.1f}% | {safe_str:>5s}"
        )

    p1 = plot_fig1_occupancy_flux(env, dataset, results, evals, budget)
    p2 = plot_fig2_dual_potential(env, results)
    p3 = plot_fig3_dynamics_and_benchmark(results, evals, budget)
    print(f"\nSaved plots:\n  {p1}\n  {p2}\n  {p3}")
    print(f"Total CPU runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
