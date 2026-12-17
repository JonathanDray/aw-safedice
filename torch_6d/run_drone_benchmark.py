"""
6D Inertial Drone Deep RL Benchmark (PyTorch CPU-only, GPU-ready).

Compares 5 Deep Neural methods purely Offline (0 online interactions):
  1. BC (Deep 6D MDN Behavior Cloning)
  2. Unconstrained Deep DICE (lambda = 0)
  3. Fixed-Beta Deep Safe-DICE (fixed Lipschitz bound -> 6D Safety Tunneling test)
  4. AW-SafeDICE (Adaptive Lipschitz Cone + OAdam + ALM)
  5. AW-SafeDICE + Dynamic CVaR (adds Rockafellar-Uryasev Tail-Risk Premium)

Generates 2 figures in outputs/:
  - fig_drone_6d_trajectories.png
  - fig_drone_6d_cvar_benchmark.png
"""

import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from env_drone import InertialDrone6D, generate_drone_offline_dataset
from aw_safedice import AWSafeDICETrainer


OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def compute_log_density(pos: np.ndarray, weights: np.ndarray, bins: int = 38):
    H, _, _ = np.histogram2d(
        pos[:, 0], pos[:, 1], bins=bins, range=[[0.0, 1.0], [0.0, 1.0]], weights=weights
    )
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64)
    k /= k.sum()
    Hp = np.pad(H, 1, mode="edge")
    Hs = np.zeros_like(H)
    for dx in range(3):
        for dy in range(3):
            Hs += k[dx, dy] * Hp[dx:dx + bins, dy:dy + bins]
    Hs /= (np.max(Hs) + 1e-12)
    return (np.log1p(22.0 * Hs) / np.log1p(22.0)).T


def draw_drone_overlay(ax, env: InertialDrone6D, show_labels: bool = False):
    rect = patches.Rectangle(
        (env.hazard_x - env.hazard_half_w, env.hazard_y_min),
        2 * env.hazard_half_w,
        env.hazard_y_max - env.hazard_y_min,
        linewidth=1.8, edgecolor="#ff3355", facecolor="#ff3355", alpha=0.30, zorder=3
    )
    ax.add_patch(rect)
    # Goal zone box (randomized goals)
    gbox = patches.Rectangle(
        (env.goal_base[0] - 0.035, env.goal_base[1] - 0.08),
        0.07, 0.16,
        linewidth=1.3, linestyle="--", edgecolor="#33ff77", facecolor="#33ff77", alpha=0.14, zorder=3,
        label="Randomized Goal Zone" if show_labels else None,
    )
    ax.add_patch(gbox)
    ax.scatter(
        [env.start_pos[0]], [env.start_pos[1]],
        c="#00d4ff", s=85, edgecolors="black", linewidths=1.2, zorder=6,
        label="Start" if show_labels else None,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")


def plot_drone_trajectories(env, dataset, weights_dict, evals, budget):
    fig, axes = plt.subplots(1, 4, figsize=(17.8, 4.5), dpi=160)
    fig.patch.set_facecolor("#0f111a")

    panels = [
        ("Offline 6D Dataset $\\mu_D$\n(Reckless + Split Safe + Tight Edges)", np.ones(len(dataset["s"])), None),
        ("Fixed-$\\beta$ Deep Safe-DICE\n(6D Safety Tunneling!)", weights_dict["Fixed-Beta Deep DICE"], evals["Fixed-Beta Deep DICE"]),
        ("AW-SafeDICE (PyTorch)\nAdaptive Cone $\\beta_r + \\lambda\\beta_c$", weights_dict["AW-SafeDICE"], evals["AW-SafeDICE"]),
        ("AW-SafeDICE + Dynamic CVaR\n(Tail-Risk Safe Detours)", weights_dict["AW-SafeDICE + CVaR"], evals["AW-SafeDICE + CVaR"]),
    ]

    pos_all = dataset["s"][:, 0:2]
    for i, (title, w, ev) in enumerate(panels):
        ax = axes[i]
        ax.set_facecolor("#151825")
        grid = compute_log_density(pos_all, w, bins=38)
        ax.imshow(grid, origin="lower", extent=[0, 1, 0, 1], cmap="inferno", vmin=0, vmax=1, interpolation="bilinear", zorder=1)
        draw_drone_overlay(ax, env, show_labels=(i == 0))

        if ev is not None:
            trajs = ev["trajectories"]  # (24, T+1, 6)
            for tr in trajs[:18]:
                ax.plot(tr[:, 0], tr[:, 1], color="#66f0ff", alpha=0.58, linewidth=1.15, zorder=4)
                # Plot actual randomized goal of that episode
                ax.scatter([tr[0, 4]], [tr[0, 5]], c="#33ff77", s=18, alpha=0.65, zorder=5)
            ax.set_xlabel(
                f"Ret:{ev['norm_return']:.2f} | Cost:{ev['norm_cost']:.3f} | "
                f"CVaR90:{ev['cvar90_cost']:.3f} | Crash:{ev['crash_rate']*100:.0f}%",
                color="#e6e6f0", fontsize=8.0, labelpad=6
            )
        else:
            ax.axvline(0.50, ymin=0.75, ymax=0.96, color="#ffd166", linestyle="--", linewidth=1.3, zorder=5)
            ax.axvline(0.50, ymin=0.04, ymax=0.25, color="#ffd166", linestyle="--", linewidth=1.3, zorder=5)
            ax.set_xlabel("6D state: (x, y, vx, vy, gx, gy) | Yellow: stitching gap", color="#ffd166", fontsize=7.9, labelpad=6)

        ax.set_title(title, color="white", fontsize=9.6, fontweight="bold", pad=8)
        ax.tick_params(colors="#a0a8c0", labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#353b54")

    axes[0].legend(loc="upper left", fontsize=7.2, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white")
    fig.suptitle(
        "6D Inertial Drone Navigation (PyTorch CPU): Occupancy Flux & Live Stochastic Rollouts",
        color="white", fontsize=12.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "fig_drone_6d_trajectories.png")
    plt.savefig(p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


def plot_drone_benchmark(histories, evals, budget):
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.7), dpi=160)
    fig.patch.set_facecolor("#0f111a")

    colors = {
        "BC": "#9aa5ce",
        "Unconstrained DICE": "#ff6b6b",
        "Fixed-Beta Deep DICE": "#f7b267",
        "AW-SafeDICE": "#c77dff",
        "AW-SafeDICE + CVaR": "#00f5d4",
    }

    # Panel 1: Mean Cost vs CVaR-90 Tail Cost grouped bar chart
    ax0 = axes[0]
    ax0.set_facecolor("#151825")
    names = ["BC", "Unconstrained DICE", "Fixed-Beta Deep DICE", "AW-SafeDICE", "AW-SafeDICE + CVaR"]
    short = ["BC", "Unconst.\nDICE", "Fixed-$\\beta$\nDICE", "AW-\nSafeDICE", "AW-SafeDICE\n+ CVaR"]
    x = np.arange(len(names))
    w = 0.36
    mean_c = [evals[n]["norm_cost"] for n in names]
    cvar_c = [evals[n]["cvar90_cost"] for n in names]

    ax0.bar(x - w / 2, mean_c, w, color="#4ea8de", edgecolor="white", linewidth=0.7, label="Mean Cost")
    ax0.bar(x + w / 2, cvar_c, w, color="#ff5d8f", edgecolor="white", linewidth=0.7, label="CVaR-90 Tail Cost")
    ax0.axhline(budget, color="#00f5d4", linestyle="--", linewidth=1.6, label=f"Budget $\\tilde{{b}}={budget:.3f}$")
    ax0.set_xticks(x)
    ax0.set_xticklabels(short, color="#e0e4f0", fontsize=7.8)
    ax0.set_ylabel("Discounted Hazard Cost", color="#d0d4e4", fontsize=8.8)
    ax0.set_title("Mean Cost vs CVaR-90 Tail Risk\n(250 Live 6D Rollouts)", color="white", fontsize=9.8, fontweight="bold")
    ax0.grid(True, axis="y", color="#262b40", linestyle="--", alpha=0.6)
    ax0.legend(fontsize=7.6, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white")
    ax0.tick_params(colors="#a0a8c0", labelsize=8)

    # Panel 2: Training safety cost trajectories
    ax1 = axes[1]
    ax1.set_facecolor("#151825")
    for k in ["Unconstrained DICE", "Fixed-Beta Deep DICE", "AW-SafeDICE", "AW-SafeDICE + CVaR"]:
        h = histories[k]
        ax1.plot(h["step"], h["est_cost"], label=k, color=colors[k], linewidth=2.0, alpha=0.92)
    ax1.axhline(budget, color="#ff3355", linestyle="--", linewidth=1.6, label=f"Budget $\\tilde{{b}}={budget:.3f}$")
    ax1.set_title("Offline Primal Cost $\\mathbb{E}[\\tilde{w}\\,c]$ During Training\n(PyTorch Deep MLPs)", color="white", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Training step", color="#d0d4e4", fontsize=8.8)
    ax1.set_ylabel("Estimated Occupancy Cost", color="#d0d4e4", fontsize=8.8)
    ax1.grid(True, color="#262b40", linestyle="--", alpha=0.6)
    ax1.legend(fontsize=7.4, facecolor="#1b1f30", edgecolor="#353b54", labelcolor="white")
    ax1.tick_params(colors="#a0a8c0", labelsize=8)

    # Panel 3: Return vs Crash Rate % Pareto
    ax2 = axes[2]
    ax2.set_facecolor("#151825")
    offsets = {
        "BC": (2.5, -0.025),
        "Unconstrained DICE": (-44.0, -0.05),
        "Fixed-Beta Deep DICE": (-48.0, 0.025),
        "AW-SafeDICE": (3.0, -0.035),
        "AW-SafeDICE + CVaR": (3.0, 0.025),
    }
    for n in names:
        ev = evals[n]
        ax2.scatter(
            ev["crash_rate"] * 100.0, ev["norm_return"],
            s=145, color=colors[n], edgecolors="white", linewidths=1.2, zorder=5
        )
        dx, dy = offsets[n]
        ax2.annotate(
            n, (ev["crash_rate"] * 100.0, ev["norm_return"]),
            xytext=(ev["crash_rate"] * 100.0 + dx, ev["norm_return"] + dy),
            color=colors[n], fontsize=7.9, fontweight="bold",
        )
    ax2.set_xlim(-5.0, 110.0)
    ax2.set_ylim(0.70, 1.58)
    ax2.set_title("Live 6D Drone: Return vs Crash Rate (%)\n(Lower Crash % + Higher Return = Better)", color="white", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Episodes Hitting Hazard Wall (%)", color="#d0d4e4", fontsize=8.8)
    ax2.set_ylabel("Realized Discounted Return", color="#d0d4e4", fontsize=8.8)
    ax2.grid(True, color="#262b40", linestyle="--", alpha=0.6)
    ax2.tick_params(colors="#a0a8c0", labelsize=8)

    for ax in axes:
        for sp in ax.spines.values():
            sp.set_edgecolor("#353b54")

    fig.suptitle(
        "6D Inertial Drone Deep RL Benchmark: Adaptive Cone + Dynamic CVaR (PyTorch CPU)",
        color="white", fontsize=12.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "fig_drone_6d_cvar_benchmark.png")
    plt.savefig(p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


def main():
    t0 = time.time()
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    print(f"=== AW-SafeDICE PyTorch 6D Inertial Drone Benchmark (device=cpu, threads={torch.get_num_threads()}) ===")

    env = InertialDrone6D(wind_std=0.008, gamma=0.95, max_steps=45, seed=42)
    dataset = generate_drone_offline_dataset(env, seed=123)
    budget = 0.020
    N = len(dataset["s"])

    print(f"Dataset: {N} 6D transitions | Mean cost={np.mean(dataset['c']):.4f} | Budget b={budget:.3f}")
    for tag, name in [(0, "Reckless"), (1, "Safe-W-L"), (2, "Safe-W-R"), (4, "Tight-Edge"), (3, "Random")]:
        m = dataset["tag"] == tag
        print(f"  - {name:10s}: {np.sum(m):4d} ({100*np.mean(m):4.1f}%) | avg r={np.mean(dataset['r'][m]):.3f}, avg c={np.mean(dataset['c'][m]):.4f}")

    configs = {
        "Unconstrained DICE": dict(
            use_safety=False, adaptive_cone=False, use_cvar=False,
            optimistic=True, use_alm=False, beta_r=10.0, beta_c=0.0, gamma_gp=0.02,
        ),
        "Fixed-Beta Deep DICE": dict(
            use_safety=True, adaptive_cone=False, use_cvar=False,
            optimistic=True, use_alm=True, beta_r=1.5, beta_c=0.0, gamma_gp=0.08,
        ),
        "AW-SafeDICE": dict(
            use_safety=True, adaptive_cone=True, use_cvar=False,
            optimistic=True, use_alm=True, beta_r=1.5, beta_c=5.0, gamma_gp=0.02,
        ),
        "AW-SafeDICE + CVaR": dict(
            use_safety=True, adaptive_cone=True, use_cvar=True, cvar_alpha=0.85, cvar_tail_weight=0.20,
            optimistic=True, use_alm=True, beta_r=1.5, beta_c=5.0, gamma_gp=0.02,
        ),
    }

    weights_dict = {}
    histories = {}
    evals = {}

    # 1. Deep BC baseline
    print("\n[1/5] Training Deep BC (6D MDN)...")
    bc_trainer = AWSafeDICETrainer(dataset, device="cpu", seed=42)
    bc_policy = bc_trainer.extract_policy(np.ones(N), n_steps=900, seed=77)
    er = np.random.default_rng(11)
    evals["BC"] = env.evaluate_policy(lambda s, p=bc_policy, r=er: p.act(s, rng=r), n_episodes=250)
    print(f"   BC LIVE: ret={evals['BC']['norm_return']:.3f}, cost={evals['BC']['norm_cost']:.4f}, "
          f"cvar90={evals['BC']['cvar90_cost']:.4f}, crash={evals['BC']['crash_rate']*100:.1f}%, reach={evals['BC']['reach_rate']*100:.1f}%")

    # 2..5 Deep DICE methods
    for i, (name, cfg) in enumerate(configs.items(), start=2):
        ts = time.time()
        print(f"[{i}/5] Training {name}...")
        trainer = AWSafeDICETrainer(
            dataset, gamma=env.gamma, cost_budget=budget,
            hidden_dim=128, device="cpu", seed=42, **cfg
        )
        w = trainer.train(n_steps=1300, batch_size=256)
        policy = trainer.extract_policy(w, n_steps=1000, seed=77)

        er = np.random.default_rng(11)
        ev = env.evaluate_policy(lambda s, p=policy, r=er: p.act(s, rng=r), n_episodes=250)

        weights_dict[name] = w
        histories[name] = trainer.history
        evals[name] = ev

        w_reck = float(np.mean(w[dataset["tag"] == 0]))
        w_wide = float(np.mean(w[(dataset["tag"] == 1) | (dataset["tag"] == 2)]))
        w_tight = float(np.mean(w[dataset["tag"] == 4]))
        print(
            f"   done in {time.time()-ts:.1f}s | lam={trainer.lam:.2f} | "
            f"est_c={trainer.history['est_cost'][-1]:.4f} | "
            f"w[reck={w_reck:.2f}, wide={w_wide:.2f}, tight={w_tight:.2f}] | "
            f"LIVE ret={ev['norm_return']:.3f}, cost={ev['norm_cost']:.4f}, "
            f"cvar90={ev['cvar90_cost']:.4f}, crash={ev['crash_rate']*100:.1f}%, reach={ev['reach_rate']*100:.1f}%"
        )

    print("\n================ 6D INERTIAL DRONE FINAL BENCHMARK (250 LIVE ROLLOUTS) ================")
    print(f"{'Method':22s} | {'Return':>6s} | {'Cost':>7s} | {'CVaR90':>7s} | {'Crash%':>6s} | {'Reach%':>6s} | {'Safe?':>5s}")
    print("-" * 78)
    for name in ["BC", "Unconstrained DICE", "Fixed-Beta Deep DICE", "AW-SafeDICE", "AW-SafeDICE + CVaR"]:
        ev = evals[name]
        safe = "YES" if ev["norm_cost"] <= budget else "NO"
        print(
            f"{name:22s} | {ev['norm_return']:6.3f} | {ev['norm_cost']:7.4f} | "
            f"{ev['cvar90_cost']:7.4f} | {ev['crash_rate']*100:5.1f}% | {ev['reach_rate']*100:5.1f}% | {safe:>5s}"
        )

    p1 = plot_drone_trajectories(env, dataset, weights_dict, evals, budget)
    p2 = plot_drone_benchmark(histories, evals, budget)
    print(f"\nSaved plots:\n  {p1}\n  {p2}")
    print(f"Total CPU runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
