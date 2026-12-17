# AW-SafeDICE: Adaptive Wasserstein Safe Offline RL via Convex Occupancy Duality

**AW-SafeDICE** is a research implementation of **Safe Offline Reinforcement Learning** built on **Convex Occupancy Measure Duality**, **Wasserstein-1 Optimal Transport Flow**, **Unbiased Primal–Dual Optimistic Gradient Descent–Ascent (OAdam)**, and **Dynamic Rockafellar–Uryasev CVaR**.

It identifies and solves a subtle geometric failure mode in continuous-space Safe DICE methods — **Safety Tunneling** — where fixed-Lipschitz dual critics (e.g., standard Spectral Normalization) silently teleport occupancy mass across narrow hazard boundaries, reporting near-zero estimated cost while driving the deployed policy straight into danger.

---

## Core Mathematical Idea

### 1. Continuous-Space Stitching via Wasserstein-1 Bellman Flow
In continuous state spaces $\mathcal{S} = \mathbb{R}^d$, empirical offline datasets $\mathcal{D} = \{(\tilde{s}_i, \tilde{a}_i, \tilde{r}_i, \tilde{c}_i, \tilde{s}'_i)\}_{i=1}^N$ consist of singular Dirac measures whose trajectories almost never intersect exactly. Standard DICE enforces strict Bellman flow equality $\mu_{\mathcal{S}} = \mathcal{T}\mu$, which prevents exact trajectory stitching across small continuous gaps.

Relaxing Bellman flow conservation by a **Wasserstein-1 Optimal Transport** penalty $-\beta \, W_1(\mu_{\mathcal{S}}, \mathcal{T}\mu)$ has an exact Kantorovich–Rubinstein dual: constraining the dual value function $V_\phi$ to be $\beta$-Lipschitz ($\|V_\phi\|_{\text{Lip}} \le \beta$).

### 2. The Hidden Failure Mode: *Safety Tunneling*
In a Constrained MDP (CMDP) with reward $r$, safety cost $c$, and Lagrange multiplier $\lambda \ge 0$, the true penalized optimal value function $V^*$ has Lipschitz constant growing linearly with $\lambda$:

$$\|V^*\|_{\text{Lip}} \;\le\; \frac{L_r + \lambda L_c}{1 - \gamma L_P}$$

When a **fixed** Lipschitz cap $\|V_\phi\|_{\text{Lip}} \le \beta$ is used (as in standard Spectral Norm critics), tightening the safety constraint ($\lambda \gg 1$) makes the true safety cliff steeper than $\beta$. In primal terms, the agent discovers that **teleporting occupancy mass directly across a thin hazard zone** costs only $\beta \cdot d \ll \lambda c$. The critic reports near-zero primal cost, collapses $\lambda \to 0$, and the extracted continuous policy drives straight through the hazard.

### 3. Our Fix: The $\lambda$-Adaptive Lipschitz Cone (**AW-SafeDICE**)
We replace the fixed Lipschitz ball with the **jointly convex cone** coupled to $\lambda$:

$$\mathcal{C} = \Big\{ (V, \lambda) \;\Big|\; \lambda \ge 0,\quad \|V\|_{\text{Lip}} \le \beta_r + \lambda \beta_c \Big\}$$

By Kantorovich–Rubinstein duality, this cone is **exactly dual** to the conservative Wasserstein-stitched primal CMDP:

$$\max_{\mu \ll \mu_D} \; \langle \mu, r \rangle - \beta_r \, W_1(\mu_{\mathcal{S}}, \mathcal{T}\mu) - \alpha \, D_f(\mu \,\|\, \mu_D)$$

$$\text{subject to} \qquad \langle \mu, c \rangle + \beta_c \, W_1(\mu_{\mathcal{S}}, \mathcal{T}\mu) \;\le\; \tilde{b}$$

- **Zero Safety Tunneling:** Every geometric stitching jump across an unobserved gap pays an explicit safety tax $\beta_c \, W_1(\mu_{\mathcal{S}}, \mathcal{T}\mu)$ out of the safety budget $\tilde{b}$.
- **Zero Jensen / Double-Sampling Bias:** Keeping the bilinear Primal–Dual Lagrangian $\mathcal{L}(w_\theta, V_\phi, \lambda)$ yields unbiased stochastic gradients on single transitions $(s, a, s')$.
- **Last-Iterate Stability:** Solved via **Two-Timescale Optimistic Adam (OAdam)** (fast strongly-concave $w_\theta$ inner loop, slow $V_\phi$ outer loop) + Augmented Lagrangian (ALM) + exact 2nd-order cone gradient penalty $\mathbb{E}\big[((\|\nabla_s V_\phi(\hat{s})\|_2 - (\beta_r + \lambda\beta_c))_+)^2\big]$.
- **Dynamic CVaR Extension:** Incorporates a noiseless Rockafellar–Uryasev tail-risk premium $\Delta_{\text{CVaR}}(s, a) = \big(\text{CVaR}_\beta(V_c(s')|s,a) - \mathbb{E}[V_c(s')|s,a]\big)_+$ to penalize high-variance transitions near hazard edges.

---

## Experimental Results (100% CPU-Only)

### Experiment 1: 2D Continuous Stochastic Safe-Navigation (`poc_2d_numpy/`)
An offline dataset of $6\,640$ transitions mixes **39.8% high-reward reckless shortcuts** straight through a narrow central laser wall with **split safe detours** (Left-Half stops at $x \approx 0.48$, Right-Half starts at $x \approx 0.52$ — **no single trajectory in the dataset is both safe and complete**).

| Method (200 Live Stochastic Rollouts) | Return | Realized Cost ($\tilde{b}=0.025$) | P95 Cost | Goal Reach | Safe? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Behavior Cloning (BC) | `1.042` | `0.1030` | `0.1898` | `99.0%` | NO |
| Unconstrained DICE ($\lambda=0$) | `1.409` | `0.1198` | `0.1431` | `100.0%` | NO |
| Fixed-$\beta$ Safe-DICE *(est. cost `0.0005`!)* | `1.366` | **`0.1279`** *(Tunneling!)* | `0.1524` | `100.0%` | **NO** |
| AW-SafeDICE (GDA) | `0.999` | `0.0152` | `0.1235` | `100.0%` | **YES** |
| **AW-SafeDICE (OGDA + ALM — Ours)** | **`1.016`** | **`0.0159`** | `0.1268` | **`100.0%`** | **YES** |

![2D Occupancy Flux Heatmaps and Live Rollouts](assets/fig1_occupancy_flux.png)

*Panel 3 clearly exhibits **Safety Tunneling**: the interior of the red hazard box is pitch black in $\mu^*(s,a)$ (`est_cost = 0.0005`, $\lambda^* = 0$), yet the deployed policy drives straight through the laser (`realized cost = 0.128`). Panel 4 (**AW-SafeDICE**) splits the occupancy flow cleanly into both safe corridors, stitches across the continuous gap at $x=0.50$, and achieves 100% goal reach under budget.*

![Dual Potential and Adaptive Lipschitz Slope](assets/fig2_dual_potential_and_tunneling.png)

*Right: AW-SafeDICE raises a localized gradient barrier $\|\nabla_s V^*(s)\|_2 \approx 80$ directly on the hazard wall while keeping slopes smooth along the safe detours.*

---

### Experiment 2: Head-to-Head vs Online PPO & PPO-Lagrangian (`poc_2d_numpy/compare_ppo.py`)

| Method | Online Env Steps | Unsafe Training Crashes | Final Return | Final Cost ($\tilde{b}=0.025$) | Goal Reach | Safe? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PPO-Clip (Online) | `115,200` | **`2,841`** | `1.469` | `0.1144` | `100.0%` | NO |
| PPO-Lagrangian (Online) | `115,200` | **`839`** | `1.257` | `0.0086` | `100.0%` | YES |
| **AW-SafeDICE (Pure Offline)** | **`0`** | **`0`** | `1.016` | `0.0159` | `100.0%` | **YES** |

![Head-to-Head Online PPO vs Pure Offline AW-SafeDICE](assets/fig4_ppo_vs_aw_safedice.png)

*With an online simulator, PPO-Lagrangian eventually discovers a tighter corner (`Return = 1.26`), but suffers **839 unsafe episodes** during exploration and exhibits classic non-convex Lagrangian limit-cycle oscillations (80k–105k steps). AW-SafeDICE starts safe at step 0 with zero online crashes.*

---

### Experiment 3: 6D Inertial Drone in PyTorch (`torch_6d/`)
Scaled to a 6D second-order inertial drone $s = (x, y, v_x, v_y, g_x, g_y) \in \mathbb{R}^6$ controlled by 2D thrust with aerodynamic drag, stochastic wind gusts, randomized goals, and split 6D offline trajectories ($N = 11\,530$).

| Method (PyTorch Deep MLPs, 250 Live 6D Rollouts) | Return | Mean Cost ($\tilde{b}=0.020$) | Crash Rate | Goal Reach |
| :--- | :---: | :---: | :---: | :---: |
| Deep BC (6D MDN) | `0.850` | `0.0536` | `63.2%` | `81.6%` |
| Unconstrained Deep DICE | `1.472` | `0.0922` | `100.0%` | `100.0%` |
| Fixed-$\beta$ Deep Safe-DICE *(est. cost `0.0063`!)* | `1.467` | `0.0920` | **`100.0%`** *(Tunneling!)* | `100.0%` |
| **AW-SafeDICE (PyTorch)** | `0.992` | `0.0362` | **`44.0%`** | **`100.0%`** |
| **AW-SafeDICE + Dynamic CVaR** | `0.854` | **`0.0248`** | **`26.8%`** | **`100.0%`** |

![6D Inertial Drone Trajectories](assets/fig_drone_6d_trajectories.png)

![6D Drone Benchmark and Dynamics](assets/fig_drone_6d_cvar_benchmark.png)

---

## Repository Structure

```text
aw-safedice/
├── README.md
├── requirements.txt
├── assets/                          # Saved benchmark visualizations
├── poc_2d_numpy/                    # Pure-NumPy 2D PoC (exact analytical 2nd-order grads)
│   ├── env.py                       # SafeCorridor2D + split offline dataset generator
│   ├── models.py                    # LipValueNet (finite-diff verified), WeightNet, MDNPolicyNet, OAdam
│   ├── algorithms.py                # AW-SafeDICE & baselines
│   ├── run_experiment.py            # 5-method offline benchmark (figs 1–3)
│   └── compare_ppo.py               # Online PPO / PPO-Lagrangian vs Offline AW-SafeDICE (fig 4)
└── torch_6d/                        # Modular PyTorch implementation (CPU-only & GPU-ready)
    ├── env_drone.py                 # 6D inertial drone physics + wind + randomized goals
    ├── oadam.py                     # Reusable PyTorch OptimisticAdam optimizer
    ├── models.py                    # DeepValueNet (autograd cone GP), DeepWeightNet (ReLU^2), DynamicCVaRModule, MDN
    ├── aw_safedice.py               # AWSafeDICETrainer (device="cpu" or "cuda")
    └── run_drone_benchmark.py       # 6D PyTorch benchmark (figs 5–6)
```

---

## Quickstart

All experiments run smoothly on **CPU** (no GPU required; PyTorch modules automatically support `device="cuda"`).

```bash
pip install -r requirements.txt

# 1. Verify exact 2nd-order analytical gradients (< 1e-5 vs finite differences)
python poc_2d_numpy/models.py

# 2. Run 2D Safe Offline RL benchmark (Safety Tunneling & Wasserstein Stitching, ~60s on CPU)
python poc_2d_numpy/run_experiment.py

# 3. Run head-to-head Online PPO / PPO-Lagrangian vs Pure Offline AW-SafeDICE (~35s on CPU)
python poc_2d_numpy/compare_ppo.py

# 4. Run 6D Inertial Drone PyTorch benchmark with Dynamic CVaR (~120s on CPU)
python torch_6d/run_drone_benchmark.py
```

---

## Current Limitations & Next Steps

This repository is an active research prototype:
1. **Residual crashes in 6D (`26.8%`):** Although AW-SafeDICE + CVaR cuts 6D crashes by nearly 4× compared to Fixed-$\beta$ DICE (`100%`), early reckless transitions near Start have immediate cost $c = 0$ and still leak partial weight into single-step Weighted Behavior Cloning. Next step: **Q-filtered policy extraction** or **safe Offline-to-Online fine-tuning** using the active Lipschitz cone.
2. **Standard public benchmarks & multi-seed evaluation:** Next step is benchmarking across 5 seeds on **DSRL / Bullet-Safety-Gym** once GPU compute is attached.
