"""
Implementations of AW-SafeDICE (Adaptive Wasserstein Safe-DICE) and Baselines:
1. Behavior Cloning (BC)
2. Unconstrained Offline DICE (lambda = 0)
3. Fixed-Beta Safe-DICE (fixed Lipschitz bound ||nabla V|| <= beta_r -> tests Safety Tunneling)
4. AW-SafeDICE (GDA) (adaptive cone, standard Adam minimax -> tests GDA oscillation)
5. AW-SafeDICE (OGDA) (our full algorithm: adaptive cone + Unbiased Primal-Dual OAdam + ALM)
"""

import numpy as np
from models import LipValueNet, WeightNet, MDNPolicyNet, AdamOptimizer


def train_safe_dice(
    dataset: dict,
    gamma: float = 0.95,
    cost_budget: float = 0.025,
    use_safety: bool = True,
    adaptive_cone: bool = True,
    optimistic: bool = True,
    use_alm: bool = True,
    alpha: float = 0.35,
    beta_r: float = 25.0,
    beta_c: float = 25.0,
    gamma_gp: float = 0.015,
    v_l2_reg: float = 1e-4,
    rho_alm: float = 18.0,
    n_steps: int = 1800,
    batch_size: int = 256,
    lr_w: float = 2.0e-3,
    lr_v: float = 4.5e-3,
    lr_lam: float = 0.25,
    seed: int = 42,
):
    """
    Train Unbiased Primal-Dual Safe-DICE with optional:
      - adaptive Lipschitz cone ||nabla_s V|| <= beta_r + lambda * beta_c
      - Optimistic Adam (OGDA) vs standard Adam (GDA)
      - Augmented Lagrangian (ALM) safety stabilization
    """
    rng = np.random.default_rng(seed)
    N = len(dataset["s"])
    N0 = len(dataset["s0_pool"])

    vnet = LipValueNet(in_dim=2, hidden_dim=128, seed=seed + 10)
    wnet = WeightNet(in_dim=4, hidden_dim=64, seed=seed + 20)

    opt_w = AdamOptimizer(
        wnet.params(), lr=lr_w, beta1=0.5, beta2=0.99,
        maximize=True, optimistic=optimistic,
    )
    opt_v = AdamOptimizer(
        vnet.params(), lr=lr_v, beta1=0.5, beta2=0.99,
        maximize=False, optimistic=optimistic,
    )

    lam = 0.0 if not use_safety else 0.5
    prev_lam_step = 0.0

    history = {
        "step": [],
        "lam": [],
        "est_cost": [],
        "est_reward": [],
        "bellman_res": [],
        "max_grad_v": [],
        "lip_bound": [],
        "w_reckless_frac": [],
    }

    s_all = dataset["s"]
    a_all = dataset["a"]
    r_all = dataset["r"]
    c_all = dataset["c"]
    sn_all = dataset["s_next"]
    tag_all = dataset["tag"]
    s0_pool = dataset["s0_pool"]

    for step in range(1, n_steps + 1):
        idx = rng.integers(0, N, size=batch_size)
        idx2 = rng.integers(0, N, size=batch_size)  # independent batch for unbiased ALM
        idx0 = rng.integers(0, N0, size=batch_size)

        s = s_all[idx]
        a = a_all[idx]
        r = r_all[idx]
        c = c_all[idx]
        sn = sn_all[idx]
        s0 = s0_pool[idx0]

        # Forward passes
        w, w_cache = wnet.forward(s, a, normalize=True)
        v_s, v_s_cache = vnet.forward(s)
        v_sn, v_sn_cache = vnet.forward(sn)
        v_0, v_0_cache = vnet.forward(s0)

        # Unbiased Bellman residual e_i = r_i - lam * c_i + gamma * V(s'_i) - V(s_i)
        e = r - lam * c + gamma * v_sn - v_s

        # Independent batch cost estimate for unbiased ALM gradient
        if use_safety and use_alm:
            w2, _ = wnet.forward(s_all[idx2], a_all[idx2], normalize=True)
            cost_est_2 = float(np.mean(w2 * c_all[idx2]))
            alm_violation = max(0.0, cost_est_2 - cost_budget)
        else:
            alm_violation = 0.0

        # ---- 1. Gradient w.r.t. w_theta (MAXIMIZE L) ----
        # L_w = mean( w * e - 0.5 * alpha * (w - 1)^2 ) - 0.5 * rho * ((E[w c] - b)_+)^2
        dL_dw = (e - alpha * (w - 1.0) - rho_alm * alm_violation * c) / batch_size
        grads_w = wnet.backward(w_cache, dL_dw)

        # ---- 2. Gradient w.r.t. V_phi (MINIMIZE L) ----
        # L_V = (1-gamma)*mean(V(s0)) + mean(w * (gamma V(s') - V(s)))
        #       + 0.5 * v_l2_reg * mean(V(s)^2) + gamma_gp * R_cone(V, lip_bound)
        dL_dv0 = np.full(batch_size, (1.0 - gamma) / batch_size, dtype=np.float64)
        dL_dvsn = (gamma * w) / batch_size
        dL_dvs = (-w + v_l2_reg * v_s) / batch_size

        g_v0 = vnet.backward_value(v_0_cache, dL_dv0)
        g_vsn = vnet.backward_value(v_sn_cache, dL_dvsn)
        g_vs = vnet.backward_value(v_s_cache, dL_dvs)

        # Adaptive or Fixed Lipschitz cone bound
        if adaptive_cone:
            lip_bound = beta_r + lam * beta_c
        else:
            lip_bound = beta_r

        # Interpolated states for W1 Kantorovich-Rubinstein gradient penalty
        u = rng.uniform(0.0, 1.0, size=(batch_size, 1))
        s_hat = u * s + (1.0 - u) * sn
        # Also include random points across the map so the central wall is well-covered
        s_unif = rng.uniform(0.04, 0.96, size=(batch_size // 2, 2))
        s_gp = np.concatenate([s_hat, s_unif], axis=0)

        _, gp_grads, dR_dL = vnet.cone_gp_loss_and_grads(s_gp, lip_bound)

        grads_v = {}
        for k in vnet.params().keys():
            grads_v[k] = g_v0[k] + g_vsn[k] + g_vs[k] + gamma_gp * gp_grads[k]

        # ---- 3. Gradient w.r.t. lambda >= 0 (MINIMIZE L) ----
        cost_est = float(np.mean(w * c))
        if use_safety:
            # dL/dlam = (b - E[w c]) + gamma_gp * beta_c * dR_dL (exact cone dual gradient!)
            dL_dlam = cost_budget - cost_est
            if adaptive_cone:
                # Include gentle cone-violation pressure (bounded to keep lambda smooth)
                cone_push = gamma_gp * beta_c * dR_dL
                dL_dlam += np.clip(cone_push, -0.5, 0.0)

            lam_step = -lr_lam * dL_dlam
            if optimistic and step > 1:
                lam_delta = 2.0 * lam_step - prev_lam_step
            else:
                lam_delta = lam_step
            prev_lam_step = lam_step
            lam = float(np.clip(lam + lam_delta, 0.0, 35.0))

        # Apply parameter updates
        opt_w.step(grads_w, grad_clip=5.0)
        opt_v.step(grads_v, grad_clip=10.0)

        # Log diagnostics
        if step % 30 == 0 or step == 1:
            w_all, _ = wnet.forward(s_all, a_all, normalize=True)
            v_all = vnet.value(s_all)
            vn_all = vnet.value(sn_all)
            e_all = r_all - lam * c_all + gamma * vn_all - v_all
            g_s_all, _ = vnet.input_grad(s_all[::6])
            max_g = float(np.percentile(np.linalg.norm(g_s_all, axis=-1), 95))

            reckless_mask = (tag_all == 0)
            reckless_mass = float(np.sum(w_all[reckless_mask]) / np.sum(w_all))

            history["step"].append(step)
            history["lam"].append(lam)
            history["est_cost"].append(float(np.mean(w_all * c_all)))
            history["est_reward"].append(float(np.mean(w_all * r_all)))
            history["bellman_res"].append(float(np.mean(w_all * np.abs(e_all))))
            history["max_grad_v"].append(max_g)
            history["lip_bound"].append(lip_bound)
            history["w_reckless_frac"].append(reckless_mass)

    # Compute final occupancy weights over full dataset
    final_w, _ = wnet.forward(s_all, a_all, normalize=True)
    return {
        "vnet": vnet,
        "wnet": wnet,
        "lam": lam,
        "weights": final_w,
        "history": history,
    }


def train_weighted_policy(
    dataset: dict,
    weights: np.ndarray,
    n_steps: int = 1200,
    batch_size: int = 256,
    lr: float = 3.5e-3,
    seed: int = 77,
):
    """
    Extract continuous multimodal neural policy pi_psi(a | s) via
    Weighted Behavior Cloning: max_psi E[ w*(s,a) * log pi_psi(a | s) ].
    """
    rng = np.random.default_rng(seed)
    N = len(dataset["s"])
    s_all = dataset["s"]
    a_all = dataset["a"]

    # Importance resampling proportional to w*(s,a) gives lower gradient variance
    # than raw importance weighting when many weights are near 0!
    probs = np.maximum(weights, 1e-6)
    probs = probs / np.sum(probs)

    pnet = MDNPolicyNet(in_dim=2, act_dim=2, hidden_dim=64, sigma=0.025, seed=seed)
    opt = AdamOptimizer(pnet.params(), lr=lr, maximize=False, optimistic=False)
    ones = np.ones(batch_size, dtype=np.float64)

    for _ in range(n_steps):
        idx = rng.choice(N, size=batch_size, replace=True, p=probs)
        _, grads = pnet.weighted_nll_and_grads(s_all[idx], a_all[idx], ones)
        opt.step(grads, grad_clip=5.0)

    return pnet
