"""
AW-SafeDICE + Dynamic CVaR PyTorch Trainer.

Device-agnostic (defaults strictly to CPU; switchable to CUDA via device='cuda'
when GPU is available).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from oadam import OptimisticAdam
from models import (
    StateNormalizer,
    DeepValueNet,
    DeepWeightNet,
    DynamicCVaRModule,
    DeepMDNPolicyNet,
)


class AWSafeDICETrainer:
    def __init__(
        self,
        dataset: dict,
        gamma: float = 0.95,
        cost_budget: float = 0.020,
        use_safety: bool = True,
        adaptive_cone: bool = True,
        use_cvar: bool = False,
        cvar_alpha: float = 0.85,
        cvar_tail_weight: float = 0.35,
        optimistic: bool = True,
        use_alm: bool = True,
        alpha: float = 0.30,
        beta_r: float = 2.0,
        beta_c: float = 5.0,
        gamma_gp: float = 0.02,
        v_l2_reg: float = 1e-4,
        rho_alm: float = 30.0,
        n_w_steps: int = 2,
        hidden_dim: int = 128,
        lr_w: float = 3.0e-3,
        lr_v: float = 4.0e-3,
        lr_lam: float = 4.0,
        device: str = "cpu",
        seed: int = 42,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = torch.device(device)
        self.gamma = gamma
        self.cost_budget = cost_budget
        self.use_safety = use_safety
        self.adaptive_cone = adaptive_cone
        self.use_cvar = use_cvar
        self.cvar_tail_weight = cvar_tail_weight
        self.optimistic = optimistic
        self.use_alm = use_alm
        self.alpha = alpha
        self.beta_r = beta_r
        self.beta_c = beta_c
        self.gamma_gp = gamma_gp
        self.v_l2_reg = v_l2_reg
        self.rho_alm = rho_alm
        self.n_w_steps = n_w_steps
        self.lr_lam = lr_lam

        # Move offline dataset tensors to target device (CPU)
        self.s = torch.as_tensor(dataset["s"], dtype=torch.float32, device=self.device)
        self.a = torch.as_tensor(dataset["a"], dtype=torch.float32, device=self.device)
        self.r = torch.as_tensor(dataset["r"], dtype=torch.float32, device=self.device)
        self.c = torch.as_tensor(dataset["c"], dtype=torch.float32, device=self.device)
        self.sn = torch.as_tensor(dataset["s_next"], dtype=torch.float32, device=self.device)
        self.s0 = torch.as_tensor(dataset["s0_pool"], dtype=torch.float32, device=self.device)
        self.N = len(self.s)
        self.N0 = len(self.s0)

        state_dim = self.s.shape[-1]
        act_dim = self.a.shape[-1]

        # Build shared normalizer from dataset statistics
        s_mean = self.s.mean(dim=0)
        s_std = self.s.std(dim=0)
        self.norm = StateNormalizer(s_mean, s_std).to(self.device)

        self.vnet = DeepValueNet(state_dim, hidden_dim=hidden_dim, normalizer=self.norm).to(self.device)
        self.wnet = DeepWeightNet(state_dim, act_dim, hidden_dim=hidden_dim, normalizer=self.norm).to(self.device)

        self.opt_w = OptimisticAdam(
            self.wnet.parameters(), lr=lr_w, betas=(0.5, 0.99),
            maximize=True, optimistic=optimistic,
        )
        self.opt_v = OptimisticAdam(
            self.vnet.parameters(), lr=lr_v, betas=(0.5, 0.99),
            maximize=False, optimistic=optimistic,
        )

        # Optional Dynamic CVaR module (Rockafellar-Uryasev)
        self.cvar_mod = None
        if use_cvar:
            self.cvar_mod = DynamicCVaRModule(
                state_dim, act_dim, hidden_dim=96,
                cvar_alpha=cvar_alpha, normalizer=self.norm,
            ).to(self.device)
            self.opt_cvar = torch.optim.Adam(self.cvar_mod.parameters(), lr=3e-3)

        self.lam = 0.0 if not use_safety else 0.5
        self.prev_lam_step = 0.0
        self.history = {
            "step": [], "lam": [], "est_cost": [], "est_eff_cost": [],
            "est_reward": [], "grad_v_p95": [], "lip_bound": [],
        }

    def pretrain_cvar(self, n_steps: int = 500, batch_size: int = 256):
        """Pretrain the convex Rockafellar-Uryasev Dynamic CVaR critic cleanly."""
        if self.cvar_mod is None:
            return
        for _ in range(n_steps):
            idx = torch.randint(0, self.N, (batch_size,), device=self.device)
            loss = self.cvar_mod.update_losses(
                self.s[idx], self.a[idx], self.c[idx], self.sn[idx], self.gamma
            )
            self.opt_cvar.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.cvar_mod.parameters(), 5.0)
            self.opt_cvar.step()
            self.cvar_mod.soft_update_target(0.05)

    def train(self, n_steps: int = 1200, batch_size: int = 256):
        if self.use_cvar:
            self.pretrain_cvar(n_steps=450, batch_size=batch_size)

        # Precompute noiseless CVaR-adjusted cost on dataset
        if self.use_cvar:
            with torch.no_grad():
                c_eff_all = self.cvar_mod.risk_adjusted_cost(
                    self.s, self.a, self.c, self.sn, self.gamma,
                    tail_weight=self.cvar_tail_weight,
                )
        else:
            c_eff_all = self.c
        self.c_eff_all = c_eff_all

        # Track EMA of weights for low-variance last-iterate extraction
        w_ema_accum = np.zeros(self.N, dtype=np.float64)
        w_ema_count = 0

        for step in range(1, n_steps + 1):
            # ---- 1. Fast Strongly-Concave Primal Inner Loop (n_w_steps of w_theta per 1 V_phi step) ----
            # Theory (Lin-Jin-Jordan): w is alpha-strongly concave while V is linear,
            # so w MUST be the fast player to track w*(V) cleanly without V exploding!
            for _ in range(self.n_w_steps):
                idx = torch.randint(0, self.N, (batch_size,), device=self.device)
                idx2 = torch.randint(0, self.N, (batch_size,), device=self.device)
                s, a, r, c_eff, sn = self.s[idx], self.a[idx], self.r[idx], c_eff_all[idx], self.sn[idx]

                w = self.wnet(s, a, normalize=True)
                with torch.no_grad():
                    v_s = self.vnet(s)
                    v_sn = self.vnet(sn)
                    e = r - self.lam * c_eff + self.gamma * v_sn - v_s

                    if self.use_safety and self.use_alm:
                        w2 = self.wnet(self.s[idx2], self.a[idx2], normalize=True)
                        cost_est_2 = torch.mean(w2 * c_eff_all[idx2])
                        alm_viol = torch.clamp(cost_est_2 - self.cost_budget, min=0.0)
                    else:
                        alm_viol = torch.tensor(0.0, device=self.device)

                obj_w = (
                    torch.mean(w * e - 0.5 * self.alpha * (w - 1.0) ** 2)
                    - self.rho_alm * alm_viol * torch.mean(w * c_eff)
                )
                self.opt_w.zero_grad()
                obj_w.backward()
                nn.utils.clip_grad_norm_(self.wnet.parameters(), 5.0)
                self.opt_w.step()

            # ---- 2. Slow Dual Critic Step V_phi on the Smooth Convex Envelope ----
            idx_v = torch.randint(0, self.N, (batch_size,), device=self.device)
            idx0 = torch.randint(0, self.N0, (batch_size,), device=self.device)
            sv, av, snv = self.s[idx_v], self.a[idx_v], self.sn[idx_v]
            s0 = self.s0[idx0]

            with torch.no_grad():
                w_det = self.wnet(sv, av, normalize=True)

            v_0 = self.vnet(s0)
            v_s_grad = self.vnet(sv)
            v_sn_grad = self.vnet(snv)

            lam_t = torch.tensor(self.lam, dtype=torch.float32, device=self.device, requires_grad=True)
            if self.adaptive_cone:
                lip_bound = self.beta_r + lam_t * self.beta_c
            else:
                lip_bound = torch.tensor(self.beta_r, dtype=torch.float32, device=self.device)

            u = torch.rand((batch_size, 1), device=self.device)
            s_interp = u * sv + (1.0 - u) * snv
            s_jitter = sv + 0.08 * torch.randn_like(sv) * self.norm.std
            s_gp = torch.cat([s_interp, s_jitter], dim=0)

            gp_loss, grad_norms = self.vnet.cone_gradient_penalty(s_gp, lip_bound)

            loss_v = (
                (1.0 - self.gamma) * torch.mean(v_0)
                + torch.mean(w_det * (self.gamma * v_sn_grad - v_s_grad))
                + 0.5 * self.v_l2_reg * torch.mean(v_s_grad * v_s_grad)
                + self.gamma_gp * gp_loss
            )

            self.opt_v.zero_grad()
            loss_v.backward()
            nn.utils.clip_grad_norm_(self.vnet.parameters(), 5.0)
            self.opt_v.step()

            # ---- 3. Dual Safety Multiplier lambda >= 0 (MINIMIZE L) ----
            if self.use_safety:
                with torch.no_grad():
                    cost_est = float(torch.mean(w_det * c_eff_all[idx_v]).item())
                dL_dlam = self.cost_budget - cost_est
                if self.adaptive_cone and lam_t.grad is not None:
                    cone_push = float(torch.clamp(lam_t.grad.detach(), min=-0.04, max=0.0).item())
                    dL_dlam += cone_push

                lam_step = -self.lr_lam * dL_dlam
                if self.optimistic and step > 1:
                    lam_delta = 2.0 * lam_step - self.prev_lam_step
                else:
                    lam_delta = lam_step
                self.prev_lam_step = lam_step
                self.lam = float(np.clip(self.lam + lam_delta, 0.0, 25.0))

            # Log diagnostics & accumulate tail-window weight average
            if step % 40 == 0 or step == 1:
                with torch.no_grad():
                    w_all = self.wnet(self.s, self.a, normalize=True)
                    if step >= int(0.75 * n_steps):
                        w_ema_accum += w_all.cpu().numpy()
                        w_ema_count += 1
                    est_c = float(torch.mean(w_all * self.c).item())
                    est_ce = float(torch.mean(w_all * c_eff_all).item())
                    est_r = float(torch.mean(w_all * self.r).item())
                    gp95 = float(torch.quantile(grad_norms, 0.95).item())
                    self.history["step"].append(step)
                    self.history["lam"].append(self.lam)
                    self.history["est_cost"].append(est_c)
                    self.history["est_eff_cost"].append(est_ce)
                    self.history["est_reward"].append(est_r)
                    self.history["grad_v_p95"].append(gp95)
                    self.history["lip_bound"].append(float(lip_bound.item()))

        if w_ema_count > 0:
            final_w = (w_ema_accum / w_ema_count).astype(np.float32)
            final_w /= (np.mean(final_w) + 1e-8)
        else:
            with torch.no_grad():
                final_w = self.wnet(self.s, self.a, normalize=True).cpu().numpy()
        return final_w

    def extract_policy(self, weights: np.ndarray, n_steps: int = 1000, batch_size: int = 256, lr: float = 3e-3, seed: int = 77):
        """Extract continuous multimodal 6D neural policy via Weighted Behavior Cloning."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        probs = np.maximum(weights, 1e-6)
        probs = probs / np.sum(probs)

        state_dim = self.s.shape[-1]
        act_dim = self.a.shape[-1]
        policy = DeepMDNPolicyNet(
            state_dim, act_dim, hidden_dim=128, n_components=2, sigma=0.18, normalizer=self.norm
        ).to(self.device)
        opt = torch.optim.Adam(policy.parameters(), lr=lr)

        for _ in range(n_steps):
            idx_np = rng.choice(self.N, size=batch_size, replace=True, p=probs)
            idx = torch.as_tensor(idx_np, dtype=torch.long, device=self.device)
            loss = policy.nll_loss(self.s[idx], self.a[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            opt.step()

        return policy
