"""
Deep PyTorch Neural Architectures for AW-SafeDICE + Dynamic CVaR.

Device-agnostic (CPU-only by default; passes straight to CUDA when GPU is free!).
Uses smooth SiLU activations so 2nd-order autograd through ||nabla_s V_phi(s)||_2
is exact, smooth, and well-conditioned in arbitrary state dimension R^d.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StateNormalizer(nn.Module):
    """Fixed affine normalization to keep all 6D state components on O(1) scale."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean.clone().detach().float())
        self.register_buffer("std", torch.clamp(std.clone().detach().float(), min=1e-3))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.mean) / self.std


class DeepValueNet(nn.Module):
    """
    Deep smooth MLP V_phi(s) with exact 2nd-order adaptive Lipschitz cone penalty:
        R_cone(V_phi, L) = E[ max(0, ||nabla_s V_phi(s_hat)||_2 - L)^2 ]
    """

    def __init__(self, state_dim: int, hidden_dim: int = 128, normalizer: StateNormalizer = None):
        super().__init__()
        self.norm = normalizer
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = self.norm(s) if self.norm is not None else s
        return self.net(x).squeeze(-1)

    def cone_gradient_penalty(self, s_hat: torch.Tensor, lip_bound: torch.Tensor):
        """
        Compute exact 2nd-order Lipschitz cone penalty in normalized state space.
        Supports scalar float OR differentiable tensor lip_bound = beta_r + lam * beta_c.
        """
        s_req = s_hat.detach().clone().requires_grad_(True)
        # Compute gradient w.r.t. normalized state x so position and velocity are balanced in metric d
        x_req = self.norm(s_req) if self.norm is not None else s_req
        v_out = self.net(x_req).squeeze(-1)

        grad_x = torch.autograd.grad(
            outputs=v_out.sum(),
            inputs=x_req,
            create_graph=True,
            retain_graph=True,
        )[0]
        grad_norm = torch.sqrt(torch.sum(grad_x * grad_x, dim=-1) + 1e-10)
        excess = F.relu(grad_norm - lip_bound)
        return torch.mean(excess * excess), grad_norm.detach()


class DeepWeightNet(nn.Module):
    """
    Deep MLP outputting positive batch-normalized occupancy density ratios:
        w_tilde_theta(s, a) = (softplus(h_theta(s, a)) + eps) / mean(...)
    Automatically enforces E[w_tilde] = 1 (exact mass conservation).
    """

    def __init__(self, state_dim: int, act_dim: int, hidden_dim: int = 128, normalizer: StateNormalizer = None):
        super().__init__()
        self.norm = normalizer
        self.net = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.8)
                nn.init.zeros_(m.bias)
        # Initialize output near 1.0 -> relu(1.0)^2 = 1.0 (uniform initial occupancy,
        # sharp non-vanishing gradient down to exact 0 on unsafe transitions!)
        nn.init.constant_(self.net[-1].bias, 1.0)

    def forward(self, s: torch.Tensor, a: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        x = self.norm(s) if self.norm is not None else s
        h = self.net(torch.cat([x, a], dim=-1)).squeeze(-1)
        w_pos = F.relu(h) ** 2 + 1e-4
        if normalize:
            return w_pos / (torch.mean(w_pos) + 1e-8)
        return w_pos


class DynamicCVaRModule(nn.Module):
    """
    Exact Rockafellar-Uryasev Dynamic CVaR Risk Estimator:
      1. tau(s, a) learns the beta-quantile of V_c(s') via convex pinball / RU loss:
            min_tau  tau + (1 / (1 - beta)) * E[ (V_c(s') - tau)_+ ]
      2. V_c(s) fits the dynamic CVaR Bellman equation:
            V_c(s) = c(s, a) + gamma * CVaR_beta(V_c(s') | s, a)
      3. Exposes the exact nonnegative Tail-Risk Premium:
            Delta_CVaR(s, a) = max(0, CVaR_beta(V_c(s') | s, a) - E[V_c(s') | s, a])
         By exact Bellman telescoping, constraining E_mu[c + gamma * Delta_CVaR] <= b
         constrains the Dynamic Markov CVaR of the full trajectory!
    """

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        hidden_dim: int = 96,
        cvar_alpha: float = 0.85,
        normalizer: StateNormalizer = None,
    ):
        super().__init__()
        self.cvar_alpha = cvar_alpha
        self.norm = normalizer

        self.vc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.vc_target = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.vc_target.load_state_dict(self.vc.state_dict())

        # Mean next cost-value predictor m(s, a) ~ E[V_c(s') | s, a]
        self.mean_next = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Quantile threshold tau(s, a) for Rockafellar-Uryasev CVaR
        self.tau_net = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Smooth expected CVaR predictor cvar_next(s, a) ~ CVaR_beta(V_c(s') | s, a)
        self.cvar_next_net = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _x(self, s: torch.Tensor) -> torch.Tensor:
        return self.norm(s) if self.norm is not None else s

    def update_losses(self, s: torch.Tensor, a: torch.Tensor, c: torch.Tensor, s_next: torch.Tensor, gamma: float):
        x = self._x(s)
        xn = self._x(s_next)
        xa = torch.cat([x, a], dim=-1)

        with torch.no_grad():
            vc_next_targ = F.relu(self.vc_target(xn).squeeze(-1))

        # 1. Exact Rockafellar-Uryasev convex loss for tau(s, a) >= 0
        tau = F.relu(self.tau_net(xa).squeeze(-1))
        ru_val = tau + F.relu(vc_next_targ - tau) / (1.0 - self.cvar_alpha)
        loss_tau = torch.mean(ru_val)

        # 2. Supervised MSE for E[V_c(s') | s, a] and noiseless CVaR_beta(V_c(s') | s, a)
        m_pred = F.relu(self.mean_next(xa).squeeze(-1))
        loss_mean = F.mse_loss(m_pred, vc_next_targ)

        cvar_pred = F.relu(self.cvar_next_net(xa).squeeze(-1))
        loss_cvar_head = F.mse_loss(cvar_pred, ru_val.detach())

        # 3. Dynamic CVaR Bellman regression for V_c(s)
        with torch.no_grad():
            vc_target_val = c + gamma * torch.clamp(cvar_pred.detach(), 0.0, 12.0)
        vc_pred = F.relu(self.vc(x).squeeze(-1))
        loss_vc = F.mse_loss(vc_pred, vc_target_val)

        return loss_tau + loss_mean + loss_cvar_head + loss_vc

    @torch.no_grad()
    def soft_update_target(self, polyak: float = 0.05):
        for p, pt in zip(self.vc.parameters(), self.vc_target.parameters()):
            pt.data.mul_(1.0 - polyak).add_(p.data, alpha=polyak)

    @torch.no_grad()
    def risk_adjusted_cost(self, s: torch.Tensor, a: torch.Tensor, c: torch.Tensor, s_next: torch.Tensor, gamma: float, tail_weight: float = 0.25):
        """
        Noiseless Dynamic CVaR risk-adjusted cost:
            c_cvar(s, a) = c(s, a) + tail_weight * gamma * max(0, CVaR_beta(V_c(s')|s,a) - E[V_c(s')|s,a])
        Strictly ~0 on wide-safe regions; spikes right BEFORE risky wind/inertia hazard edges!
        """
        x = self._x(s)
        xa = torch.cat([x, a], dim=-1)
        cvar_pred = F.relu(self.cvar_next_net(xa).squeeze(-1))
        m_pred = F.relu(self.mean_next(xa).squeeze(-1))

        tail_premium = F.relu(cvar_pred - m_pred)
        tail_premium = torch.clamp(tail_premium, 0.0, 1.5)
        return c + tail_weight * gamma * tail_premium


class DeepMDNPolicyNet(nn.Module):
    """
    2-Component Gaussian Mixture Density Network pi_psi(a | s) for continuous
    multimodal Weighted Behavior Cloning in R^d.
    """

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        hidden_dim: int = 128,
        n_components: int = 2,
        sigma: float = 0.18,
        normalizer: StateNormalizer = None,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.n_components = n_components
        self.sigma = sigma
        self.norm = normalizer

        out_dim = n_components + n_components * act_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # Symmetry break on initial mixture means
        with torch.no_grad():
            self.net[-1].bias.zero_()
            if n_components == 2 and act_dim == 2:
                self.net[-1].bias[2:6] = torch.tensor([0.2, 0.4, 0.2, -0.4])

    def forward(self, s: torch.Tensor):
        x = self.norm(s) if self.norm is not None else s
        out = self.net(x)
        logits = out[:, :self.n_components]
        means = torch.tanh(out[:, self.n_components:]).view(-1, self.n_components, self.act_dim)
        return logits, means

    def nll_loss(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        logits, means = self.forward(s)
        log_p = F.log_softmax(logits, dim=-1)  # (B, K)
        diff = a.unsqueeze(1) - means          # (B, K, A)
        log_gauss = -0.5 * torch.sum(diff * diff, dim=-1) / (self.sigma ** 2) - self.act_dim * math.log(self.sigma * math.sqrt(2.0 * math.pi))
        log_prob = torch.logsumexp(log_p + log_gauss, dim=-1)
        return -torch.mean(log_prob)

    @torch.no_grad()
    def act(self, s_np, rng=None, deterministic_mode: bool = True):
        device = next(self.parameters()).device
        s_t = torch.as_tensor(s_np, dtype=torch.float32, device=device)
        logits, means = self.forward(s_t)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        means_np = means.cpu().numpy()

        B = len(probs)
        if rng is None:
            idx = np.argmax(probs, axis=-1)
        else:
            u = rng.random(B)
            idx = (u > probs[:, 0]).astype(int)
        chosen = means_np[np.arange(B), idx]
        if not deterministic_mode and rng is not None:
            chosen = chosen + rng.normal(0.0, 0.25 * self.sigma, size=chosen.shape)
        return chosen
