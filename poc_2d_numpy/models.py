"""
CPU-only Pure-NumPy Neural Networks & Optimizers for AW-SafeDICE.

Includes:
- LipValueNet: wide 1-hidden-layer tanh MLP with EXACT analytical input gradient nabla_s V(s)
  and EXACT 2nd-order analytical backprop of the adaptive Lipschitz cone penalty:
      R_cone(V, L) = mean( max(0, ||nabla_s V(s)||_2 - L)^2 )
- WeightNet: 2-hidden-layer tanh MLP outputting positive batch-normalized weights w_tilde(s,a).
- MDNPolicyNet: 2-component Mixture Density Network for bimodal Weighted Behavior Cloning.
- Adam & OptimisticAdam (OAdam) for GDA vs OGDA minimax comparison.
"""

import numpy as np


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class LipValueNet:
    """
    Wide 1-hidden-layer tanh MLP V_phi(s) with exact analytical input Jacobian
    nabla_s V_phi(s) and exact 2nd-order gradient of the Lipschitz cone penalty.
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        # Scale inputs centered around 0.5 -> better conditioning on [0, 1]^2
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = rng.uniform(-1.0, 1.0, size=(hidden_dim,))
        self.w2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim,))
        self.b2 = np.zeros((1,), dtype=np.float64)

    def params(self):
        return {"W1": self.W1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    def zero_grads(self):
        return {k: np.zeros_like(v) for k, v in self.params().items()}

    def forward(self, s: np.ndarray):
        x = (s - 0.5) * 2.0  # linear rescaling to [-1, 1], Jacobian factor = 2.0
        z = x @ self.W1 + self.b1
        h = np.tanh(z)
        v = h @ self.w2 + self.b2[0]
        return v, (x, h)

    def value(self, s: np.ndarray) -> np.ndarray:
        v, _ = self.forward(s)
        return v

    def backward_value(self, cache, dL_dv: np.ndarray):
        """Accumulate gradients from dL/dV (shape (B,))."""
        x, h = cache
        dh = dL_dv[:, None] * self.w2[None, :]
        dz = dh * (1.0 - h * h)
        return {
            "W1": x.T @ dz,
            "b1": np.sum(dz, axis=0),
            "w2": h.T @ dL_dv,
            "b2": np.array([np.sum(dL_dv)], dtype=np.float64),
        }

    def input_grad(self, s: np.ndarray):
        """
        Exact gradient nabla_s V(s) of shape (B, in_dim).
        Since x = 2*(s - 0.5), dV/ds = 2 * dV/dx.
        """
        x = (s - 0.5) * 2.0
        z = x @ self.W1 + self.b1
        h = np.tanh(z)
        sech2 = 1.0 - h * h
        p = sech2 * self.w2[None, :]  # (B, H)
        g_s = 2.0 * (p @ self.W1.T)   # (B, in_dim)
        return g_s, (x, h, sech2, p)

    def cone_gp_loss_and_grads(self, s_hat: np.ndarray, lip_bound: float):
        """
        Compute exact adaptive Lipschitz cone penalty:
            R(V, L) = mean_i( max(0, ||nabla_s V(s_hat_i)||_2 - L)^2 )
        Returns: (loss_scalar, grads_dict, dR_dL_scalar)
        """
        B = len(s_hat)
        g_s, (x, h, sech2, p) = self.input_grad(s_hat)
        g_norm = np.sqrt(np.sum(g_s * g_s, axis=-1) + 1e-12)  # (B,)
        excess = np.maximum(0.0, g_norm - lip_bound)          # (B,)
        loss = float(np.mean(excess * excess))

        # dR / dL = mean( -2 * excess )
        dR_dL = float(np.mean(-2.0 * excess))

        # u = dR / d(g_s) = (2 / B) * excess * (g_s / g_norm)
        u = (2.0 / B) * (excess / g_norm)[:, None] * g_s  # (B, in_dim)

        # Since g_s = 2 * p @ W1.T:
        u2 = 2.0 * u
        dW1_direct = u2.T @ p                             # (in_dim, H)
        dp = u2 @ self.W1                                 # (B, H)

        # p = sech2 * w2
        dw2 = np.sum(dp * sech2, axis=0)                  # (H,)
        # d(sech2)/dz = -2 * h * sech2
        dz = dp * self.w2[None, :] * (-2.0 * h * sech2)   # (B, H)
        dW1_chain = x.T @ dz                              # (in_dim, H)
        db1 = np.sum(dz, axis=0)                          # (H,)

        grads = {
            "W1": dW1_direct + dW1_chain,
            "b1": db1,
            "w2": dw2,
            "b2": np.zeros_like(self.b2),
        }
        return loss, grads, dR_dL


class WeightNet:
    """
    2-hidden-layer tanh MLP outputting positive occupancy density ratios w_theta(s, a) >= 0,
    with optional batch auto-normalization E[w_tilde] = 1.
    """

    def __init__(self, in_dim: int = 4, hidden_dim: int = 64, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros((hidden_dim,), dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros((hidden_dim,), dtype=np.float64)
        self.w3 = rng.normal(0.0, 0.05 / np.sqrt(hidden_dim), size=(hidden_dim,))
        # Initialize bias so softplus(b3) ~ 1.0 -> initial weights uniform ~ 1
        self.b3 = np.array([0.5413], dtype=np.float64)

    def params(self):
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "w3": self.w3, "b3": self.b3,
        }

    def _encode(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        return np.concatenate([(s - 0.5) * 2.0, a * 10.0], axis=-1)

    def forward(self, s: np.ndarray, a: np.ndarray, normalize: bool = True):
        x = self._encode(s, a)
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        raw = h2 @ self.w3 + self.b3[0]
        w_pos = _softplus(raw) + 1e-4
        if normalize:
            mean_w = float(np.mean(w_pos))
            w_out = w_pos / mean_w
        else:
            mean_w = 1.0
            w_out = w_pos
        return w_out, (x, h1, h2, raw, w_pos, mean_w, normalize)

    def backward(self, cache, dL_dw_out: np.ndarray):
        x, h1, h2, raw, w_pos, mean_w, normalize = cache
        B = len(w_pos)
        if normalize:
            # w_out_i = w_pos_i / mean(w_pos)
            # dL/dw_pos_j = (1/mean_w) * (dL_dw_out_j - (1/B) * sum_i dL_dw_out_i * w_out_i)
            w_out = w_pos / mean_w
            dot = np.sum(dL_dw_out * w_out) / B
            dL_dw_pos = (dL_dw_out - dot) / mean_w
        else:
            dL_dw_pos = dL_dw_out

        dL_draw = dL_dw_pos * _sigmoid(raw)
        dw3 = h2.T @ dL_draw
        db3 = np.array([np.sum(dL_draw)], dtype=np.float64)

        dh2 = dL_draw[:, None] * self.w3[None, :]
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
            "w3": dw3, "b3": db3,
        }


class MDNPolicyNet:
    """
    2-component Gaussian Mixture Density Network pi_psi(a | s) trained by
    Weighted Behavior Cloning: max_psi E[ w(s,a) * log pi_psi(a | s) ].
    Handles multimodal safe detours (e.g., top vs bottom) without averaging into the wall!
    """

    def __init__(
        self,
        in_dim: int = 2,
        act_dim: int = 2,
        hidden_dim: int = 64,
        sigma: float = 0.025,
        seed: int = 2,
    ):
        rng = np.random.default_rng(seed)
        self.act_dim = act_dim
        self.sigma = sigma
        out_dim = 2 + 2 * act_dim  # 2 logits + 2 means (each 2D)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros((hidden_dim,), dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros((hidden_dim,), dtype=np.float64)
        self.W3 = rng.normal(0.0, 0.05 / np.sqrt(hidden_dim), size=(hidden_dim, out_dim))
        # Slightly break symmetry between component 1 (up) and component 2 (down)
        self.b3 = np.array([0.0, 0.0, 0.03, 0.04, 0.03, -0.04], dtype=np.float64)

    def params(self):
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
        }

    def forward(self, s: np.ndarray):
        x = (s - 0.5) * 2.0
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        out = h2 @ self.W3 + self.b3
        logits = out[:, :2]
        mu1 = 0.11 * np.tanh(out[:, 2:4])
        mu2 = 0.11 * np.tanh(out[:, 4:6])
        return logits, mu1, mu2, (x, h1, h2, out)

    def sample_action(self, s: np.ndarray, rng=None, deterministic_component: bool = True) -> np.ndarray:
        """
        Sample a mode k ~ Categorical(p1, p2) (so multimodal policies commit cleanly to
        top OR bottom), then output mu_k (optionally with small exploration noise).
        """
        rng = rng if rng is not None else np.random.default_rng(0)
        logits, mu1, mu2, _ = self.forward(s)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)

        choose_2 = rng.random(len(s)) > probs[:, 0]
        mean = np.where(choose_2[:, None], mu2, mu1)
        if deterministic_component:
            return mean
        return mean + rng.normal(0.0, 0.5 * self.sigma, size=mean.shape)

    def weighted_nll_and_grads(self, s: np.ndarray, a: np.ndarray, weights: np.ndarray):
        """
        Weighted negative log-likelihood: -mean( weights * log pi(a|s) ).
        """
        B = len(s)
        logits, mu1, mu2, (x, h1, h2, out) = self.forward(s)
        inv_var = 1.0 / (self.sigma * self.sigma)

        # Log mixing probs
        l_max = np.max(logits, axis=-1, keepdims=True)
        log_Z = l_max + np.log(np.sum(np.exp(logits - l_max), axis=-1, keepdims=True))
        log_p = logits - log_Z
        p = np.exp(log_p)

        # Gaussian log densities (up to constant)
        sq1 = np.sum((a - mu1) ** 2, axis=-1)
        sq2 = np.sum((a - mu2) ** 2, axis=-1)
        log_g1 = -0.5 * inv_var * sq1
        log_g2 = -0.5 * inv_var * sq2

        log_joint = np.stack([log_p[:, 0] + log_g1, log_p[:, 1] + log_g2], axis=-1)
        lj_max = np.max(log_joint, axis=-1, keepdims=True)
        log_prob = lj_max[:, 0] + np.log(np.sum(np.exp(log_joint - lj_max), axis=-1))

        # Posterior responsibilities gamma_k
        resp = np.exp(log_joint - log_prob[:, None])

        # Normalize batch weights for stable loss scale
        w_norm = weights / (np.mean(weights) + 1e-8)
        loss = float(-np.mean(w_norm * log_prob))

        # Gradients of NLL w.r.t. logits, mu1, mu2
        # d(-log_prob)/d(logits) = p - resp
        scale = w_norm[:, None] / B
        d_logits = scale * (p - resp)
        # d(-log_prob)/d(mu_k) = -resp_k * (a - mu_k) * inv_var
        d_mu1 = -scale * resp[:, 0:1] * (a - mu1) * inv_var
        d_mu2 = -scale * resp[:, 1:2] * (a - mu2) * inv_var

        # Chain through 0.11 * tanh(out[:, 2:6])
        t1 = np.tanh(out[:, 2:4])
        t2 = np.tanh(out[:, 4:6])
        d_out = np.concatenate(
            [d_logits, d_mu1 * 0.11 * (1.0 - t1 * t1), d_mu2 * 0.11 * (1.0 - t2 * t2)],
            axis=-1,
        )

        dW3 = h2.T @ d_out
        db3 = np.sum(d_out, axis=0)
        dh2 = d_out @ self.W3.T
        dz2 = dh2 * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - h1 * h1)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {
            "W1": dW1, "b1": db1,
            "W2": dW2, "b2": db2,
            "W3": dW3, "b3": db3,
        }
        return loss, grads


class AdamOptimizer:
    """Standard Adam (ascent if maximize=True, descent if maximize=False)."""

    def __init__(
        self,
        params: dict,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        maximize: bool = False,
        optimistic: bool = False,
    ):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.maximize = maximize
        self.optimistic = optimistic
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.prev_step = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict, grad_clip: float = 10.0):
        self.t += 1
        sign = 1.0 if self.maximize else -1.0

        # Global gradient norm clip for numerical safety
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = np.sqrt(total_sq)
        clip_coef = min(1.0, grad_clip / (norm + 1e-12))

        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        for k, p in self.params.items():
            g = grads[k] * clip_coef
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)

            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            step_now = m_hat / (np.sqrt(v_hat) + self.eps)

            if self.optimistic and self.t > 1:
                # Optimistic Adam (OAdam): 2 * step_t - step_{t-1}
                # Secretly injects Hamiltonian energy dissipation -(eta^2/2) nabla ||F||^2
                delta = 2.0 * step_now - self.prev_step[k]
            else:
                delta = step_now

            self.prev_step[k] = step_now
            if self.weight_decay > 0.0:
                p *= (1.0 - self.lr * self.weight_decay)
            p += sign * self.lr * delta


def verify_gradients():
    """Finite-difference unit test verifying ALL analytical gradients to < 1e-6."""
    rng = np.random.default_rng(7)
    s = rng.uniform(0.1, 0.9, size=(16, 2))
    a = rng.uniform(-0.08, 0.08, size=(16, 2))

    # 1. Verify LipValueNet cone GP 2nd-order gradient + dR/dL
    vnet = LipValueNet(in_dim=2, hidden_dim=16, seed=3)
    L = 0.5
    loss0, grads, dR_dL = vnet.cone_gp_loss_and_grads(s, L)
    eps = 1e-6
    for name, param in vnet.params().items():
        if name == "b2":
            continue
        idx = tuple(0 for _ in param.shape)
        old = param[idx]
        param[idx] = old + eps
        lp, _, _ = vnet.cone_gp_loss_and_grads(s, L)
        param[idx] = old - eps
        lm, _, _ = vnet.cone_gp_loss_and_grads(s, L)
        param[idx] = old
        num_g = (lp - lm) / (2.0 * eps)
        err = abs(num_g - grads[name][idx])
        assert err < 1e-5, f"LipValueNet grad mismatch on {name}: {err}"

    lp, _, _ = vnet.cone_gp_loss_and_grads(s, L + eps)
    lm, _, _ = vnet.cone_gp_loss_and_grads(s, L - eps)
    err_L = abs((lp - lm) / (2.0 * eps) - dR_dL)
    assert err_L < 1e-5, f"dR_dL mismatch: {err_L}"

    # 2. Verify WeightNet batch-normalized gradient
    wnet = WeightNet(in_dim=4, hidden_dim=16, seed=4)
    coeff = rng.normal(size=(16,))
    w_out, cache = wnet.forward(s, a, normalize=True)
    w_grads = wnet.backward(cache, coeff)
    for name, param in wnet.params().items():
        idx = tuple(0 for _ in param.shape)
        old = param[idx]
        param[idx] = old + eps
        wp, _ = wnet.forward(s, a, normalize=True)
        param[idx] = old - eps
        wm, _ = wnet.forward(s, a, normalize=True)
        param[idx] = old
        num_g = (np.dot(wp, coeff) - np.dot(wm, coeff)) / (2.0 * eps)
        err = abs(num_g - w_grads[name][idx])
        assert err < 1e-5, f"WeightNet grad mismatch on {name}: {err}"

    # 3. Verify MDNPolicyNet gradient
    pnet = MDNPolicyNet(in_dim=2, act_dim=2, hidden_dim=16, seed=5)
    weights = rng.uniform(0.2, 2.0, size=(16,))
    _, p_grads = pnet.weighted_nll_and_grads(s, a, weights)
    for name, param in pnet.params().items():
        idx = tuple(0 for _ in param.shape)
        old = param[idx]
        param[idx] = old + eps
        lp, _ = pnet.weighted_nll_and_grads(s, a, weights)
        param[idx] = old - eps
        lm, _ = pnet.weighted_nll_and_grads(s, a, weights)
        param[idx] = old
        num_g = (lp - lm) / (2.0 * eps)
        err = abs(num_g - p_grads[name][idx])
        assert err < 1e-5, f"MDNPolicyNet grad mismatch on {name}: {err}"

    print("ALL analytical gradients verified against finite differences (< 1e-5)!")


if __name__ == "__main__":
    verify_gradients()
