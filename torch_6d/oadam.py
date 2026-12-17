"""
Optimistic Adam (OAdam) PyTorch Optimizer (Daskalakis et al., 2018).

Implements the exact optimistic minimax step:
    param <- param +/- lr * (2 * step_t - step_{t-1})
which injects implicit Hamiltonian energy dissipation -(eta^2 / 2) nabla ||F(z)||^2
for last-iterate convergence in Primal-Dual saddle-point games.
"""

import math
import torch
from torch.optim import Optimizer


class OptimisticAdam(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.5, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        maximize: bool = False,
        optimistic: bool = True,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            maximize=maximize,
            optimistic=optimistic,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            sign = 1.0 if group["maximize"] else -1.0
            optimistic = group["optimistic"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["prev_step"] = torch.zeros_like(p)

                state["step"] += 1
                t = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                prev_step = state["prev_step"]

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t

                denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                step_now = (exp_avg / bc1) / denom

                if optimistic and t > 1:
                    delta = 2.0 * step_now - prev_step
                else:
                    delta = step_now

                prev_step.copy_(step_now)

                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(delta, alpha=sign * lr)

        return loss
