from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import torch

def update(p_data, alpha, weight_decay, beta_1, beta_2, grad, m, v, alpha_t, eps):
    p_data -= alpha * weight_decay * p_data

    m *= beta_1
    m += ((1 - beta_1) * grad)

    v *= beta_2
    v += ((1 - beta_2) * torch.square(grad))

    # Apply adjusted gradient step
    p_data -= alpha_t * m / (torch.sqrt(v) + eps)

compiled_update = torch.compile(update, dynamic=True)


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.parameter.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):
        loss = None
        if closure is not None:
            loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("Adam does not support sparse gradients")

                state = self.state[p]
                alpha = group["lr"]
                beta_1, beta_2 = group["betas"]
                eps = group["eps"]
                t = state.get("t", 1)
                weight_decay = group["weight_decay"]
                
                if 'm' not in state:
                    state['m'] = torch.zeros_like(grad)
                if 'v' not in state:
                    state['v'] = torch.zeros_like(grad)

                # Apply weight decay
                alpha_t = alpha * (math.sqrt(1 - (beta_2**t)) / (1 - (beta_1**t)))

                compiled_update(p.data, alpha, weight_decay,
                                beta_1, beta_2, grad,
                                state['m'], state['v'],
                                alpha_t, eps)                

                state["t"] = t + 1
        return loss