"""Invariant Risk Minimization penalty.

Implements the penalty term from Arjovsky et al. (2019). For each
environment we compute the gradient of the loss with respect to a dummy
scalar classifier ``w`` evaluated at w = 1.0; the squared norm of that
gradient is the penalty.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def irm_penalty(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-environment IRM penalty: ||d/dw  L(w * logits, y) |_{w=1}||^2.

    ``logits`` and ``targets`` must come from a single environment.
    """
    scale = torch.tensor(1.0, requires_grad=True, device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits * scale, targets)
    grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
    return (grad ** 2).sum()


def irm_loss(
    env_logits: list[torch.Tensor],
    env_targets: list[torch.Tensor],
    penalty_weight: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """Total IRM loss = mean ERM per env + penalty_weight * mean penalty.

    Following the original paper, we normalize the ERM term by the penalty
    weight when it gets large, to keep optimization well-conditioned.
    """
    erms = []
    penalties = []
    for logits, y in zip(env_logits, env_targets):
        erms.append(F.binary_cross_entropy_with_logits(logits, y))
        penalties.append(irm_penalty(logits, y))

    erm = torch.stack(erms).mean()
    pen = torch.stack(penalties).mean()

    # Normalize the ERM term when the penalty weight is high so it does
    # not get dwarfed (Arjovsky et al., 2019, Sec. 4).
    loss = erm + penalty_weight * pen
    if penalty_weight > 1.0:
        loss = loss / penalty_weight
    return loss, {"erm": erm.detach().item(), "penalty": pen.detach().item()}
