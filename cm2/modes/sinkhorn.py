"""Sinkhorn-Knopp projection onto the equipartitioned transport polytope.

This is the piece that makes the distillation budget a *constraint* rather than a
label.  Given the mode-similarity logits of a batch, it returns a soft assignment
whose columns carry equal mass, so no mode can absorb an arbitrary share of the
data and no mode can be left empty by the objective.

Non-distributed; mirrors SwAV's ``main_swav.py`` at ``world_size=1``.
Reference: Caron et al., NeurIPS 2020; Cuturi, NeurIPS 2013.
"""
import torch

@torch.no_grad()
def sinkhorn(out: torch.Tensor, eps: float, n_iter: int) -> torch.Tensor:
    """Non-distributed Sinkhorn-Knopp. Mirrors SwAV main_swav.py with world_size=1.

    Args:
        out:    [B, K] prototype-similarity logits.
        eps:    temperature in the exponentiation step.
        n_iter: number of Sinkhorn iterations (SwAV default: 3).

    Returns:
        Q: [B, K] soft assignment; columns equipartitioned, rows sum to 1.
    """
    Q = torch.exp(out / eps).t()           # [K, B]
    Q /= Q.sum()
    K, B = Q.shape
    for _ in range(n_iter):
        Q /= Q.sum(dim=1, keepdim=True)
        Q /= K
        Q /= Q.sum(dim=0, keepdim=True)
        Q /= B
    Q *= B
    return Q.t()                            # [B, K]

