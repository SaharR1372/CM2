"""The swapped-prediction objective.

One modality's representation predicts the other modality's mode assignment.
This is what ties the two mode banks to a shared index during optimisation,
instead of recovering the correspondence afterwards with a linear assignment.

The codes produced by Sinkhorn are constant targets: no gradient flows through
them, so the only trainable quantities are the two mode banks.
"""
import torch
import torch.nn.functional as F

from cm2.modes.sinkhorn import sinkhorn

def two_view_swap_loss(out_a, out_b, hp):
    """Two-view swapped-prediction loss on one mode bank. Returns (loss, q_a)."""
    with torch.no_grad():
        q_a = sinkhorn(out_a, hp['sinkhorn_eps'], hp['sinkhorn_iters'])
        q_b = sinkhorn(out_b, hp['sinkhorn_eps'], hp['sinkhorn_iters'])
    loss_a_pred_b = -(q_b * F.log_softmax(out_a / hp['temperature'], dim=1)).sum(dim=1).mean()
    loss_b_pred_a = -(q_a * F.log_softmax(out_b / hp['temperature'], dim=1)).sum(dim=1).mean()
    return 0.5 * (loss_a_pred_b + loss_b_pred_a), q_a



def cross_modal_swap_loss(out_img, out_txt, hp):
    """Swapped prediction: the image predicts the text code and the text predicts the image code.

    Args:
        out_img: [N, K] image-side mode logits, ``z_img @ C_I.T``.
        out_txt: [N, K] text-side mode logits, ``z_txt @ C_T.T``.
        hp:      hyperparameter dict (``temperature``, ``sinkhorn_eps``, ``sinkhorn_iters``).

    Returns:
        (loss_img, loss_txt, q_img, q_txt); the objective is ``loss_img + loss_txt`` and
        the codes are returned for the anchoring term and the occupancy diagnostics.
    """
    with torch.no_grad():
        q_img = sinkhorn(out_img, hp['sinkhorn_eps'], hp['sinkhorn_iters'])
        q_txt = sinkhorn(out_txt, hp['sinkhorn_eps'], hp['sinkhorn_iters'])
    loss_i = -(q_txt * F.log_softmax(out_img / hp['temperature'], dim=1)).sum(dim=1).mean()
    loss_t = -(q_img * F.log_softmax(out_txt / hp['temperature'], dim=1)).sum(dim=1).mean()
    return loss_i, loss_t, q_img, q_txt
