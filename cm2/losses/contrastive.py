"""The mode-level contrastive term, L_CM.

InfoNCE between the two mode banks themselves -- not between samples.  Positives
sit on the diagonal, so image mode k is pulled onto text mode k, and the
off-diagonal negatives are what stop every mode pair from collapsing onto one
shared direction.

Only expressible because the modes are trainable parameters; a post-hoc matching
step has nothing to attach this loss to.
"""
import torch
import torch.nn.functional as F

def mode_contrastive_loss(W_img, W_txt, temp, negatives=True):
    """Symmetric InfoNCE between the two mode banks, positives on the
    diagonal (image mode k <-> text mode k). Differentiable in both
    matrices; rows are L2-normalized so the logits are cosine similarities.

    `negatives=False` keeps only the positive term, -cos(c_k^I, c_k^T)/temp,
    dropping the off-diagonal denominator. This is the ablation that isolates
    what the negatives are for. They are NOT a diversity mechanism: without
    them the alignment objective is maximized by the degenerate solution in
    which every mode pair collapses onto a single shared direction, which
    scores perfect cross-modal agreement while representing one concept. The
    negatives are an anti-collapse constraint that makes high agreement
    non-trivial.
    """
    K = W_img.shape[0]
    zi = F.normalize(W_img, dim=1)
    zt = F.normalize(W_txt, dim=1)
    if not negatives:
        return -(zi * zt).sum(dim=1).mean() / temp
    logits = (zi @ zt.t()) / temp                 # [K, K]
    labels = torch.arange(K, device=W_img.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
