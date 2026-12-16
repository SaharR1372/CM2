"""L_anc -- mode anchoring: pull each mode toward the raw-scale centroid of the samples it owns.

The swap and mode-contrastive objectives act on L2-normalised mode rows, which carry
direction but no magnitude, whereas the unCLIP decoder consumes raw-scale CLIP
embeddings.  This term gives the bank a scale of its own.  At every step the soft,
raw-scale centroid implied by the current transport plan is computed and each mode is
pulled toward it:

    m_k   = sum_i Q_ki z_i / sum_i Q_ki          (raw embeddings, not normalised)
    L_anc = mean_k || c_k - sg(m_k) ||^2 / || sg(m_k) ||^2

The target is a statistic of the real data, and the loss is normalised by the target's
own magnitude so that one weight transfers across datasets and budgets (following the
design rule of Malakshan et al., WACV 2025).

The swap and contrastive losses are computed on ``normalize(C)``, so this term adds a
raw-space anchor to a parameterisation those losses otherwise constrain only
directionally.  With it, ``refine.source: learned_mode`` decodes the learned modes
directly, without the agreement-cell replacement step.

``loss.anchor_optim_only`` applies the same bank initialisation scale and learning-rate
scaling without this term (see ``cm2/modes/mode_learning.py``); it is provided as an ablation.
"""


def mode_anchoring_loss(C, Q, Z, eps=1e-8):
    """Pull each mode onto the soft centroid of the samples assigned to it.

    Args:
        C: [K, D] mode bank, **unnormalised** -- this term is what gives it a scale.
        Q: [N, K] transport plan from Sinkhorn. Treated as a constant target: detached
           here as well as at its source, so no gradient reaches the assignment.
        Z: [N, D] raw (unnormalised) embeddings. Raw is the point -- the magnitude these
           carry is exactly what a normalised mode bank cannot represent.

    Returns:
        (loss, m) with m the [K, D] soft centroids, returned for logging.
    """
    Q = Q.detach()
    w = Q.t()                                   # [K, N]
    mass = w.sum(dim=1, keepdim=True)           # [K, 1]
    m = (w @ Z) / mass.clamp_min(eps)           # [K, D] soft centroid, raw scale
    m = m.detach()
    num = (C - m).pow(2).mean(dim=1)
    den = m.pow(2).mean(dim=1).clamp_min(eps)
    return (num / den).mean(), m
