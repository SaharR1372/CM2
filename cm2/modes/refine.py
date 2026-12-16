"""Refinement: turn a trained mode bank into the K pairs that get decoded.

Assign every real pair to a mode in each modality, pair the two banks (identity
when the objective already shares the index, Hungarian when it does not),
re-centroid each matched pair to the mean of its agreement cell, and sort by
cross-modal cosine similarity.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from cm2.modes.sinkhorn import sinkhorn

def refine_modes(img_embeds, txt_embeds, W_img, W_txt, args, hungarian, tag=""):
    """Run the PDS post-k-means workflow with learned modes as the centers.

    Identical to PDS's match_and_sort_centers, substituting the learned mode banks
    for the k-means cluster centers:
      1. assign every sample to a mode in each modality (see `readout` below).
      2. match image-cluster i with text-cluster j:
           - hungarian=True  : co-occurrence count table -> linear_sum_assignment
                               (the `dual` miner: two independently trained banks).
           - hungarian=False : identity (i == j) -- the `xmodal` objective already
                               ties the two banks to a shared index.
      3. RE-CENTROID each matched pair to the mean of its co-occurrence-cell
         embeddings (see `fallback` for what happens when that cell is empty).
      4. Cosine-sort the matched pairs (descending cross-modal similarity).

    Two knobs control steps 1 and 3.

    `args.refine_readout`:
      'argmax'   -- cosine argmax against each mode bank (default).
      'sinkhorn' -- read the assignment out through the Sinkhorn transport plan,
                    so the partition follows the equipartition constraint the
                    modes were trained under.

    `args.refine_fallback` -- what to do when a co-occurrence cell is empty:
      'prototype' -- emit the mode rows W[i], W[j] directly (default; the PDS
                     behaviour).
      'paired'    -- take both halves from the same rows: the single-modality
                     cell of one side, else the nearest real pair.
      'cascade'   -- fall back to each modality's single-modality cell mean,
                     then to the nearest real embedding.
    """
    device = getattr(args, 'device', 'cuda')
    readout = getattr(args, 'refine_readout', 'argmax')
    fallback = getattr(args, 'refine_fallback', 'prototype')
    K = W_img.shape[0]
    z_img = F.normalize(torch.from_numpy(img_embeds).float().to(device), dim=1)
    z_txt = F.normalize(torch.from_numpy(txt_embeds).float().to(device), dim=1)
    # Normalise for the assignment. With `loss.anchor_lambda` active the mode rows carry a
    # magnitude, and an unnormalised dot product would let the longest rows win the argmax
    # regardless of direction. Without anchoring the rows are already unit-norm, so this is
    # a no-op there.
    W_img_t = F.normalize(torch.from_numpy(W_img).float().to(device), dim=1)
    W_txt_t = F.normalize(torch.from_numpy(W_txt).float().to(device), dim=1)

    out_img, out_txt = z_img @ W_img_t.t(), z_txt @ W_txt_t.t()
    if readout == 'sinkhorn':
        eps = getattr(args, 'sinkhorn_eps', 0.05)
        n_it = getattr(args, 'refine_sinkhorn_iters', 30)
        out_img = sinkhorn(out_img, eps, n_it)
        out_txt = sinkhorn(out_txt, eps, n_it)
    img_labels = out_img.argmax(dim=1).cpu().numpy()
    txt_labels = out_txt.argmax(dim=1).cpu().numpy()
    del out_img, out_txt

    if hungarian:
        cooc = np.zeros((K, K), dtype=np.int64)
        np.add.at(cooc, (img_labels, txt_labels), 1)
        img_idxs, txt_idxs = linear_sum_assignment(-cooc)   # full K-permutation
    else:
        img_idxs = txt_idxs = np.arange(K)                  # identity (shared set)

    # --- source: what actually gets decoded --------------------------------- #
    # 'cell_mean' (default): replace each learned mode by the mean embedding of its
    # agreement set.  'learned_mode': decode the learned mode itself.  A bank trained
    # without anchoring is unit-norm, so it is rescaled to the mean norm of the real
    # embeddings, which is the scale the decoder expects.
    source = getattr(args, 'refine_source', 'cell_mean')
    if source == 'learned_mode':
        gi = float(np.linalg.norm(img_embeds, axis=1).mean())
        gt = float(np.linalg.norm(txt_embeds, axis=1).mean())
        mi, mt = W_img[img_idxs], W_txt[txt_idxs]
        # Rescale only if the bank has no scale of its own. Trained without
        # `loss.anchor_lambda` the rows are unit-norm and the decoder would receive noise;
        # trained with it they carry an explicitly learned scale and must be left alone;
        # rescaling here would be a second, confounded intervention.
        ni = float(np.linalg.norm(mi, axis=1).mean())
        raw_bank = (getattr(args, 'anchor_lambda', 0.0) > 0
                    or getattr(args, 'anchor_optim_only', False))
        if not raw_bank:
            mi, mt = mi * gi, mt * gt
            print(f"[refine{tag}] decoding the LEARNED modes, rescaled from unit norm to "
                  f"the real embedding norm ({gi:.2f} img / {gt:.2f} txt); agreement-cell replacement skipped")
        else:
            print(f"[refine{tag}] decoding the LEARNED modes as they are -- the bank "
                  f"already carries a scale (|C^I|={ni:.2f}, real {gi:.2f}); "
                  f"agreement-cell replacement skipped entirely")
        nmi = mi / np.linalg.norm(mi, axis=1, keepdims=True)
        nmt = mt / np.linalg.norm(mt, axis=1, keepdims=True)
        order = np.argsort((nmi * nmt).sum(axis=1))[::-1]
        return mi[order], mt[order]

    # nearest real row per mode -- the last resort of 'cascade' and 'paired', computed once
    if fallback in ('cascade', 'paired'):
        nn_img = (z_img @ W_img_t.t()).argmax(dim=0).cpu().numpy()   # [K]
        nn_txt = (z_txt @ W_txt_t.t()).argmax(dim=0).cpu().numpy()   # [K]

    matched_img, matched_txt = [], []
    n_agree, n_single, n_nn = 0, 0, 0
    for i, j in zip(img_idxs, txt_idxs):
        mask = (img_labels == i) & (txt_labels == j)
        if mask.sum() > 0:
            n_agree += 1
            matched_img.append(img_embeds[mask].mean(axis=0))   # re-centroid: cell mean
            matched_txt.append(txt_embeds[mask].mean(axis=0))
            continue
        if fallback == 'prototype':
            matched_img.append(W_img[i])
            matched_txt.append(W_txt[j])
            continue
        mi, mj = (img_labels == i), (txt_labels == j)
        if fallback == 'paired':
            # An empty agreement cell means mode k's images and captions do not
            # co-occur.  Both halves are taken from the same rows, so the
            # emitted pair is consistent by construction.
            rows = mi if mi.sum() > 0 else mj
            if rows.sum() > 0:
                matched_img.append(img_embeds[rows].mean(axis=0))
                matched_txt.append(txt_embeds[rows].mean(axis=0))
                n_single += 1
            else:
                r = nn_img[i]
                matched_img.append(img_embeds[r]); matched_txt.append(txt_embeds[r])
                n_nn += 1
            continue
        # cascade: single-modality cell mean, else nearest real embedding
        if mi.sum() > 0:
            matched_img.append(img_embeds[mi].mean(axis=0)); n_single += 1
        else:
            matched_img.append(img_embeds[nn_img[i]]); n_nn += 1
        if mj.sum() > 0:
            matched_txt.append(txt_embeds[mj].mean(axis=0)); n_single += 1
        else:
            matched_txt.append(txt_embeds[nn_txt[j]]); n_nn += 1
    matched_img = np.stack(matched_img, axis=0)
    matched_txt = np.stack(matched_txt, axis=0)
    n_empty = K - n_agree
    print(f"[refine{tag}] matched {K} pairs  readout={readout} fallback={fallback}  "
          f"({n_agree} from the agreement cell, {n_empty} empty -> "
          f"{n_single} single-modality cell / {n_nn} nearest-real)")
    if fallback != 'prototype':
        norms = np.linalg.norm(matched_img, axis=1)
        assert norms.min() > 2.0, f"off-scale center survived the cascade: min norm {norms.min():.3f}"

    # Order the pairs by cross-modal agreement so that slot 0 is the most confidently
    # paired mode. Downstream training is order-invariant; this only makes the emitted
    # set easier to inspect.
    ni = matched_img / np.linalg.norm(matched_img, axis=1, keepdims=True)
    nt = matched_txt / np.linalg.norm(matched_txt, axis=1, keepdims=True)
    order = np.argsort((ni * nt).sum(axis=1))[::-1]
    return matched_img[order], matched_txt[order]

