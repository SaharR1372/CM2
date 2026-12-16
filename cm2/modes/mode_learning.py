"""Mode learning by online clustering -- the CM-squared objective and its ablation.

Two variants, selected by ``modes.method`` in the config:

  ``xmodal``   The method.  Two mode banks, cross-modal swapped prediction: the
               image representation predicts the text-side code and the text
               representation predicts the image-side code, plus the mode-level
               contrastive term ``L_CM`` and the mode-anchoring term ``L_anc``.
               Because the objective fixes the shared index, the pairing afterwards
               is the identity -- no Hungarian.

  ``dual``     The ablation: two banks trained independently (caption pairs for
               text, an image/caption manifold mixup for image), then paired by
               Hungarian on the co-occurrence table.  This is "learned modes, but
               matched the PDS way", and it isolates what the swapped objective
               buys over better clustering alone.

The balanced-assignment (Sinkhorn) and swapped-prediction formulation follows SwAV:
Caron et al., "Unsupervised Learning of Visual Features by Contrasting Cluster
Assignments", NeurIPS 2020.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cm2.losses.anchoring import mode_anchoring_loss
from cm2.losses.contrastive import mode_contrastive_loss
from cm2.losses.swap import cross_modal_swap_loss, two_view_swap_loss
from cm2.modes.refine import refine_modes

def _hparams(args):
    return dict(
        n_iters=getattr(args, 'mode_iters', 1000),
        lr=getattr(args, 'mode_lr', 1e-2),
        temperature=getattr(args, 'mode_temperature', 0.1),
        sinkhorn_eps=getattr(args, 'sinkhorn_eps', 0.05),
        sinkhorn_iters=getattr(args, 'sinkhorn_iters', 3),
        log_every=getattr(args, 'mode_log_every', 50),
    )

def _train_two_view_modes(sample_views, K, D, device, hp, tag=""):
    """Generic two-view swapped-prediction loop over one mode bank.

    Args:
        sample_views: callable(step) -> (z_a, z_b), each [B, D], L2-normalized,
                      on `device`. Re-called every step so views can be resampled
                      (caption pairs, mixup lambda) for stochastic augmentation.
        K, D:         number of modes and embedding dim.
        device:       torch device.
        hp:           hyperparameter dict from _hparams.
        tag:          string prefix for logging.

    Returns:
        W: [K, D] numpy array, L2-normalized mode rows.
    """
    prototypes = nn.Linear(D, K, bias=False).to(device)
    with torch.no_grad():
        prototypes.weight.data = F.normalize(prototypes.weight.data, dim=1)
    optimizer = torch.optim.AdamW(prototypes.parameters(), lr=hp['lr'], weight_decay=0.0)

    for step in range(hp['n_iters']):
        with torch.no_grad():
            prototypes.weight.data = F.normalize(prototypes.weight.data, dim=1)

        z_a, z_b = sample_views(step)
        out_a = prototypes(z_a)            # [B, K]
        out_b = prototypes(z_b)            # [B, K]

        loss, q_a = two_view_swap_loss(out_a, out_b, hp)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % hp['log_every'] == 0 or step == hp['n_iters'] - 1:
            with torch.no_grad():
                hard = q_a.argmax(dim=1)
                occ = torch.bincount(hard, minlength=K).float()
                print(f"[CM2{tag}] step={step:5d}  loss={loss.item():.4f}  "
                      f"occ(min/max/std)={int(occ.min())}/{int(occ.max())}/{occ.std().item():.1f}")

    with torch.no_grad():
        prototypes.weight.data = F.normalize(prototypes.weight.data, dim=1)
    return prototypes.weight.detach().cpu().numpy()

# --------------------------------------------------------------------------- #
def _build_caption_groups(img_ids: np.ndarray, device):
    """Group row indices by image id, keeping only images with >= 2 captions.

    Returns:
        padded:  [G, L_max] long tensor of row indices, padded with the group's
                 own first index (harmless: only positions < lengths are read).
        lengths: [G] long tensor of caption counts per surviving group.
    """
    order = np.argsort(img_ids, kind='stable')
    sorted_ids = img_ids[order]
    groups = []
    start = 0
    for i in range(1, len(sorted_ids) + 1):
        if i == len(sorted_ids) or sorted_ids[i] != sorted_ids[start]:
            rows = order[start:i]
            if len(rows) >= 2:
                groups.append(rows)
            start = i
    if len(groups) == 0:
        raise ValueError("No image has >= 2 surviving captions; cannot form text views.")

    lengths = np.array([len(g) for g in groups], dtype=np.int64)
    L_max = int(lengths.max())
    padded = np.zeros((len(groups), L_max), dtype=np.int64)
    for gi, g in enumerate(groups):
        padded[gi, :len(g)] = g
        padded[gi, len(g):] = g[0]
    return (torch.from_numpy(padded).to(device),
            torch.from_numpy(lengths).to(device))


def _train_text_modes(txt_embeds, img_ids, K, args):
    """Text modes: two distinct captions of an image are the two views."""
    device = getattr(args, 'device', 'cuda')
    D = txt_embeds.shape[1]
    hp = _hparams(args)

    z_txt = F.normalize(torch.from_numpy(txt_embeds).float().to(device), dim=1)
    padded, lengths = _build_caption_groups(img_ids, device)
    G = padded.shape[0]
    print(f"[CM2-dual/text] K={K}, D={D}, groups(images>=2cap)={G}, iters={hp['n_iters']}")

    def sample_views(step):
        # per image, sample two distinct caption positions
        r1 = (torch.rand(G, device=device) * lengths.float()).long()
        r2 = (torch.rand(G, device=device) * (lengths.float() - 1)).long()
        r2 = r2 + (r2 >= r1).long()                    # ensure r2 != r1
        rows_a = padded[torch.arange(G, device=device), r1]
        rows_b = padded[torch.arange(G, device=device), r2]
        return z_txt[rows_a], z_txt[rows_b]

    return _train_two_view_modes(sample_views, K, D, device, hp, tag="-dual/text")


def _train_image_modes(img_embeds, txt_embeds, K, args):
    """Image modes: view A = image embed, view B = manifold mixup with the
    positive caption, z_mix = lam*z_img + (1-lam)*z_txt, lam ~ Beta(a, a), mixed
    in raw CLIP space then re-normalized."""
    device = getattr(args, 'device', 'cuda')
    D, N = img_embeds.shape[1], img_embeds.shape[0]
    hp = _hparams(args)
    mixup_alpha = getattr(args, 'mixup_alpha', 1.0)

    img_raw = torch.from_numpy(img_embeds).float().to(device)
    txt_raw = torch.from_numpy(txt_embeds).float().to(device)
    z_img = F.normalize(img_raw, dim=1)
    beta = torch.distributions.Beta(torch.tensor(mixup_alpha, device=device),
                                    torch.tensor(mixup_alpha, device=device))
    print(f"[CM2-dual/image] K={K}, D={D}, N={N}, iters={hp['n_iters']}, "
          f"mixup~Beta({mixup_alpha},{mixup_alpha})")

    def sample_views(step):
        lam = beta.sample((N, 1))                       # [N, 1], per-sample
        z_mix = lam * img_raw + (1.0 - lam) * txt_raw   # raw CLIP space
        return z_img, F.normalize(z_mix, dim=1)

    return _train_two_view_modes(sample_views, K, D, device, hp, tag="-dual/image")


def learn_modes_dual(img_embeds: np.ndarray, txt_embeds: np.ndarray, img_ids: np.ndarray, args):
    """Two mode banks (image, text), then PDS post-clustering with Hungarian.

    Trains W_txt (caption-pair views) and W_img (image<->caption mixup views)
    independently, then runs the shared PDS post-clustering workflow with
    Hungarian co-occurrence matching to pair the two sets.

    Args:
        img_embeds: [N, D] raw CLIP image embeddings (pruned survivors).
        txt_embeds: [N, D] raw CLIP text embeddings (pruned survivors).
        img_ids:    [N]    image id per row (for grouping captions of an image).

    Returns:
        (matched_img_centers, matched_txt_centers), each [K, D].
    """
    K = args.num_pairs
    W_txt = _train_text_modes(txt_embeds, img_ids, K, args)
    W_img = _train_image_modes(img_embeds, txt_embeds, K, args)
    return refine_modes(img_embeds, txt_embeds, W_img, W_txt, args,
                            hungarian=True, tag="-dual")


def learn_modes_xmodal(img_embeds: np.ndarray, txt_embeds: np.ndarray, args):
    """Cross-modal swapped prediction over two mode banks.

    The swapped-prediction loss is

        L_swap = -1/B sum_i [ (q_i^T)^T log p_i^I  +  (q_i^I)^T log p_i^T ]

    i.e. the IMAGE representation predicts the TEXT-side mode assignment and
    the TEXT representation predicts the IMAGE-side mode assignment, with two
    mode matrices C^I, C^T and codes q from Sinkhorn on each modality's own
    similarity matrix. Total objective adds the mode-level contrastive term:

        L_total = L_swap + lambda_mode * L_CM  (+ lambda_anc * L_anc)

    The swap itself carries the cross-modal signal, so index alignment is
    enforced by the objective rather than merely preserved from initialization.

    No caption grouping and no mixup: rows of img_embeds and txt_embeds are
    already the paired views.
    """
    device = getattr(args, 'device', 'cuda')
    K, D, N = args.num_pairs, img_embeds.shape[1], img_embeds.shape[0]
    hp = _hparams(args)
    cm_lambda = getattr(args, 'cm_lambda', 1.0)
    cm_temp = getattr(args, 'cm_temperature', 0.1)
    cm_warmup = getattr(args, 'cm_warmup', 10)
    shared_init = getattr(args, 'xmodal_shared_init', True)
    cm_negatives = getattr(args, 'cm_negatives', True)
    # L_anc: pull the modes onto the raw-scale centroids of the samples they own, so the
    # bank is directly decodable and the agreement-cell refinement pass is unnecessary.
    # 0.0 disables anchoring: rows stay unit-norm.
    anchor_lambda = float(getattr(args, 'anchor_lambda', 0.0))
    # Optimizer-only control for L_anc. The anchored arm changes three things at once:
    # the L_anc term itself, a bank initialised at the real embedding norm, and an lr
    # scaled to match. With this flag the last two are applied WITHOUT the loss term, so
    # any residual gain is attributable to the changed optimisation scale rather than to
    # anchoring. It is an ablation setting, not part of the method.
    anchor_optim_only = bool(getattr(args, 'anchor_optim_only', False))
    raw_bank = (anchor_lambda > 0.0) or anchor_optim_only

    img_raw = torch.from_numpy(img_embeds).float().to(device)
    txt_raw = torch.from_numpy(txt_embeds).float().to(device)
    z_img = F.normalize(img_raw, dim=1)
    z_txt = F.normalize(txt_raw, dim=1)

    proto_img = nn.Linear(D, K, bias=False).to(device)
    proto_txt = nn.Linear(D, K, bias=False).to(device)
    with torch.no_grad():
        proto_img.weight.data = F.normalize(proto_img.weight.data, dim=1)
        if shared_init:
            proto_txt.weight.data = proto_img.weight.data.clone()
        else:
            proto_txt.weight.data = F.normalize(proto_txt.weight.data, dim=1)
        if raw_bank:
            # Start the bank at the real embedding scale, so the anchoring term only has
            # to adjust the direction rather than also grow the norm from 1.
            proto_img.weight.data *= float(np.linalg.norm(img_embeds, axis=1).mean())
            proto_txt.weight.data *= float(np.linalg.norm(txt_embeds, axis=1).mean())
    # AdamW's step size is scale-free per parameter, so a bank that starts at norm ~18
    # needs a proportionally larger learning rate to move as far per step as a unit one.
    lr = hp['lr'] * (float(np.linalg.norm(img_embeds, axis=1).mean()) if raw_bank else 1.0)
    optimizer = torch.optim.AdamW(list(proto_img.parameters()) + list(proto_txt.parameters()),
                                  lr=lr, weight_decay=0.0)

    print(f"[CM2] K={K}, D={D}, N={N}, iters={hp['n_iters']}, "
          f"lambda_mode={cm_lambda}, tau_m={cm_temp}, warmup={cm_warmup}, "
          f"shared_init={shared_init}, lambda_anc={anchor_lambda}, "
          f"anchor_optim_only={anchor_optim_only}")

    for step in range(hp['n_iters']):
        if not raw_bank:
            # Unanchored path: rows are renormalised in place every step.
            with torch.no_grad():
                proto_img.weight.data = F.normalize(proto_img.weight.data, dim=1)
                proto_txt.weight.data = F.normalize(proto_txt.weight.data, dim=1)
            C_img_u, C_txt_u = proto_img.weight, proto_txt.weight
        else:
            # With L_anc the bank carries a scale, so it must not be renormalised in
            # place. The swap and contrastive terms see a normalised *view*, leaving
            # them numerically identical to the unanchored path.
            C_img_u = F.normalize(proto_img.weight, dim=1)
            C_txt_u = F.normalize(proto_txt.weight, dim=1)

        out_img = z_img @ C_img_u.t()              # [N, K]  -> p^I
        out_txt = z_txt @ C_txt_u.t()              # [N, K]  -> p^T
        # the swap: the text code supervises the image prediction and vice versa
        loss_i, loss_t, q_img, q_txt = cross_modal_swap_loss(out_img, out_txt, hp)
        loss = loss_i + loss_t

        l_cm_val = 0.0
        if step >= cm_warmup:
            l_cm = mode_contrastive_loss(C_img_u, C_txt_u, cm_temp,
                              negatives=cm_negatives)
            loss = loss + cm_lambda * l_cm
            l_cm_val = l_cm.item()

        l_anc_val = 0.0
        if anchor_lambda > 0.0:
            l_anc_i, _ = mode_anchoring_loss(proto_img.weight, q_img, img_raw)
            l_anc_t, _ = mode_anchoring_loss(proto_txt.weight, q_txt, txt_raw)
            l_anc = l_anc_i + l_anc_t
            loss = loss + anchor_lambda * l_anc
            l_anc_val = l_anc.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % hp['log_every'] == 0 or step == hp['n_iters'] - 1:
            with torch.no_grad():
                diag = (F.normalize(proto_img.weight, dim=1)
                        * F.normalize(proto_txt.weight, dim=1)).sum(dim=1).mean().item()
                agree = (out_img.argmax(1) == out_txt.argmax(1)).float().mean().item()
                occ = torch.bincount(q_img.argmax(1), minlength=K).float()
                nrm = proto_img.weight.norm(dim=1).mean().item()
            print(f"[CM2] step={step:5d}  L_i={loss_i.item():.4f}  "
                  f"L_t={loss_t.item():.4f}  L_CM={l_cm_val:.4f}  L_anc={l_anc_val:.4f}  "
                  f"diag_cos={diag:.3f}  agree={agree:.3f}  "
                  f"occ(min/max)={int(occ.min())}/{int(occ.max())}  |C|={nrm:.2f}")

    with torch.no_grad():
        if not raw_bank:
            proto_img.weight.data = F.normalize(proto_img.weight.data, dim=1)
            proto_txt.weight.data = F.normalize(proto_txt.weight.data, dim=1)
        else:
            real_i = float(np.linalg.norm(img_embeds, axis=1).mean())
            real_t = float(np.linalg.norm(txt_embeds, axis=1).mean())
            mode = "L_anc active" if anchor_lambda > 0 else "optimizer-only ablation (no L_anc)"
            print(f"[CM2] {mode}: learned |C^I|="
                  f"{proto_img.weight.norm(dim=1).mean().item():.2f} (real {real_i:.2f}), "
                  f"|C^T|={proto_txt.weight.norm(dim=1).mean().item():.2f} (real {real_t:.2f})")
    W_img = proto_img.weight.detach().cpu().numpy()
    W_txt = proto_txt.weight.detach().cpu().numpy()

    # the swap objective aligns slot k across modalities -> identity matching
    return refine_modes(img_embeds, txt_embeds, W_img, W_txt, args,
                            hungarian=False, tag="-xmodal")
