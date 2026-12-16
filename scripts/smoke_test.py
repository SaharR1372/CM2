#!/usr/bin/env python
"""Fast offline checks: no dataset, no GPU, no diffusion decoder.

    python scripts/smoke_test.py

Covers the parts that are cheap to break and expensive to notice: config loading and
inheritance, run-tag uniqueness (two configs sharing a tag silently evaluate each
other's cached artifacts), the mode miners and losses on synthetic embeddings, and
the evaluation loop.  Run it after touching anything in cm2/.
"""
import argparse
import glob
import os
import sys

import numpy as np

# run from anywhere: the checks read configs/ and import cm2/ from the repo root
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)


def check_configs():
    from cm2.config import load_config
    from cm2.engine.distill import run_tag
    seen, n = {}, 0
    for p in sorted(glob.glob('configs/**/*.yaml', recursive=True)):
        if os.path.basename(p).startswith('_') or p.endswith('base.yaml'):
            continue    # shared bases, not runnable configs
        cfg = load_config(p)
        key = (cfg.data.dataset, cfg.data.num_pairs, run_tag(cfg))
        if key in seen:
            raise AssertionError(f'tag collision: {p} and {seen[key]} both resolve to {key}\n'
                                 '  two configs sharing a tag read each other\'s cached modes')
        seen[key] = p
        n += 1
    return f'{n} configs load, all tags unique'


def _fake_pairs(N=600, D=64, M=8, seed=0):
    """M well-separated modes with anisotropic within-mode spread, paired across modality."""
    rng = np.random.default_rng(seed)
    A = np.diag(np.linspace(2.0, 0.05, D))
    img, txt, ids = [], [], []
    for k in range(M):
        c = rng.normal(size=D) * 8
        n = N // M
        img.append(c + rng.normal(size=(n, D)) @ A)
        txt.append(c * 0.8 + rng.normal(size=(n, D)) @ A)
        ids.append(np.repeat(np.arange(n // 3 + 1), 3)[:n] + k * 1000)
    return (np.concatenate(img).astype(np.float32),
            np.concatenate(txt).astype(np.float32),
            np.concatenate(ids))


def check_miners():
    import torch
    from cm2.config import load_config, to_args
    from cm2.modes import MINERS
    img, txt, ids = _fake_pairs()
    out = []
    for name in ('kmeans', 'xmodal', 'dual'):
        cfg = load_config('configs/ablation/no_anchor_flickr_500.yaml',
                          [f'modes.method={name}', 'data.num_pairs=8', 'modes.iters=30',
                           'modes.log_every=1000'])
        args = to_args(cfg)
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        ci, ct = MINERS[name](img, txt, ids, args)
        assert ci.shape == (8, 64) and ct.shape == (8, 64), f'{name}: {ci.shape} {ct.shape}'
        assert np.isfinite(ci).all() and np.isfinite(ct).all(), f'{name}: non-finite modes'
        out.append(name)
    return 'miners ok: ' + ', '.join(out)


def check_sources():
    """Each `refine.source` must produce the geometry it claims to."""
    import torch
    from cm2.config import load_config, to_args
    from cm2.modes import MINERS
    from cm2.utils import set_seed
    # CLIP-like synthetic data: a strong shared direction plus per-mode residuals.
    rng = np.random.default_rng(5)
    D, M = 64, 12
    mu = rng.normal(size=D); mu /= np.linalg.norm(mu)
    img, txt, ids = [], [], []
    for k in range(M):
        r = rng.normal(size=D); r -= (r @ mu) * mu; r /= np.linalg.norm(r)
        c = (0.73 * mu + np.sqrt(1 - 0.73 ** 2) * r) * 18.5
        img.append(c + rng.normal(scale=1.5, size=(60, D)))
        txt.append(c * 0.7 + rng.normal(scale=1.2, size=(60, D)))
        ids.append(np.repeat(np.arange(20), 3) + k * 1000)
    img = np.concatenate(img).astype(np.float32)
    txt = np.concatenate(txt).astype(np.float32)
    ids = np.concatenate(ids)
    gmu = img.mean(0); gmu /= np.linalg.norm(gmu)
    real_cos = float((img / np.linalg.norm(img, axis=1, keepdims=True) @ gmu).mean())
    real_norm = float(np.linalg.norm(img, axis=1).mean())

    got = {}
    for src in ('cell_mean', 'learned_mode'):
        set_seed(42)
        cfg = load_config('configs/ablation/no_anchor_flickr_500.yaml',
                          ['data.num_pairs=12', 'modes.iters=60', 'modes.log_every=1000',
                           f'refine.source={src}'])
        args = to_args(cfg)
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        ci, _ = MINERS['xmodal'](img, txt, ids, args)
        u = ci / np.linalg.norm(ci, axis=1, keepdims=True)
        got[src] = (float(np.linalg.norm(ci, axis=1).mean()), float((u @ gmu).mean()))

    # the learned modes carry little of the shared component
    assert abs(got['learned_mode'][1]) < 0.15, \
        f"learned modes should be ~orthogonal to the global direction, got {got['learned_mode'][1]:.3f}"
    # the cell mean is shorter than its members
    assert got['cell_mean'][0] < real_norm, 'cell mean is not shorter than the real embeddings'
    return (f"sources ok: learned cos={got['learned_mode'][1]:+.3f} "
            f"(real {real_cos:+.3f}), cell mean {got['cell_mean'][0]:.1f} < real {real_norm:.1f}")


def check_captions():
    from cm2.synth.captions import nearest_neighbor
    rng = np.random.default_rng(0)
    db = rng.normal(size=(400, 32))
    q = db[[3, 7, 11]] + rng.normal(scale=0.01, size=(3, 32))
    got = nearest_neighbor([f's{i}' for i in range(400)], q, db)
    assert got == ['s3', 's7', 's11'], f'caption read-out returned {got}'
    return 'caption read-out ok: each mode retrieves its nearest caption'


def check_anchoring():
    """The raw-centroid target and its relative normalization are implemented exactly."""
    import torch
    from cm2.losses.anchoring import mode_anchoring_loss

    z = torch.tensor([[1.0, 2.0], [3.0, 4.0], [9.0, 1.0]])
    q = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    expected = torch.tensor([[5.0 / 3.0, 8.0 / 3.0], [7.0, 2.0]])
    zero, target = mode_anchoring_loss(expected.clone(), q, z)
    assert torch.allclose(target, expected), f'wrong soft centroids: {target}'
    assert zero.item() < 1e-12, f'loss at centroid is {zero.item()}'

    c = torch.zeros_like(expected, requires_grad=True)
    loss, _ = mode_anchoring_loss(c, q, z)
    loss.backward()
    assert float((c.grad * expected).sum()) < 0, 'gradient does not point toward centroid'
    scaled, _ = mode_anchoring_loss(c.detach() * 7, q, z * 7)
    assert torch.allclose(loss, scaled), 'relative anchoring loss is not scale invariant'
    return 'raw soft-centroid target, gradient, and scale normalization are exact'


def check_anchor_optim_control():
    """`anchor_optim_only` must differ from the anchored arm in exactly one thing: L_anc.

    The anchored arm changes three things together -- the loss term, a bank initialised at
    the real embedding norm, and an lr scaled to match. This control exists to separate
    them, so it is only a valid control if it reproduces the anchored arm's
    *parameterisation* (raw-scale bank, never renormalised in place) while contributing no
    anchoring gradient. Both halves are asserted, along with the unanchored default.
    """
    import torch
    from cm2.config import load_config, to_args
    from cm2.modes import MINERS
    from cm2.utils import set_seed

    rng = np.random.default_rng(11)
    D, M = 64, 12
    mu = rng.normal(size=D); mu /= np.linalg.norm(mu)
    img, txt, ids = [], [], []
    for k in range(M):
        r = rng.normal(size=D); r -= (r @ mu) * mu; r /= np.linalg.norm(r)
        c = (0.73 * mu + np.sqrt(1 - 0.73 ** 2) * r) * 18.5
        img.append(c + rng.normal(scale=1.5, size=(60, D)))
        txt.append(c * 0.7 + rng.normal(scale=1.2, size=(60, D)))
        ids.append(np.repeat(np.arange(20), 3) + k * 1000)
    img = np.concatenate(img).astype(np.float32)
    txt = np.concatenate(txt).astype(np.float32)
    ids = np.concatenate(ids)
    real_norm = float(np.linalg.norm(img, axis=1).mean())

    def run(overrides):
        set_seed(42)
        cfg = load_config('configs/ablation/no_anchor_flickr_500.yaml',
                          ['data.num_pairs=12', 'modes.iters=60', 'modes.log_every=1000']
                          + overrides)
        args = to_args(cfg)
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        ci, _ = MINERS['xmodal'](img, txt, ids, args)
        return ci

    pub = run([])
    ctl = run(['refine.source=learned_mode', 'loss.anchor_optim_only=true'])
    anc = run(['refine.source=learned_mode', 'loss.anchor_lambda=1.0'])
    n_pub = float(np.linalg.norm(pub, axis=1).mean())
    n_ctl = float(np.linalg.norm(ctl, axis=1).mean())
    n_anc = float(np.linalg.norm(anc, axis=1).mean())

    # default source is cell_mean, which is shorter than its own members (see check_sources)
    assert n_pub < real_norm, f'default cell means should be shorter than real, got {n_pub:.2f}'
    assert n_ctl > 0.2 * real_norm, f'control must carry a raw scale, got {n_ctl:.2f}'
    assert n_anc > 0.2 * real_norm, f'anchored arm must carry a raw scale, got {n_anc:.2f}'
    assert not np.allclose(ctl, anc), 'control and anchored arm produced an identical bank'
    return (f'optim-only control raw-scale ({n_ctl:.1f}) and distinct from anchored '
            f'({n_anc:.1f}); real {real_norm:.1f}')


def check_validation_selection():
    """Validation selection must train, select on val, and test successfully."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from types import SimpleNamespace
    from cm2.engine.epoch import (epoch_test, epoch_test_metrics, itm_eval,
                                  evaluate_val_best,
                                  extract_image_embeddings,
                                  extract_tensor_image_embeddings)

    dim, n_eval, n_train = 16, 128, 16

    class RetrievalDataset(Dataset):
        def __init__(self):
            self.x = F.normalize(torch.randn(n_eval, dim), dim=1)
            self.txt2img = list(range(n_eval))
            self.img2txt = [[i] for i in range(n_eval)]

        def __len__(self):
            return n_eval

        def __getitem__(self, i):
            return self.x[i], i

    class TinyTwoTower(nn.Module):
        def __init__(self):
            super().__init__()
            self.image_encoder = nn.Identity()
            self.text_projection = nn.Linear(dim, dim, bias=False)
            nn.init.eye_(self.text_projection.weight)
            self.logit_scale = nn.Parameter(torch.tensor(0.0), requires_grad=False)

        def forward(self, image, caption, _epoch, image_is_embedding=False):
            if not image_is_embedding:
                image = self.image_encoder(image)
            pred = self.text_projection(caption.float())
            loss = F.mse_loss(pred, image.float())
            return loss, float((pred.argmax(1) == image.argmax(1)).float().mean())

    torch.manual_seed(0)
    val_ds, test_ds = RetrievalDataset(), RetrievalDataset()
    def retrieval_collate(batch):
        return [x for x, _ in batch], torch.tensor([i for _, i in batch])
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False,
                            collate_fn=retrieval_collate)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                             collate_fn=retrieval_collate)
    train_img = F.normalize(torch.randn(n_train, dim), dim=1)
    train_txt = train_img.clone()
    args = SimpleNamespace(device='cpu', epoch_eval_train=2, batch_train=8)
    cache_probe = TinyTwoTower()
    val_image_embed = extract_image_embeddings(val_loader, cache_probe, 'cpu')
    test_image_embed = extract_image_embeddings(test_loader, cache_probe, 'cpu')
    syn_image_embed = extract_tensor_image_embeddings(
        train_img, cache_probe, 'cpu', batch_size=8)
    assert torch.equal(syn_image_embed, train_img), \
        'cached synthetic image features differ from frozen encoder output'
    uncached_scores = epoch_test(
        test_loader, cache_probe, 'cpu', test_ds.x, args)
    cached_scores = epoch_test(
        test_loader, cache_probe, 'cpu', test_ds.x, args,
        image_embeds=test_image_embed)
    assert all(np.array_equal(a, b) for a, b in zip(uncached_scores, cached_scores)), \
        'cached frozen image features changed retrieval scores'
    dense_metrics = itm_eval(
        *cached_scores, test_ds.txt2img, test_ds.img2txt)
    direct_metrics = epoch_test_metrics(
        test_loader, cache_probe, 'cpu', test_ds.x, args,
        image_embeds=test_image_embed)
    assert all(abs(dense_metrics[k] - direct_metrics[k]) < 1e-12
               for k in dense_metrics), \
        f'direct top-10 metrics differ from the dense scorer: {dense_metrics} vs {direct_metrics}'
    model, history, result = evaluate_val_best(
        0, TinyTwoTower(), train_img, train_txt, 0.05,
        val_loader, test_loader, args, val_ds.x, test_ds.x,
        val_image_embed=val_image_embed, test_image_embed=test_image_embed,
        syn_image_embed=syn_image_embed)
    assert len(history) == 3, f'expected 3 training epochs, got {len(history)}'
    assert set(result) >= {'img_r1', 'txt_r1', 'r_mean'}
    assert np.isfinite(list(result.values())).all(), 'validation-selected result is non-finite'
    assert model.eval_selection_record['selected_epoch'] in (0, 1, 2)
    assert 'r_mean' in model.eval_selection_record['validation_metrics']
    return ('validation selection, one-shot test, exact feature cache, and top-10 metric '
            'equivalence execute on CPU')


CHECKS = [('configs', check_configs), ('miners', check_miners),
          ('sources', check_sources), ('captions', check_captions),
          ('anchoring', check_anchoring),
          ('anchor-control', check_anchor_optim_control),
          ('validation', check_validation_selection)]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--only', nargs='*', default=None, choices=[c[0] for c in CHECKS])
    a = p.parse_args()
    failed = 0
    for name, fn in CHECKS:
        if a.only and name not in a.only:
            continue
        try:
            print(f'  PASS  {name:10s} {fn()}')
        except Exception as e:
            failed += 1
            print(f'  FAIL  {name:10s} {type(e).__name__}: {e}')
    print('failed:', failed)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
