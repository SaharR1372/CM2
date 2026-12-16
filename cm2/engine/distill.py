"""The distillation loop: filtered dataset in, K decoded image/caption pairs out.

    embeddings  ->  filter (D_rho)  ->  mine modes  ->  refine  ->  decode

Nothing is optimised in pixel space and the generator is never fine-tuned, so this
is a single forward pass over the data followed by one diffusion pass per distilled
pair.  The expensive step is the last one.
"""
import logging
import os

import joblib
import numpy as np
import torch

from cm2.config import to_args
from cm2.data import (collate_fn_test, collate_fn_train, get_dataset, imgprocess_train,
                      textprocess_train)
from cm2.data.embeddings import compute_self_sim, load_or_process_file, prune_with_mask
from cm2.modes import MINERS
from cm2.modes.kmeans import kmeans_tag
from cm2.synth.captions import nearest_neighbor
from cm2.synth.unclip import generate_syn_img
from cm2.utils import set_seed


def run_tag(cfg):
    """The string that keeps one configuration's artifacts from colliding with another's.

    It names every knob that changes the distilled set, so cached modes and decoded
    images from a different setting are never silently reused.
    """
    m = cfg.modes.method
    if m == 'kmeans':
        tag = kmeans_tag(to_args(cfg))
    else:
        tag = f'cm2_{m}_iters{cfg.modes.iters}_lr{cfg.modes.lr}'
        if m == 'xmodal':
            tag += (f'_lam{cfg.loss.cm_lambda}_T{cfg.loss.cm_temperature}'
                    f'_wu{cfg.loss.cm_warmup}')
            if not cfg.loss.cm_negatives:
                tag += '_noneg'
            if not cfg.modes.shared_init:
                tag += '_nosharedinit'
            if float(cfg.loss.get('anchor_lambda', 0.0)) > 0:
                tag += f'_anc{cfg.loss.anchor_lambda}'
            if cfg.loss.get('anchor_optim_only', False):
                tag += '_anchoroptim'
        if (cfg.refine.readout, cfg.refine.fallback) != ('argmax', 'prototype'):
            tag += f'_ro{cfg.refine.readout}_fb{cfg.refine.fallback}'
        if cfg.refine.get('source', 'cell_mean') != 'cell_mean':
            tag += f'_src{cfg.refine.source}'
    # The decoder seed changes the images, so it is part of the tag for every method.
    tag += f"_dec{cfg.synth.get('decode_seed', 7)}"
    if cfg.synth.get('seed_mode', 'per_index') == 'global_stream':
        tag += '_globalstream'
    if cfg.get('distill_seed', 42) != 42:
        tag += f'_ds{cfg.distill_seed}'
    return tag


def artifact_paths(cfg):
    """Where this run's centroids and synthetic images live."""
    tag = run_tag(cfg)
    enc = f'{cfg.model.image_encoder}-{cfg.model.text_encoder}'
    artifact_root = cfg.output.get('artifact_root', 'data')
    center_dir = os.path.join(artifact_root, 'center', enc)
    os.makedirs(center_dir, exist_ok=True)
    B = cfg.data.num_pairs
    return {
        'tag': tag,
        'img_center': f'{center_dir}/{cfg.data.dataset}_img_{tag}_centers_{B}.pkl',
        'txt_center': f'{center_dir}/{cfg.data.dataset}_text_{tag}_centers_{B}.pkl',
        'syn_dir': os.path.join(artifact_root, 'syn_data', cfg.data.dataset, enc, tag, str(B)),
    }


def distill(cfg):
    """Build one distilled set from a config."""
    args = to_args(cfg)
    set_seed(args.distill_seed)
    args.device = f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu'

    paths = artifact_paths(cfg)
    os.makedirs(paths['syn_dir'], exist_ok=True)
    os.makedirs(args.embed_path, exist_ok=True)
    B = int(cfg.data.num_pairs)
    logging.info('distill: %s  K=%d  tag=%s', cfg.modes.method, B, paths['tag'])

    trainloader, _, train_dataset, _, _ = get_dataset(
        args, [collate_fn_train, collate_fn_test, collate_fn_test])

    train_sentences = train_dataset.get_all_captions()
    train_txt = load_or_process_file('train_text', textprocess_train, args, train_sentences)
    train_img = load_or_process_file('train_img', imgprocess_train, args, trainloader)
    img_full, txt_full = train_img['train_embed'], train_txt['train_embed']

    img_ids = np.array([ann['image_id'] for ann in train_dataset.annotation])
    assert len(img_ids) == len(img_full), \
        f'row mismatch: {len(img_ids)} image ids vs {len(img_full)} embeddings'

    # D_rho: drop the weakest-aligned fraction rho.  Every miner and every baseline
    # runs on these survivors, so the comparison is on one filtered set.
    sim = compute_self_sim(img_full, txt_full, args)
    img_p, txt_p, ids_p = prune_with_mask(img_full, txt_full, img_ids, sim, args.rm_ratio)
    logging.info('after filtering (rho=%.2f): %d rows, %d unique images',
                 args.rm_ratio, len(img_p), len(np.unique(ids_p)))

    if os.path.exists(paths['img_center']) and os.path.exists(paths['txt_center']):
        logging.info('loading cached modes for tag %s', paths['tag'])
        img_modes = joblib.load(paths['img_center'])
        txt_modes = joblib.load(paths['txt_center'])
    else:
        img_modes, txt_modes = MINERS[cfg.modes.method](img_p, txt_p, ids_p, args)
        joblib.dump(img_modes, paths['img_center'])
        joblib.dump(txt_modes, paths['txt_center'])
        logging.info('modes saved: img=%s txt=%s', img_modes.shape, txt_modes.shape)

    assert len(img_modes) == B, \
        f'expected {B} distilled pairs, mining returned {len(img_modes)}'

    train_txt_embed = torch.from_numpy(txt_full).cpu()
    sentences = nearest_neighbor(train_sentences, txt_modes, train_txt_embed)
    generate_syn_img(img_modes, sentences, paths['syn_dir'], args)
    logging.info('wrote %d synthetic pairs to %s', B, paths['syn_dir'])
    return paths
