"""CLIP embedding cache, similarity scoring and the weak-pair filter.

The distillation pipeline never touches pixels until the very last step: every
mode is found in the frozen CLIP embedding space.  This module is what puts the
embeddings there and keeps them on disk, and it holds the filtering step that
produces D_rho -- the subset the mode mining operates on.
"""
import os

import numpy as np


def load_or_process_file(file_type, process_func, args, data_source):
    """Load a cached embedding file, creating it with ``process_func`` if it is missing.

    ``file_type`` is e.g. ``train_img`` or ``test_text``; it selects the encoder name
    used in the cache filename.
    """
    encoder = args.image_encoder if 'img' in file_type else args.text_encoder
    filename = f'{args.embed_path}/{args.dataset}_{encoder}_{file_type}_embed.npz'
    if not os.path.exists(filename):
        print(f'Creating {filename}')
        process_func(args, data_source)
    else:
        print(f'Loading {filename}')
    return np.load(filename)


def compute_self_sim(img_embeds, txt_embeds, args):
    """Cosine similarity of each image embedding with its own caption embedding."""
    assert len(img_embeds) == len(txt_embeds), "List lengths must match"
    norm_img = img_embeds / np.linalg.norm(img_embeds, axis=1, keepdims=True)
    norm_txt = txt_embeds / np.linalg.norm(txt_embeds, axis=1, keepdims=True)
    return np.sum(norm_img * norm_txt, axis=1)


def prune_with_mask(img_embeds, txt_embeds, img_ids, sim, remove_ratio):
    """The filter that produces D_rho: rank pairs by the cosine similarity of
    their frozen CLIP embeddings and drop the lowest ``remove_ratio`` fraction.
    Every mode-mining method in ``cm2.modes`` runs on the survivors, and so do the
    baselines, so the comparison is on one filtered set.

    ``img_ids`` has to travel with the embeddings because the text-view sampler
    groups captions by image, and a stale id array silently pairs a caption with
    the wrong image.
    """
    num_to_remove = int(len(sim) * remove_ratio)
    if num_to_remove == 0:
        return img_embeds, txt_embeds, img_ids
    keep = np.ones(len(sim), dtype=bool)
    keep[np.argsort(sim)[:num_to_remove]] = False
    return img_embeds[keep], txt_embeds[keep], img_ids[keep]
