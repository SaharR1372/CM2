"""Mode mining: every way this repo turns a filtered dataset into K paired modes.

One registry, one signature.  A miner takes the filtered image and text embeddings
(plus the image id of each row, for the caption-grouping views) and returns the K
image modes and K text modes that will be decoded, aligned by index.

    img_modes, txt_modes = MINERS[name](img_embeds, txt_embeds, img_ids, cfg)

Adding a miner means adding one function and one line here; nothing else in the
pipeline needs to know it exists.
"""
from cm2.modes.kmeans import cluster_embeddings
from cm2.modes.mode_learning import learn_modes_dual, learn_modes_xmodal


def _kmeans(img_embeds, txt_embeds, img_ids, args):
    """PDS baseline: per-modality k-means or GMM, paired by Hungarian."""
    return cluster_embeddings(img_embeds, txt_embeds, args)


def _dual(img_embeds, txt_embeds, img_ids, args):
    return learn_modes_dual(img_embeds, txt_embeds, img_ids, args)


def _xmodal(img_embeds, txt_embeds, img_ids, args):
    """CM-squared: cross-modal swapped prediction + the mode-level contrastive term."""
    return learn_modes_xmodal(img_embeds, txt_embeds, args)


MINERS = {
    'kmeans': _kmeans,          # also serves 'gmm' -- picked by modes.cluster_method
    'dual': _dual,              # ablation: learned modes, post-hoc Hungarian
    'xmodal': _xmodal,          # CM-squared
}

__all__ = ['MINERS']
