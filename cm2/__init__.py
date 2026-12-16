"""CM-squared: multimodal dataset distillation by learning paired modes of a frozen
vision-language embedding space.

Layout, and where to start reading:

    config.py       one YAML file per run; ``inherit:`` composes them
    data/           datasets, the CLIP embedding cache, the weak-pair filter
    modes/          mining K paired modes -- kmeans (the PDS baseline), mode_learning
                    (ours), sinkhorn (the balanced transport plan), refine (mode ->
                    decoder input)
    losses/         the swapped-prediction, mode-contrastive and anchoring objectives
    synth/          decoding a mode into an image, and reading out its caption
    models/         the two-tower evaluation model
    engine/         the distillation and evaluation loops

The method is ``modes.method: xmodal`` with ``loss.anchor_lambda: 1.0``; everything else
in ``modes/`` is either the baseline or an ablation.
"""
__version__ = '1.0.0'
