"""YAML configuration: loading, inheritance, command-line overrides, validation.

Every entry point takes exactly one config file, so a run is reproducible from that
file alone.  Configs compose through a single ``inherit:`` key, resolved relative to
the inheriting file, and the child's keys are merged over the parent's one nested
level at a time.  ``configs/base.yaml`` holds what every method shares, so a method
config only states what it changes -- which makes each ablation a readable diff
rather than a wall of duplicated keys.

``to_args`` bridges to the flat ``argparse.Namespace`` that the mining, decoding and
evaluation code reads.
"""
import argparse
import copy
import os

import yaml


class Config(dict):
    """A dict whose keys are also attributes, recursively."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in list(self.items()):
            if isinstance(v, dict) and not isinstance(v, Config):
                self[k] = Config(v)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"config has no key '{name}'; available here: {sorted(self.keys())}") from None

    def __setattr__(self, name, value):
        self[name] = Config(value) if isinstance(value, dict) else value

    def to_dict(self):
        return {k: (v.to_dict() if isinstance(v, Config) else v) for k, v in self.items()}

    def dump(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, default_flow_style=False)


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path, _seen=None):
    path = os.path.abspath(path)
    _seen = _seen or []
    if path in _seen:
        raise ValueError('circular inherit: ' + ' -> '.join(_seen + [path]))
    if not os.path.exists(path):
        raise FileNotFoundError(f'config not found: {path}')
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    parent = raw.pop('inherit', None)
    if parent is None:
        return raw
    parent_path = parent if os.path.isabs(parent) else os.path.join(os.path.dirname(path), parent)
    return _merge(_load_raw(parent_path, _seen + [path]), raw)


def _apply_override(cfg, item):
    if '=' not in item:
        raise ValueError(f"--set expects key=value, got '{item}'")
    key, _, value = item.partition('=')
    node, parts = cfg, key.strip().split('.')
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = yaml.safe_load(value)


def load_config(path, overrides=None):
    """Load ``path``, resolve ``inherit``, apply ``--set`` overrides, validate."""
    raw = _load_raw(path)
    for item in overrides or []:
        _apply_override(raw, item)
    cfg = Config(raw)
    cfg.config_path = os.path.abspath(path)
    validate(cfg)
    return cfg


MINER_NAMES = ('kmeans', 'dual', 'xmodal')


def validate(cfg):
    """Fail on a malformed config before a run spends an hour discovering it."""
    for section in ('data', 'modes', 'loss', 'refine', 'synth', 'model', 'eval', 'output'):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"config is missing the '{section}' section")
    if cfg.data.get('dataset') not in ('flickr', 'coco'):
        raise ValueError(f"data.dataset must be flickr or coco, got {cfg.data.get('dataset')!r}")
    if int(cfg.data.get('num_pairs', 0)) < 1:
        raise ValueError('data.num_pairs (the distillation budget B) must be >= 1')
    if not 0.0 <= float(cfg.data.get('rm_ratio', 0)) < 1.0:
        raise ValueError('data.rm_ratio (rho) must be in [0, 1)')
    if cfg.modes.get('method') not in MINER_NAMES:
        raise ValueError(f"modes.method must be one of {MINER_NAMES}, got {cfg.modes.get('method')!r}")
    if cfg.modes.get('method') == 'kmeans' and cfg.modes.get('cluster_method') not in ('kmeans', 'gmm'):
        raise ValueError("modes.cluster_method must be kmeans or gmm")
    if cfg.refine.get('readout') not in ('argmax', 'sinkhorn'):
        raise ValueError("refine.readout must be argmax or sinkhorn")
    if cfg.refine.get('fallback') not in ('prototype', 'cascade', 'paired'):
        raise ValueError("refine.fallback must be prototype, cascade or paired")
    if cfg.refine.get('source', 'cell_mean') not in (
            'cell_mean', 'learned_mode'):
        raise ValueError("refine.source must be cell_mean or learned_mode")
    if float(cfg.loss.get('anchor_lambda', 0.0)) < 0:
        raise ValueError('loss.anchor_lambda must be >= 0')
    if float(cfg.loss.get('anchor_lambda', 0.0)) > 0 and cfg.modes.get('method') != 'xmodal':
        raise ValueError('loss.anchor_lambda is only implemented for modes.method: xmodal')
    if cfg.loss.get('anchor_optim_only', False):
        if cfg.modes.get('method') != 'xmodal':
            raise ValueError('loss.anchor_optim_only is only implemented for modes.method: xmodal')
        if float(cfg.loss.get('anchor_lambda', 0.0)) > 0:
            raise ValueError('loss.anchor_optim_only is the ablation without L_anc; set anchor_lambda: 0')
    if cfg.synth.get('seed_mode', 'per_index') not in ('global_stream', 'per_index'):
        raise ValueError("synth.seed_mode must be global_stream or per_index")

    if not cfg.eval.get('image_encoders'):
        raise ValueError('eval.image_encoders must be a non-empty list')
    if cfg.eval.get('selection', 'test_best') not in ('test_best', 'val_best'):
        raise ValueError("eval.selection must be test_best or val_best")
    if cfg.eval.get('seed_mode', 'global_stream') not in ('global_stream', 'explicit'):
        raise ValueError("eval.seed_mode must be global_stream or explicit")
    if 'save_path' not in cfg.output:
        raise ValueError('output.save_path is required')
    return cfg


def to_args(cfg, **extra):
    """Flatten a config into the ``args`` namespace the mining/eval code expects.

    Deliberately explicit rather than a generic walk: the flat names are an API that
    ``cm2.modes``, ``cm2.models.networks`` and ``cm2.engine.epoch`` read with
    ``getattr``, so a typo here fails silently into a default.  Listing them makes the
    surface visible and greppable.
    """
    a = argparse.Namespace()
    # data / run
    a.dataset = cfg.data.dataset
    a.data_root = cfg.data.data_root
    a.embed_path = cfg.data.embed_path
    a.num_pairs = int(cfg.data.num_pairs)   # K: number of modes = distilled-set size
    a.rm_ratio = cfg.data.rm_ratio
    a.distill_seed = cfg.get('distill_seed', 42)
    a.gpu_id = cfg.get('gpu_id', 0)
    a.clip_model_id = cfg.model.get('clip_model_id', 'openai/clip-vit-large-patch14')
    # modes
    m = cfg.modes
    a.cluster_method = m.get('cluster_method', 'kmeans')
    a.image_cluster_method = m.get('image_cluster_method')
    a.text_cluster_method = m.get('text_cluster_method')
    a.cluster_seed = m.get('cluster_seed', 42)
    a.normalize_embedding = cfg.model.get('normalize_embedding', False)
    # Width of the distilled text half. It is an embedding in the frozen encoder's
    # space, so it is that encoder's projection dim: 768 for CLIP ViT-L/14, 1024 for
    # OpenCLIP ViT-H/14, 1280 for ViT-bigG/14. 0 keeps the default of 768.
    a.text_embed_dim = int(cfg.model.get('text_embed_dim', 0))
    a.mode_iters = m.get('iters', 1000)
    a.mode_lr = m.get('lr', 1e-2)
    a.mode_temperature = m.get('temperature', 0.1)
    a.sinkhorn_eps = m.get('sinkhorn_eps', 0.05)
    a.sinkhorn_iters = m.get('sinkhorn_iters', 3)
    a.mode_log_every = m.get('log_every', 50)
    a.mixup_alpha = m.get('mixup_alpha', 1.0)
    a.xmodal_shared_init = m.get('shared_init', True)
    # loss
    a.cm_lambda = cfg.loss.get('cm_lambda', 1.0)
    a.cm_temperature = cfg.loss.get('cm_temperature', 0.1)
    a.cm_warmup = cfg.loss.get('cm_warmup', 10)
    a.cm_negatives = cfg.loss.get('cm_negatives', True)
    a.anchor_lambda = cfg.loss.get('anchor_lambda', 0.0)
    a.anchor_optim_only = cfg.loss.get('anchor_optim_only', False)
    # refinement
    a.refine_readout = cfg.refine.get('readout', 'argmax')
    a.refine_fallback = cfg.refine.get('fallback', 'prototype')
    a.refine_sinkhorn_iters = cfg.refine.get('sinkhorn_iters', 30)
    a.refine_source = cfg.refine.get('source', 'cell_mean')
    # synthesis
    a.infer_num_steps = cfg.synth.get('infer_num_steps', 100)
    a.guidance_scale = cfg.synth.get('guidance_scale', 5)
    a.noise_level = cfg.synth.get('noise_level', 10)
    a.image_size = cfg.synth.get('image_size', 224)
    a.decode_seed = cfg.synth.get('decode_seed', 7)
    a.decode_seed_mode = cfg.synth.get('seed_mode', 'per_index')
    # model / evaluation
    a.image_encoder = cfg.model.get('image_encoder', 'clip')
    a.text_encoder = cfg.model.get('text_encoder', 'clip')
    a.image_pretrained = cfg.model.get('image_pretrained', True)
    a.text_pretrained = cfg.model.get('text_pretrained', True)
    a.image_trainable = cfg.model.get('image_trainable', False)
    a.text_trainable = cfg.model.get('text_trainable', False)
    a.batch_train = cfg.eval.get('batch_train', 128)
    a.epoch_eval_train = cfg.eval.get('epochs', 100)
    a.lr_txt = cfg.eval.get('lr_txt', 0.2)
    a.num_eval = cfg.eval.get('num_eval', 5)
    a.eval_selection = cfg.eval.get('selection', 'test_best')
    a.eval_seed_mode = cfg.eval.get('seed_mode', 'global_stream')
    a.eval_seed_base = int(cfg.eval.get('seed_base', 0))
    a.eval_cache_image_features = bool(cfg.eval.get('cache_image_features', False))
    for k, v in extra.items():
        setattr(a, k, v)
    return a
