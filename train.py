#!/usr/bin/env python
"""Build a distilled set from a config, and score it.

    python train.py --config configs/cm2/flickr_500.yaml
    python train.py --config configs/pds/flickr_500.yaml
    python train.py --config configs/cm2/flickr_500.yaml --set data.num_pairs=100

The config decides everything: which mode miner runs, how many modes it learns, and
how the result is evaluated.  Anything can be overridden with
``--set section.key=value`` for a sweep; a run you intend to report should get its
own config file instead.

``--distill-only`` stops after writing the synthetic images, which is the half that
needs the diffusion decoder; ``evaluate.py`` scores an existing set without it.
"""
import argparse
import logging
import os

from cm2.config import load_config
from cm2.utils import setup_logging


def build_parser():
    p = argparse.ArgumentParser(
        description='Distil a multimodal dataset from a YAML config.',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('--config', '-c', required=True, help='path to the YAML config')
    p.add_argument('--set', dest='overrides', nargs='*', default=[], metavar='KEY=VALUE',
                   help='override config entries, e.g. --set data.num_pairs=100')
    p.add_argument('--distill-only', action='store_true',
                   help='write the distilled set and stop, without evaluating it')
    return p


def main():
    a = build_parser().parse_args()
    cfg = load_config(a.config, a.overrides)

    setup_logging(cfg.output.save_path, 'train.log')
    logging.info('config: %s', cfg.config_path)
    if a.overrides:
        logging.info('overrides: %s', ' '.join(a.overrides))
    cfg.dump(os.path.join(cfg.output.save_path, 'config.resolved.yaml'))

    from cm2.engine.distill import distill
    paths = distill(cfg)

    if not a.distill_only:
        from cm2.engine.evaluator import evaluate
        evaluate(cfg, paths)


if __name__ == '__main__':
    main()
