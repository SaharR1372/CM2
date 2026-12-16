#!/usr/bin/env python
"""Score a distilled set that already exists.

    python evaluate.py --config configs/cm2/flickr_500.yaml

Reads the images and text modes the same config's ``train.py`` run wrote, so the two
entry points cannot disagree about which artifact is being scored.  Use this to
re-evaluate under a different protocol without paying for the decoder again:

    python evaluate.py --config configs/cm2/flickr_500.yaml \
        --set eval.image_encoders=[nfnet] eval.num_eval=10
"""
import argparse
import logging
import os

from cm2.config import load_config
from cm2.utils import setup_logging


def build_parser():
    p = argparse.ArgumentParser(
        description='Evaluate an existing distilled set from its config.',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('--config', '-c', required=True)
    p.add_argument('--set', dest='overrides', nargs='*', default=[], metavar='KEY=VALUE')
    return p


def main():
    a = build_parser().parse_args()
    cfg = load_config(a.config, a.overrides)
    setup_logging(cfg.output.save_path, 'eval.log')
    logging.info('config: %s', cfg.config_path)
    # Dump the resolved config next to the results, exactly as train.py does, so a
    # results directory always says what produced it.
    cfg.dump(os.path.join(cfg.output.save_path, 'config.resolved.yaml'))

    from cm2.engine.distill import artifact_paths
    from cm2.engine.evaluator import evaluate
    paths = artifact_paths(cfg)
    if not os.path.isdir(paths['syn_dir']):
        raise SystemExit(f"no distilled set at {paths['syn_dir']} -- run train.py first")
    evaluate(cfg, paths)


if __name__ == '__main__':
    main()
