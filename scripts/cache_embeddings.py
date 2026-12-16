#!/usr/bin/env python
"""Materialize the frozen CLIP caches needed by a distillation/evaluation config.

This is useful for an isolated reproduction: populate one dataset's cache once before
launching several budget/method jobs, so concurrent workers never race while writing the
same ``.npz`` file.
"""
import argparse
import os
import sys
from functools import partial

import torch

# Allow ``python scripts/cache_embeddings.py`` from a source checkout.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from cm2.config import load_config, to_args
from cm2.data import (collate_fn_test, collate_fn_train, get_dataset, imgprocess_train,
                      textprocess, textprocess_train)
from cm2.data.embeddings import load_or_process_file
from cm2.utils import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', '-c', required=True)
    parser.add_argument('--set', dest='overrides', nargs='*', default=[], metavar='KEY=VALUE')
    cli = parser.parse_args()

    cfg = load_config(cli.config, cli.overrides)
    args = to_args(cfg)
    set_seed(args.distill_seed)
    args.device = f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.embed_path, exist_ok=True)

    train_loader, val_loader, test_loader, train_dataset, _, _, _ = get_dataset(
        args, [collate_fn_train, collate_fn_test, collate_fn_test], include_val=True)
    train_sentences = train_dataset.get_all_captions()
    load_or_process_file('train_text', textprocess_train, args, train_sentences)
    load_or_process_file('train_img', imgprocess_train, args, train_loader)
    load_or_process_file('val_text', partial(textprocess, split='val'), args, val_loader)
    load_or_process_file('test_text', textprocess, args, test_loader)
    print(f'cache ready: {args.embed_path} ({args.dataset})')


if __name__ == '__main__':
    main()
