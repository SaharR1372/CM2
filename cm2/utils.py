"""Run-level plumbing: seeding, logging, and the result files.

Nothing here is method-specific.  It is the machinery that makes a run
reproducible from its config alone and leaves a record another script can read.
"""
import datetime
import json
import logging
import os
import random
import sys

import numpy as np
import torch

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




def setup_logging(save_path, filename='run.log'):
    """Log to stdout and to a file inside the run directory.

    The file matters more than it looks: a distillation run prints its occupancy
    and loss trace once and is then never re-run, so if the trace is only in a
    terminal scrollback it is gone.
    """
    os.makedirs(save_path, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter('%(asctime)s %(message)s', datefmt='%H:%M:%S')
    fh = logging.FileHandler(os.path.join(save_path, filename))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


_RESULT_HEADER = (f"{'img_r1':>9} | {'img_r5':>9} | {'img_r10':>9} | "
                  f"{'txt_r1':>9} | {'txt_r5':>9} | {'txt_r10':>9} | {'r_mean':>9}")


def format_result(val_result):
    return ("{img_r1:9.2f} | {img_r5:9.2f} | {img_r10:9.2f} | "
            "{txt_r1:9.2f} | {txt_r5:9.2f} | {txt_r10:9.2f} | {r_mean:9.2f}").format(**val_result)


def save_eval_results(all_results, cfg, tag, save_path):
    """Write ``<save_path>/results.json`` and ``results.txt`` for one distilled set.

    ``all_results`` is ``{encoder: {'mean': {...}, 'std': {...}}}``.  The std is
    over ``eval.num_eval`` downstream initialisations.
    """
    os.makedirs(save_path, exist_ok=True)
    payload = {
        'dataset': cfg.data.dataset,
        'num_pairs': cfg.data.num_pairs,
        'tag': tag,
        'text_encoder': cfg.model.text_encoder,
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'config_path': cfg.get('config_path'),
        'results': all_results,
    }
    with open(os.path.join(save_path, 'results.json'), 'w') as f:
        json.dump(payload, f, indent=2)

    with open(os.path.join(save_path, 'results.txt'), 'w') as f:
        f.write(f"dataset={cfg.data.dataset}  num_pairs={cfg.data.num_pairs}  tag={tag}\n")
        f.write(f"timestamp={payload['timestamp']}\n")
        f.write('-' * 89 + '\n')
        for encoder, res in all_results.items():
            mean, std = res['mean'], res['std']
            f.write(f'\nimage_encoder={encoder}\n{_RESULT_HEADER}\n')
            f.write(format_result(mean) + '   (mean)\n')
            f.write(format_result(std) + '   (std)\n')
            f.write(' '.join('%.2f$\\pm$%.2f' % (mean[k], std[k]) for k in
                             ['img_r1', 'img_r5', 'img_r10', 'txt_r1', 'txt_r5', 'txt_r10', 'r_mean']) + '\n')
        f.write('-' * 89 + '\n')
    logging.info('results written to %s', save_path)
