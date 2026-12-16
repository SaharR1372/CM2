"""The evaluation protocol: train a two-tower model on a distilled set, retrieve, report.

Every method in this repo is scored the same way, so their result rows are directly
comparable to each other.  Protocols that fine-tune the image backbone or take
sentence features from BERT are different protocols, and their numbers are not
directly comparable with these.

Protocol (inherited from PDS, Choi et al., ICLR 2026):
  - image tower: a pretrained ``timm`` backbone, **frozen**
  - text tower : frozen CLIP sentence embeddings through a trainable projection
  - loss       : symmetric InfoNCE over the K x K logits
  - metric     : bidirectional R@{1,5,10} on the real test split, and their mean
  - selection  : ``eval.selection`` -- ``test_best`` (best of 11 checkpoints on the
                 test split, as in the PDS code) or ``val_best`` (best on the validation
                 split, test evaluated once); see ``configs/base.yaml``
"""
import logging
import os
from collections import defaultdict
from functools import partial

import numpy as np
import torch
from PIL import Image

from cm2.config import to_args
from cm2.data import collate_fn_test, collate_fn_train, get_dataset, textprocess
from cm2.data.embeddings import load_or_process_file
from cm2.engine.epoch import (evaluate_test_best, evaluate_val_best,
                              extract_image_embeddings,
                              extract_tensor_image_embeddings)
from cm2.models.networks import TwoTowerModel
from cm2.utils import format_result, save_eval_results, set_seed


def load_distilled_set(syn_dir, txt_center_path, transform_test):
    """Read a distilled set off disk: the PNGs and the text-side embeddings."""
    import joblib
    if not os.path.exists(txt_center_path):
        raise FileNotFoundError(
            f'text modes not found: {txt_center_path}. Run train.py on this config first.')
    txt_modes = joblib.load(txt_center_path)
    pngs = sorted((f for f in os.listdir(syn_dir) if f.endswith('.png')),
                  key=lambda x: int(x.split('.')[0]))
    if len(pngs) != len(txt_modes):
        raise RuntimeError(f'{len(pngs)} images but {len(txt_modes)} text modes in {syn_dir}; '
                           'the distillation run did not finish')
    img_syn = torch.stack([transform_test(Image.open(os.path.join(syn_dir, f)).convert('RGB'))
                           for f in pngs])
    return img_syn, txt_modes


def evaluate(cfg, paths):
    """Score one distilled set across every backbone in ``eval.image_encoders``."""
    args = to_args(cfg)
    set_seed(args.distill_seed)
    args.device = f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu'

    use_validation = args.eval_selection == 'val_best'
    if use_validation:
        (_, valloader, testloader, _, _, _, transform_test) = get_dataset(
            args, [collate_fn_train, collate_fn_test, collate_fn_test], include_val=True)
        val_txt = load_or_process_file(
            'val_text', partial(textprocess, split='val'), args, valloader)
        val_txt_embed = torch.from_numpy(val_txt['val_embed']).cpu()
    else:
        _, testloader, _, _, transform_test = get_dataset(
            args, [collate_fn_train, collate_fn_test, collate_fn_test])
        valloader = val_txt_embed = None
    test_txt = load_or_process_file('test_text', textprocess, args, testloader)
    test_txt_embed = torch.from_numpy(test_txt['test_embed']).cpu()

    img_syn, txt_modes = load_distilled_set(paths['syn_dir'], paths['txt_center'], transform_test)
    logging.info('evaluating %d distilled pairs from %s', len(img_syn), paths['syn_dir'])

    all_results = {}
    for encoder in cfg.eval.image_encoders:
        args.image_encoder = encoder
        logging.info('image_encoder=%s  text_encoder=%s', encoder, args.text_encoder)
        aggr = defaultdict(list)
        run_records = []
        val_image_embed = test_image_embed = syn_image_embed = None
        for it in range(args.num_eval):
            if args.eval_seed_mode == 'explicit':
                eval_seed = args.eval_seed_base + it
                set_seed(eval_seed)
            else:
                eval_seed = None
            net = TwoTowerModel(args).to(args.device)
            if args.eval_cache_image_features and test_image_embed is None:
                logging.info('caching frozen %s image features for synthetic and real '
                             'evaluation splits', encoder)
                # DataLoader iterator creation consumes the global torch RNG. Caching is
                # performed only on the first run, so restore the state and keep all
                # explicit downstream seeds comparable.
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                syn_image_embed = extract_tensor_image_embeddings(
                    img_syn, net, args.device, args.batch_train)
                test_image_embed = extract_image_embeddings(
                    testloader, net, args.device)
                if use_validation:
                    val_image_embed = extract_image_embeddings(
                        valloader, net, args.device)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)
            if use_validation:
                _, _, best = evaluate_val_best(
                    it, net, img_syn, txt_modes, args.lr_txt,
                    valloader, testloader, args, val_txt_embed, test_txt_embed,
                    val_image_embed=val_image_embed,
                    test_image_embed=test_image_embed,
                    syn_image_embed=syn_image_embed)
            else:
                _, _, best = evaluate_test_best(
                    it, net, img_syn, txt_modes, args.lr_txt,
                    testloader, args, test_txt_embed,
                    test_image_embed=test_image_embed,
                    syn_image_embed=syn_image_embed)
            for k, v in best.items():
                aggr[k].append(v)
            record = {'seed': eval_seed, 'metrics': best}
            selection_record = getattr(net, 'eval_selection_record', None)
            if selection_record is not None:
                record.update(selection_record)
            run_records.append(record)
        mean = {k: float(np.mean(v)) for k, v in aggr.items()}
        std = {k: float(np.std(v)) for k, v in aggr.items()}
        all_results[encoder] = {
            'mean': mean,
            'std': std,
            'runs': run_records,
            'selection': args.eval_selection,
            'seed_mode': args.eval_seed_mode,
            'cache_image_features': args.eval_cache_image_features,
        }
        logging.info('%s  (mean over %d runs)', format_result(mean), args.num_eval)
        logging.info('%s  (std)', format_result(std))

    save_eval_results(all_results, cfg, paths['tag'], cfg.output.save_path)
    torch.cuda.empty_cache()
    return all_results
