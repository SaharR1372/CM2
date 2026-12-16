"""Downstream training and retrieval scoring for the evaluation protocol.

``epoch_test`` and ``itm_eval`` are adapted from BLIP
(https://github.com/salesforce/BLIP, Copyright (c) 2022 salesforce.com, inc.,
BSD-3-Clause), via the LoRS and PDS evaluation code.
"""
import logging
import sys
from math import ceil

import numpy as np
import torch
from tqdm import tqdm


def epoch(e, dataloader, net, optimizer, args, images_are_embeddings=False):
    """One downstream training epoch. Returns (mean loss, mean accuracy)."""
    net = net.to(args.device)
    net.train()
    loss_avg, acc_avg, num_exp = 0, 0, 0
    for image, caption in dataloader:
        n_b = image.shape[0]
        loss, acc = net(image, caption, e, image_is_embedding=images_are_embeddings)
        loss_avg += loss.item() * n_b
        acc_avg += acc
        num_exp += n_b

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss_avg / num_exp, acc_avg / num_exp


@torch.no_grad()
def extract_image_embeddings(dataloader, model, device):
    """Encode a real split once with the frozen image tower.

    The evaluation image tower is frozen in this protocol, so the returned normalized
    tensor can be reused across checkpoints; only the text projection changes.
    """
    model.eval()
    image_embeds = []
    for image, _ in dataloader:
        image_embeds.append(model.image_encoder(torch.stack(image).to(device)))
    image_embeds = torch.cat(image_embeds, dim=0)
    return image_embeds / image_embeds.norm(dim=1, keepdim=True)


@torch.no_grad()
def extract_tensor_image_embeddings(images, model, device, batch_size=128):
    """Encode a tensor of synthetic images once with a frozen image tower."""
    model.eval()
    image_embeds = []
    for start in range(0, len(images), batch_size):
        image_embeds.append(model.image_encoder(
            images[start:start + batch_size].to(device)))
    return torch.cat(image_embeds, dim=0)


@torch.no_grad()
def epoch_test(dataloader, model, device, text_test_embed, args, image_embeds=None):
    model.eval() 
    logit_scale = model.logit_scale.detach()


    txt_embed = model.text_projection(text_test_embed.float().to(device)) 
    text_embeds = txt_embed / txt_embed.norm(dim=1, keepdim=True) 

    if image_embeds is None:
        image_embeds = extract_image_embeddings(dataloader, model, device)
    else:
        image_embeds = image_embeds.to(device)
        
    sims_matrix = logit_scale.exp() * image_embeds @ text_embeds.t()
    score_matrix_i2t = torch.full((len(image_embeds),len(text_embeds)),-100.0).to(device) #torch.Size([1000, 5000])
    for i, sims in enumerate(sims_matrix[0:sims_matrix.size(0) + 1]): 
        topk_sim, topk_idx = sims.topk(k=128, dim=0)
        score_matrix_i2t[i,topk_idx] = topk_sim #i:0-999, topk_idx:0-4999, find top k (k=128) similar text for each image
    
    sims_matrix = sims_matrix.t()
    score_matrix_t2i = torch.full((len(text_embeds),len(image_embeds)),-100.0).to(device)
    for i,sims in enumerate(sims_matrix[0:sims_matrix.size(0) + 1]): 
        topk_sim, topk_idx = sims.topk(k=128, dim=0)
        score_matrix_t2i[i,topk_idx] = topk_sim

    return score_matrix_i2t.cpu().numpy(), score_matrix_t2i.cpu().numpy()


def epoch_test_metrics(dataloader, model, device, text_test_embed, args,
                       image_embeds=None):
    """Compute R@1/5/10 directly, without dense CPU score matrices and full sorts.

    ``epoch_test`` + ``itm_eval`` keep the top 128 entries in two dense matrices and sort
    every full row. For metrics capped at R@10, membership in the exact top ten gives the
    same result without the two large matrices. Used by validation selection; the PDS
    protocol path keeps ``epoch_test`` and ``itm_eval`` unchanged.
    """
    model.eval()
    text = model.text_projection(text_test_embed.float().to(device))
    text = text / text.norm(dim=1, keepdim=True)
    if image_embeds is None:
        image = extract_image_embeddings(dataloader, model, device)
    else:
        image = image_embeds.to(device)

    sims = image @ text.t()
    limit = min(10, sims.shape[0], sims.shape[1])
    top_text = sims.topk(limit, dim=1).indices.cpu().numpy()
    top_image = sims.t().topk(limit, dim=1).indices.cpu().numpy()

    recalls_i2t = []
    recalls_t2i = []
    for k in (1, 5, 10):
        kk = min(k, limit)
        hit_i2t = sum(
            bool(set(top_text[i, :kk]).intersection(dataloader.dataset.img2txt[i]))
            for i in range(len(top_text)))
        hit_t2i = sum(
            int(dataloader.dataset.txt2img[i]) in top_image[i, :kk]
            for i in range(len(top_image)))
        recalls_i2t.append(100.0 * hit_i2t / len(top_text))
        recalls_t2i.append(100.0 * hit_t2i / len(top_image))

    tr1, tr5, tr10 = recalls_i2t
    ir1, ir5, ir10 = recalls_t2i
    tr_mean = (tr1 + tr5 + tr10) / 3
    ir_mean = (ir1 + ir5 + ir10) / 3
    return {
        'txt_r1': tr1, 'txt_r5': tr5, 'txt_r10': tr10, 'txt_r_mean': tr_mean,
        'img_r1': ir1, 'img_r5': ir5, 'img_r10': ir10, 'img_r_mean': ir_mean,
        'r_mean': (tr_mean + ir_mean) / 2,
    }


@torch.no_grad()
def itm_eval(scores_i2t, scores_t2i, txt2img, img2txt):
    
    #Images->Text 
    ranks = np.zeros(scores_i2t.shape[0])
    for index, score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1] 
        # Score
        rank = 1e20
        for i in img2txt[index]: 
            tmp = np.where(inds == i)[0][0] 
            if tmp < rank:
                rank = tmp 
        ranks[index] = rank

    # Compute metrics
    tr1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
  
    #Text->Images 
    ranks = np.zeros(scores_t2i.shape[0])
    
    for index,score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        ranks[index] = np.where(inds == txt2img[index])[0][0]

    # Compute metrics
    ir1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    ir5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    ir10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)        

    tr_mean = (tr1 + tr5 + tr10) / 3
    ir_mean = (ir1 + ir5 + ir10) / 3
    r_mean = (tr_mean + ir_mean) / 2

    eval_result =  {'txt_r1': tr1,
                    'txt_r5': tr5,
                    'txt_r10': tr10,
                    'txt_r_mean': tr_mean,
                    'img_r1': ir1,
                    'img_r5': ir5,
                    'img_r10': ir10,
                    'img_r_mean': ir_mean,
                    'r_mean': r_mean}
    return eval_result


class DistilledBatchLoader:
    """Batches of a distilled set held in memory.

    Each batch is the first ``batch_size`` entries of a fresh permutation, as in the
    PDS/LoRS evaluation code; the sampling scheme is kept unchanged so results are
    comparable with that protocol.
    """

    def __init__(self, images_train, labels_train, batch_size):
        self.images_train = images_train
        self.labels_train = labels_train
        self.batch_size = batch_size

    def __iter__(self):
        size = self.images_train.shape[0]
        num_batch = int(ceil(size / self.batch_size))
        indices = np.arange(size)
        for _ in range(num_batch):
            np.random.shuffle(indices)
            ids = indices[:self.batch_size]
            yield self.images_train[ids], self.labels_train[ids]


def evaluate_test_best(it_eval, net, images_train, labels_train, lr_txt, testloader, args,
                       text_test_embed, mom=0.9, l2=0.0005, test_image_embed=None,
                       syn_image_embed=None):
    """PDS protocol: train the text projection, report the best of 11 test checkpoints."""
    net = net.to(args.device)
    labels_train = torch.Tensor(labels_train)
    images_train = (images_train if syn_image_embed is None else syn_image_embed).to(args.device)
    labels_train = labels_train.to(args.device)

    Epoch = int(args.epoch_eval_train)
    optimizer = torch.optim.SGD([
        {'params': net.text_projection.parameters(), 'lr': lr_txt},
        ], lr=0, momentum=mom, weight_decay=l2)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[Epoch//2+1], gamma=0.1)
    trainloader = DistilledBatchLoader(images_train, labels_train, batch_size=args.batch_train)

    acc_train_list = []
    eval_freq = Epoch // 10
    eval_epochs = list(range(0, Epoch+1, eval_freq))  # 11 checkpoints in total

    best_result = None
    for ep in tqdm(range(Epoch+1), ncols=60, disable=not sys.stdout.isatty()):
        _, acc_train = epoch(
            ep, trainloader, net, optimizer, args,
            images_are_embeddings=syn_image_embed is not None)
        acc_train_list.append(acc_train)
        if ep in eval_epochs:
            with torch.no_grad():
                score_i2t, score_t2i = epoch_test(
                    testloader, net, args.device, text_test_embed, args,
                    image_embeds=test_image_embed)
                result = itm_eval(score_i2t, score_t2i, testloader.dataset.txt2img,
                                  testloader.dataset.img2txt)
                if best_result is None or result["r_mean"] > best_result["r_mean"]:
                    best_result = result
        lr_scheduler.step()

    assert best_result is not None
    return net, acc_train_list, best_result


def evaluate_val_best(it_eval, net, images_train, labels_train, lr_txt, val_loader,
                      test_loader, args, val_text_embed, test_text_embed, mom=0.9, l2=0.0005,
                      val_image_embed=None, test_image_embed=None, syn_image_embed=None):
    """Select a downstream checkpoint on validation, then evaluate test once.

    The PDS protocol implemented by ``evaluate_test_best`` evaluates
    eleven checkpoints on the test set and reports the best. This path leaves its optimizer
    and schedule unchanged, but makes the checkpoint decision on the Karpathy validation
    split. Only the trainable text projection is snapshotted; the image backbone is frozen.
    """
    net = net.to(args.device)
    labels_train = torch.as_tensor(labels_train)
    images_train = (images_train if syn_image_embed is None else syn_image_embed).to(args.device)
    labels_train = labels_train.to(args.device)

    epochs = int(args.epoch_eval_train)
    optimizer = torch.optim.SGD(
        [{'params': net.text_projection.parameters(), 'lr': lr_txt}],
        lr=0, momentum=mom, weight_decay=l2)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[epochs // 2 + 1], gamma=0.1)
    trainloader = DistilledBatchLoader(images_train, labels_train, batch_size=args.batch_train)

    eval_freq = max(epochs // 10, 1)
    eval_epochs = set(range(0, epochs + 1, eval_freq))
    best_val = None
    best_epoch = None
    best_projection = None
    acc_train_list = []

    for ep in tqdm(range(epochs + 1), ncols=60, disable=not sys.stdout.isatty()):
        _, acc_train = epoch(
            ep, trainloader, net, optimizer, args,
            images_are_embeddings=syn_image_embed is not None)
        acc_train_list.append(acc_train)
        if ep in eval_epochs:
            with torch.no_grad():
                val_result = epoch_test_metrics(
                    val_loader, net, args.device, val_text_embed, args,
                    image_embeds=val_image_embed)
            if best_val is None or val_result['r_mean'] > best_val['r_mean']:
                best_val = val_result
                best_epoch = ep
                best_projection = {
                    k: v.detach().cpu().clone()
                    for k, v in net.text_projection.state_dict().items()
                }
        lr_scheduler.step()

    assert best_projection is not None and best_val is not None
    net.text_projection.load_state_dict(best_projection)
    with torch.no_grad():
        test_result = epoch_test_metrics(
            test_loader, net, args.device, test_text_embed, args,
            image_embeds=test_image_embed)
    net.eval_selection_record = {
        'selected_epoch': int(best_epoch),
        'validation_metrics': {k: float(v) for k, v in best_val.items()},
    }
    logging.info('eval run %d selected epoch %d on validation (mean %.4f); '
                 'one-shot test mean %.4f', it_eval, best_epoch,
                 best_val['r_mean'], test_result['r_mean'])
    return net, acc_train_list, test_result
