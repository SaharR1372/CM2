"""Datasets, loaders and the frozen-CLIP embedding extraction."""
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm

from cm2.data.datasets import ANNOTATION_FILES, PairedTrainSet, RetrievalEvalSet
from cm2.models.networks import TwoTowerModel

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _encode_texts(net, texts, chunk_size=2000):
    chunks = []
    for i in tqdm(range(0, len(texts), chunk_size)):
        chunks.append(net.text_encoder(texts[i:i + chunk_size]).cpu())
        torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def textprocess(args, loader, split='test'):
    """Embed the captions of an evaluation split and cache them under ``embed_path``."""
    net = TwoTowerModel(args).to(args.device)
    net.eval()
    texts = loader.dataset.text
    if args.dataset == 'flickr':
        embed = net.text_encoder(texts).cpu()
    elif args.dataset == 'coco':
        embed = _encode_texts(net, texts)
    else:
        raise NotImplementedError(args.dataset)
    np.savez(f'{args.embed_path}/{args.dataset}_{args.text_encoder}_{split}_text_embed.npz',
             **{f'{split}_embed': embed.numpy()})


@torch.no_grad()
def textprocess_train(args, texts):
    """Embed every training caption and cache the result under ``embed_path``."""
    if args.dataset not in ('flickr', 'coco'):
        raise NotImplementedError(args.dataset)
    net = TwoTowerModel(args).to(args.device)
    net.eval()
    embed = _encode_texts(net, texts)
    print('train text embeddings:', tuple(embed.shape))
    np.savez(f'{args.embed_path}/{args.dataset}_{args.text_encoder}_train_text_embed.npz',
             train_embed=embed.numpy())


@torch.no_grad()
def imgprocess_train(args, trainloader):
    """Embed every training image and cache the result under ``embed_path``."""
    if args.dataset not in ('flickr', 'coco'):
        raise NotImplementedError(args.dataset)
    net = TwoTowerModel(args).to(args.device)
    net.eval()
    chunks = []
    for batch_imgs, _, _ in tqdm(trainloader):
        chunks.append(net.image_encoder(batch_imgs).cpu())
        torch.cuda.empty_cache()
    embed = torch.cat(chunks, dim=0)
    print('train image embeddings:', tuple(embed.shape))
    np.savez(f'{args.embed_path}/{args.dataset}_{args.image_encoder}_train_img_embed.npz',
             train_embed=embed.numpy())


def create_dataset(args):
    """The train / val / test datasets and the evaluation image transform.

    The training set yields raw PIL images (the CLIP processor does its own
    preprocessing); the evaluation splits use ``transform_test``.
    """
    transform_test = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size),
                          interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    if args.dataset not in ANNOTATION_FILES:
        raise NotImplementedError(args.dataset)
    train_dataset = PairedTrainSet(args.dataset, args.data_root)
    val_dataset = RetrievalEvalSet(args.dataset, args.data_root, 'val', transform_test)
    test_dataset = RetrievalEvalSet(args.dataset, args.data_root, 'test', transform_test)
    return train_dataset, val_dataset, test_dataset, transform_test


def get_dataset(args, collate_fns=(None, None, None), include_val=False):
    """Datasets plus sequential (unshuffled) loaders over each split."""
    print("Creating retrieval dataset")
    train_dataset, val_dataset, test_dataset, transform_test = create_dataset(args)
    train_loader, val_loader, test_loader = [
        DataLoader(dataset, batch_size=args.batch_train, num_workers=4, pin_memory=True,
                   sampler=None, shuffle=False, collate_fn=collate_fn, drop_last=False)
        for dataset, collate_fn in zip((train_dataset, val_dataset, test_dataset), collate_fns)
    ]
    if include_val:
        return (train_loader, val_loader, test_loader, train_dataset, val_dataset,
                test_dataset, transform_test)
    return train_loader, test_loader, train_dataset, test_dataset, transform_test


def collate_fn_train(batch):
    images, captions, image_ids = zip(*batch)
    return list(images), list(captions), list(image_ids)


def collate_fn_test(batch):
    images, indices = zip(*batch)
    return list(images), indices
