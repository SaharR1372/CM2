"""Flickr30K and MS-COCO with the Karpathy splits, in the BLIP annotation format.

Dataset classes and caption preprocessing are adapted from BLIP
(https://github.com/salesforce/BLIP, BSD-3-Clause) via the LoRS and PDS code.
"""
import json
import os
import re

from PIL import Image
from torch.utils.data import Dataset

ANNOTATION_FILES = {
    'flickr': {'train': 'flickr30k_train.json', 'val': 'flickr30k_val.json',
               'test': 'flickr30k_test.json'},
    'coco': {'train': 'coco_karpathy_train.json', 'val': 'coco_karpathy_val.json',
             'test': 'coco_karpathy_test.json'},
}


def pre_caption(caption, max_words=50):
    caption = re.sub(r"([.!\"()*#:;~])", ' ', caption.lower())
    caption = re.sub(r"\s{2,}", ' ', caption)
    caption = caption.rstrip('\n').strip(' ')
    caption_words = caption.split(' ')
    if len(caption_words) > max_words:
        caption = ' '.join(caption_words[:max_words])
    return caption


class PairedTrainSet(Dataset):
    """Training split: one (image, caption, image index) row per caption."""

    def __init__(self, dataset, data_root, transform=None, max_words=30):
        path = os.path.join(data_root, ANNOTATION_FILES[dataset]['train'])
        with open(path) as f:
            self.annotation = json.load(f)
        self.transform = transform
        self.image_root = data_root
        self.max_words = max_words

        self.img_ids = {}
        for ann in self.annotation:
            self.img_ids.setdefault(ann['image_id'], len(self.img_ids))

    def __len__(self):
        return len(self.annotation)

    def __getitem__(self, index):
        ann = self.annotation[index]
        image = Image.open(os.path.join(self.image_root, ann['image'])).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, pre_caption(ann['caption'], self.max_words), self.img_ids[ann['image_id']]

    def get_all_captions(self):
        return [pre_caption(ann['caption'], self.max_words) for ann in self.annotation]


class RetrievalEvalSet(Dataset):
    """Validation or test split: images, all their captions, and the two index maps."""

    def __init__(self, dataset, data_root, split, transform=None, max_words=30):
        path = os.path.join(data_root, ANNOTATION_FILES[dataset][split])
        with open(path) as f:
            self.annotation = json.load(f)
        self.transform = transform
        self.image_root = data_root

        self.text = []
        self.image = []
        self.txt2img = {}
        self.img2txt = {}
        txt_id = 0
        for img_id, ann in enumerate(self.annotation):
            self.image.append(ann['image'])
            self.img2txt[img_id] = []
            for caption in ann['caption']:
                self.text.append(pre_caption(caption, max_words))
                self.img2txt[img_id].append(txt_id)
                self.txt2img[txt_id] = img_id
                txt_id += 1

    def __len__(self):
        return len(self.annotation)

    def __getitem__(self, index):
        path = os.path.join(self.image_root, self.annotation[index]['image'])
        image = Image.open(path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, index
