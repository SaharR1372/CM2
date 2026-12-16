"""The two-tower model: a frozen image tower, frozen CLIP text features, a trainable head.

Used in two places.  At distillation time only its frozen CLIP encoders are called, to
embed the real corpus.  At evaluation time it is the downstream model of the PDS
protocol: a frozen ``timm`` backbone on the image side and a trainable projection of
frozen CLIP sentence embeddings on the text side.
"""
import copy

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


class ProjectionHead(nn.Module):
    """Residual two-layer projection of the text features into the image-feature space."""

    def __init__(self, embedding_dim, projection_dim=768, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)

    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        x = self.layer_norm(x)
        return x


# Evaluation backbones, name -> timm id.  Following the PDS protocol, each is loaded
# pretrained with its classifier head left on, so the frozen image tower emits 1000-d
# ImageNet-1k logits.
EVAL_BACKBONES = {
    'nf_resnet50': 'nf_resnet50',
    'vit': 'vit_tiny_patch16_224',
    'resnet50': 'resnet50',
    'convnext_tiny': 'convnext_tiny',
    'swin_tiny': 'swin_tiny_patch4_window7_224',
    'deit_small': 'deit_small_patch16_224',
}
EVAL_FEATURE_DIM = 1000


def load_backbone(model_name, args):
    """Return ``(model, preprocess)``; ``preprocess`` is None for the timm backbones."""
    if model_name == 'clip':
        model = CLIPModel.from_pretrained(args.clip_model_id).to(args.device)
        # Pin the preprocessing implementation; transformers plans to change the
        # implicit default, which would otherwise change cached embeddings over time.
        preprocess = CLIPProcessor.from_pretrained(args.clip_model_id, use_fast=False)
        return model, preprocess
    if model_name in EVAL_BACKBONES:
        return timm.create_model(EVAL_BACKBONES[model_name], pretrained=True), None
    raise ValueError(f'unknown image encoder {model_name!r}; '
                     f"expected 'clip' or one of {sorted(EVAL_BACKBONES)}")


def _clip_feat(out):
    """Unwrap what CLIPModel.get_*_features returned.

    transformers < 5 returns the projected embedding as a bare tensor; transformers >= 5
    returns a BaseModelOutputWithPooling whose ``pooler_output`` is that same tensor.
    """
    return getattr(out, 'pooler_output', out)


class ImageEncoder(nn.Module):
    """Encode images to a fixed-size vector."""

    def __init__(self, args):
        super().__init__()
        self.model_name = args.image_encoder
        self.pretrained = args.image_pretrained
        self.trainable = args.image_trainable
        self.device = args.device

        self.model, self.preprocess = copy.deepcopy(load_backbone(self.model_name, args))
        for p in self.model.parameters():
            p.requires_grad = self.trainable

    def forward(self, x):
        if self.model_name == 'clip' and self.pretrained:
            images = self.preprocess(images=x, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output = self.model.get_image_features(**images)
            return _clip_feat(output)
        return self.model(x.to(self.device))


class TextEncoder(nn.Module):
    """Frozen CLIP sentence encoder."""

    def __init__(self, args):
        super().__init__()
        self.pretrained = args.text_pretrained
        self.trainable = args.text_trainable
        self.model_name = args.text_encoder
        self.device = args.device

        if self.model_name != 'clip':
            raise NotImplementedError(self.model_name)
        self.model, self.preprocess = copy.deepcopy(load_backbone(self.model_name, args))
        for p in self.model.parameters():
            p.requires_grad = self.trainable

    def forward(self, texts):
        inputs = self.preprocess(text=texts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            return _clip_feat(self.model.get_text_features(**inputs))


class TwoTowerModel(nn.Module):
    def __init__(self, args, temperature=0.07):
        super().__init__()
        self.image_embedding = EVAL_FEATURE_DIM
        # The distilled text half is a vector in the frozen text encoder's space, so its
        # width is that encoder's projection dim: 768 for CLIP ViT-L/14 (the default),
        # 1024 for OpenCLIP ViT-H/14, 1280 for ViT-bigG/14.
        self.text_embedding = int(getattr(args, 'text_embed_dim', 0)) or 768

        self.image_encoder = ImageEncoder(args)
        self.text_encoder = TextEncoder(args)
        self.device = args.device

        self.text_projection = ProjectionHead(
            embedding_dim=self.text_embedding, projection_dim=self.image_embedding).to(self.device)
        self.logit_scale = torch.ones([]) * np.log(1.0 / temperature)

    def forward(self, image, caption, epoch, image_is_embedding=False):
        """Symmetric InfoNCE between image features and projected text features.

        ``caption`` is a batch of text embeddings.  ``image`` is a batch of images, or of
        precomputed image features when ``image_is_embedding`` is set (the image tower is
        frozen, so evaluation may cache them).
        """
        self.image_encoder = self.image_encoder.to(self.device)
        self.text_encoder = self.text_encoder.to(self.device)

        image_features = image if image_is_embedding else self.image_encoder(image)
        image_features = F.normalize(image_features.float(), p=2, dim=1)
        text_features = F.normalize(self.text_projection(caption.float()), p=2, dim=1)

        logits = self.logit_scale.exp() * image_features @ text_features.t()
        ground_truth = torch.arange(len(logits)).type_as(logits).long()
        acc_i = (torch.argmax(logits, 1) == ground_truth).sum().item()
        acc_t = (torch.argmax(logits, 0) == ground_truth).sum().item()
        acc = (acc_i + acc_t) / 2

        loss = (F.cross_entropy(logits, ground_truth)
                + F.cross_entropy(logits.t(), ground_truth)) / 2
        return loss, acc
