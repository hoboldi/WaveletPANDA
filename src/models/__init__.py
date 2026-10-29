"""Models. Each one maps images [B, 3, H, W] of any size to logits [B, num_classes]
(features [B, D] with num_classes=0). See base.Classifier for what explainers can rely on.

Inputs are RGB in [0, 1]; a model applies its own normalisation (mean/std) inside.
All take `num_classes`, `pretrained` and `freeze` (train only the linear head).
To add one: subclass Classifier in a new file here, add it to MODELS and pick it in a
config with `model: {name: <key>, ...}`.
Ante-hoc models (interpretable by design) also implement
`explain(x, target) -> [B, H, W]`; use them with `explainer: {name: intrinsic}`.
"""
from torch import nn

from .base import Classifier
from .resnet import ResNet50
from .vit import uni2h, vit_b16

MODELS = {
    "resnet50": ResNet50,  # CNN, ImageNet
    "vit_b16": vit_b16,    # transformer, ImageNet
    "uni2h": uni2h,        # pathology foundation model (ViT-H/14), frozen by default
}


def build_model(name: str, **kwargs) -> Classifier:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}, choose from {list(MODELS)}")
    return MODELS[name](**kwargs)
