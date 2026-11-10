"""Explanation methods. Each one wraps a model and maps images [B, C, H, W] of any
size and target classes [B] to relevance maps [B, H, W] (see base.Explainer).

To add one: subclass Explainer in a new file here, add it to EXPLAINERS and pick
it in a config with `explainer: {name: <key>, ...}`.
"""
from torch import nn

from .base import Explainer
from .gradcam import GradCAM
from .intrinsic import Intrinsic
from .lime import LIME
from .rde import RDE
from .shap import KernelSHAP

EXPLAINERS = {
    "gradcam": GradCAM,      # post-hoc: model.cam_layer activations x gradients
    "intrinsic": Intrinsic,  # ante-hoc: delegates to model.explain()
    "lime": LIME,            # post-hoc: linear model over random superpixel subsets (forward passes only)
    "rde": RDE,              # post-hoc: sparse mask over a dictionary (pixel, starlet, learnlet, shearlet)
    "shap": KernelSHAP,      # post-hoc: KernelSHAP, Shapley values of the same superpixels as lime
}


def build_explainer(name: str, model: nn.Module, **kwargs) -> Explainer:
    if name not in EXPLAINERS:
        raise ValueError(f"Unknown explainer {name!r}, choose from {list(EXPLAINERS)}")
    return EXPLAINERS[name](model, **kwargs)
