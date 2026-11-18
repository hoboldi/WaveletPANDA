"""Explanation methods. Each one wraps a model and maps images [B, C, H, W] of any
size and target classes [B] to relevance maps [B, H, W] (see base.Explainer).

To add one: subclass Explainer in a new file here, add it to EXPLAINERS and pick
it in a config with `explainer: {name: <key>, ...}`.
"""
from torch import nn

from .base import Explainer
from .gradcam import GradCAM
from .gradients import IntegratedGradients, SmoothGrad
from .lime import LIME
from .rde import RDE
from .shap import KernelSHAP
from .wam import WAM

EXPLAINERS = {
    "gradcam": GradCAM,                           # post-hoc: model.cam_layer activations x gradients
    "integrated_gradients": IntegratedGradients,  # post-hoc: IG on pixels
    "lime": LIME,                                 # post-hoc: linear model over random superpixel subsets (forward passes only)
    "rde": RDE,                                   # post-hoc: sparse mask over a dictionary (pixel, starlet, learnlet, learnlet_random, shearlet)
    "shap": KernelSHAP,                           # post-hoc: KernelSHAP, Shapley values of the same superpixels as lime
    "smoothgrad": SmoothGrad,                     # post-hoc: SmoothGrad on pixels
    "wam": WAM,                                   # post-hoc: WAM (Kasmi et al., 2025) as in its code: Haar gradients, SmoothGrad or IG
}


def build_explainer(name: str, model: nn.Module, **kwargs) -> Explainer:
    if name not in EXPLAINERS:
        raise ValueError(f"Unknown explainer {name!r}, choose from {list(EXPLAINERS)}")
    return EXPLAINERS[name](model, **kwargs)
