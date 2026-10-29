from abc import ABC, abstractmethod

from torch import Tensor, nn


class Explainer(ABC):
    """Base class for all explanation methods.

    Post-hoc methods inspect a trained model from the outside (gradients,
    perturbations, ...); ante-hoc methods read what the model produces itself.
    """

    def __init__(self, model: nn.Module):
        self.model = model

    @abstractmethod
    def explain(self, x: Tensor, target: Tensor) -> Tensor:
        """Explain why the model predicts class `target` [B] for images `x` [B, C, H, W].

        Works for any H x W and returns a relevance map [B, H, W] of the same size.
        """
