from torch import Tensor

from .base import Explainer


class Intrinsic(Explainer):
    """Ante-hoc: the model explains itself (attention, prototypes, learnlet layers, ...).

    Works with any model that implements `explain(x, target) -> [B, H, W]`.
    """

    def explain(self, x: Tensor, target: Tensor) -> Tensor:
        return self.model.explain(x, target)
