import torch
import torch.nn.functional as F
from torch import Tensor

from .base import Explainer


class GradCAM(Explainer):
    """Post-hoc: Grad-CAM (Selvaraju et al., 2017).

    Weights each channel of the model's `cam_layer` output by the spatial mean of the
    target logit's (pre-softmax) gradient, sums over channels and keeps the positive
    part. Works on every Classifier: `to_grid` turns the layer's output into a map
    [B, C, h, w] and `to_pixels` puts the h x w map back onto the
    input, so its resolution is one grid cell (README, Models). Needs the model in eval mode.
    """

    def explain(self, x: Tensor, target: Tensor) -> Tensor:
        if len(x) > 1:  # one tile per backward pass, to bound memory on 1024 px tiles
            return torch.cat([self.explain(x[i:i + 1], target[i:i + 1]) for i in range(len(x))])
        size = x.shape[-2:]
        outputs = []
        hook = self.model.cam_layer.register_forward_hook(lambda module, inputs, output: outputs.append(output))
        try:
            with torch.enable_grad():
                # The input needs a gradient, else a frozen backbone gives the layer none.
                logits = self.model(x.detach().requires_grad_())
                # Summing over the batch gives each tile its own gradient: in eval mode tiles don't interact.
                gradient, = torch.autograd.grad(logits.gather(1, target[:, None]).sum(), outputs[0])
        finally:
            hook.remove()
        activation = self.model.to_grid(outputs[0].detach(), size)
        weights = self.model.to_grid(gradient, size).mean(dim=(2, 3), keepdim=True)
        return self.model.to_pixels(F.relu((weights * activation).sum(1)), size)
