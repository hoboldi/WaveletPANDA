import warnings

import torch
from captum.attr import IntegratedGradients as CaptumIntegratedGradients
from captum.attr import NoiseTunnel, Saliency
from torch import Tensor

from .base import Explainer


class SmoothGrad(Explainer):
    """Post-hoc: SmoothGrad (Smilkov et al., 2017).

    The gradient of the target logit with respect to the tile, averaged over
    `n_samples` copies of it with Gaussian noise of std `noise` x (max - min of the
    tile), through Captum (NoiseTunnel over Saliency). The paper suggests 50 samples
    (little change beyond) and 10-20 % noise; our defaults, 0.10 and 200, come from a sweep
    on resnet50 (2026-11-15): from 0.15 on a checkerboard (the ResNet's stride grid) shows on
    glass and tile borders, 0.10 follows the glands, 200 copies correlate >= 0.97 with 100.

    Relevance of a pixel: the absolute value of its attribution summed over the colours
    (Smilkov et al. find absolute values clearer on ImageNet). Tiles are explained one
    at a time, `batch_size` noisy tiles per forward pass.
    """

    def __init__(self, model, n_samples: int = 200, noise: float = 0.10, batch_size: int = 5):
        super().__init__(model)
        self.n_samples, self.noise, self.batch_size = n_samples, noise, batch_size

    def attribution(self, x: Tensor, target: int) -> Tensor:
        """Attribution of every pixel and colour of one tile x [1, 3, H, W]."""
        return NoiseTunnel(Saliency(self.model)).attribute(
            x, nt_type="smoothgrad", nt_samples=self.n_samples, nt_samples_batch_size=self.batch_size,
            stdevs=self.noise * (x.max() - x.min()).item(), target=target, abs=False)

    def explain(self, x: Tensor, target: Tensor) -> Tensor:
        return torch.cat([self.attribution(x[i:i + 1], int(target[i])).detach().sum(1).abs() for i in range(len(x))])


class IntegratedGradients(SmoothGrad):
    """Post-hoc: Integrated Gradients (Sundararajan et al., 2017).

    Attribution of pixel x_i: (x_i - b_i) times the gradient of the target logit
    averaged along the straight path from the baseline b (the tile at grey level
    `baseline`; 0 is IG's black image, our default 1 is white, i.e. glass) to the tile, through Captum's
    IntegratedGradients (`n_steps` Gauss-Legendre points; IG suggests 20-300; 64 kept
    completeness within 5 % on the tiles we checked).
    Completeness: the attributions sum to logit(tile) - logit(baseline); a warning is
    raised when they are more than 5 % off, as IG recommends checking. Relevance as
    SmoothGrad: the absolute value of the colour sum.
    """

    def __init__(self, model, n_steps: int = 64, baseline: float = 1.0, batch_size: int = 5):
        super().__init__(model, batch_size=batch_size)
        self.n_steps, self.baseline = n_steps, baseline

    def attribution(self, x: Tensor, target: int) -> Tensor:
        baseline = torch.full_like(x, self.baseline)
        gradient = CaptumIntegratedGradients(self.model, multiply_by_inputs=False).attribute(
            x, baselines=baseline, target=target, n_steps=self.n_steps, internal_batch_size=self.batch_size)
        with torch.no_grad():
            logits = self.model(torch.cat([x, baseline]))[:, target]
        total, expected = ((x - baseline) * gradient).sum().item(), (logits[0] - logits[1]).item()
        if abs(total - expected) > 0.05 * abs(expected):
            warnings.warn(f"IG attributions sum to {total:.3f}, logit(tile) - logit(baseline) is {expected:.3f}: "
                          f"more than 5 % off, raise n_steps ({self.n_steps})")
        return (x - baseline) * gradient
