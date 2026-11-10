import math

import torch
from captum._utils.models.linear_model import SkLearnRidge
from captum.attr import Lime
from skimage.segmentation import slic
from torch import Tensor

from .base import Explainer


class LIME(Explainer):
    """Post-hoc: LIME (Ribeiro et al., 2016) over SLIC superpixels, through Captum.

    Cuts the tile into superpixels of about `superpixel` x `superpixel` px (SLIC; 32 px =
    31 µm at 0.97 µm/px, ResNet-50's Grad-CAM cell on a 256 px tile), hides random subsets
    of them (each kept with probability 1/2, `n_samples` subsets, default 1000) and fits a
    weighted linear model from "which superpixels are kept" to the target class's
    probability. Each pixel gets its superpixel's coefficient [B, H, W]: positive is
    evidence for the class, negative against. Only forward passes, so it works on every
    model. SLIC's compactness 20 and smoothing sigma 1 give 52-64 of the 64 superpixels
    asked on 256 px PANDA tiles; skimage's defaults (10, no smoothing) give only 24-52.

    The settings are the lime package's for images (lime_image, 0.2.0.1), not Captum's
    defaults (Lasso, kernel on pixel distances): a subset z is weighted by
    sqrt(exp(-d^2 / kernel_width^2)), d the cosine distance between z and the full set,
    the model is a ridge regression (alpha 1), and hidden superpixels take their own mean
    colour (`fill: mean`, lime's hide_color=None); a number fills them with that grey
    level instead (0 black, 1 white = glass). lime cuts with quickshift; SLIC sets the
    size. Tiles are explained one at a time, `batch_size` perturbed tiles per forward pass.
    """

    def __init__(self, model, superpixel: int = 32, compactness: float = 20.0, n_samples: int | None = None,
                 batch_size: int = 50, fill: str | float = "mean", kernel_width: float = 0.25):
        super().__init__(model)
        self.superpixel, self.compactness = superpixel, compactness
        self.n_samples, self.batch_size = n_samples, batch_size
        self.fill, self.kernel_width = fill, kernel_width

    def attribution(self) -> Lime:
        return Lime(self.predict, interpretable_model=SkLearnRidge(alpha=1.0), similarity_func=self.similarity)

    def predict(self, x: Tensor) -> Tensor:
        return self.model(x).softmax(1)

    def similarity(self, inputs, perturbed, z: Tensor, **kwargs) -> float:
        """lime's kernel; the cosine distance of a binary z [1, M] to all ones is 1 - sqrt(|z| / M)."""
        d = 1 - math.sqrt(z.sum().item() / z.numel())
        return math.sqrt(math.exp(-d ** 2 / self.kernel_width ** 2))

    def segments(self, x: Tensor) -> Tensor:
        """SLIC superpixels of one tile x [3, H, W] -> labels [H, W], counted from 0."""
        n = max(1, round(x.shape[1] * x.shape[2] / self.superpixel ** 2))
        labels = slic(x.permute(1, 2, 0).cpu().numpy(), n_segments=n, compactness=self.compactness, sigma=1,
                      start_label=0)
        return torch.from_numpy(labels).to(x.device)

    def samples(self, m: int) -> int:
        """Perturbed tiles for m superpixels: `n_samples`, else lime's 1000."""
        return self.n_samples or 1000

    def baseline(self, x: Tensor, segments: Tensor) -> Tensor:
        """What hidden superpixels show [3, H, W]: their own mean colour, or the grey level `fill`."""
        if self.fill != "mean":
            return torch.full_like(x, float(self.fill))
        labels = segments.flatten()
        sums = torch.zeros(3, int(labels.max()) + 1, device=x.device).index_add_(1, labels, x.flatten(1))
        return (sums / torch.bincount(labels).clamp(min=1))[:, segments]

    def explain(self, x: Tensor, target: Tensor) -> Tensor:
        method, maps = self.attribution(), []
        for i in range(len(x)):
            segments = self.segments(x[i])
            attribution = method.attribute(x[i:i + 1], target=int(target[i]), feature_mask=segments[None, None],
                                           baselines=self.baseline(x[i], segments)[None],
                                           n_samples=self.samples(int(segments.max()) + 1),
                                           perturbations_per_eval=self.batch_size)
            maps.append(attribution[0, 0])
        return torch.stack(maps)
