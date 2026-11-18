import ptwt
import torch
import torch.nn.functional as F
from ptwt.constants import WaveletDetailTuple2d
from torch import Tensor

from .base import Explainer


class WAM(Explainer):
    """Post-hoc: the Wavelet Attribution Method (Kasmi et al., 2025), as its code does it
    (github.com/gabrielkasmi/wam, lib/wam_2D.py, commit 2a07781, WaveletAttribution2D).

    The tile is split by a Haar wavelet transform with `J` levels (ptwt, reflect mode):
    per level three orientations (horizontal, vertical, diagonal) at half the previous
    resolution, plus the approximation. The model sees the tile rebuilt from the
    coefficients; the gradient of the target logit is taken with respect to each
    coefficient. Readout per sub-band: the gradient averaged over the colours, made
    absolute and divided by the sub-band's maximum.

    `method` "smooth" (the code's default): that readout averaged over `n_samples`
    copies of the tile with Gaussian noise of std `stdev_spread` x (max - min of the
    tile), added to the image before the transform. "integratedgrad": the readout at
    the coefficients scaled by alpha = linspace(0, 1, n_samples) (alpha 0: a black
    image), integrated with the trapezoidal rule at unit spacing (np.trapz), times the
    coefficients' own readout (absolute, divided by the sub-band's maximum). That is the
    code's IG, not the paper's Eq. 8 ((z - z0) x the averaged gradient).

    `self.scales` [B, J, H, W], finest level first: per level the three orientations
    upsampled bilinearly to the tile and added (the code's reproject_wam; the
    approximation is left out, its approx_coeffs False). The heatmap is their mean over
    the levels, our choice: the code has no single pixel map.

    Differences from the code: tiles are explained one at a time and every noisy copy
    or path point is normalised by its own maxima (the code divides by the maximum over
    the batch); the noise comes from torch (seed `seed`), not numpy; `batch_size` copies
    go through the model at once.
    """

    def __init__(self, model, method: str = "smooth", J: int = 3, wavelet: str = "haar", mode: str = "reflect",
                 n_samples: int = 25, stdev_spread: float = 0.25, seed: int = 42, batch_size: int = 5):
        super().__init__(model)
        if method not in ("smooth", "integratedgrad"):
            raise ValueError(f"Unknown method {method!r}: smooth or integratedgrad")
        self.method, self.J, self.wavelet, self.mode = method, J, wavelet, mode
        self.n_samples, self.stdev_spread, self.seed, self.batch_size = n_samples, stdev_spread, seed, batch_size

    def bands(self, x: Tensor) -> list[Tensor]:
        """Sub-bands of x [N, C, H, W]: the approximation, then (h, v, d) per level, coarsest first."""
        coefficients = ptwt.wavedec2(x, self.wavelet, level=self.J, mode=self.mode)
        return [coefficients[0]] + [band for detail in coefficients[1:] for band in detail]

    def rebuild(self, bands: list[Tensor], size: tuple[int, int]) -> Tensor:
        details = [WaveletDetailTuple2d(*bands[i:i + 3]) for i in range(1, len(bands), 3)]
        return ptwt.waverec2([bands[0], *details], self.wavelet)[..., :size[0], :size[1]]

    @staticmethod
    def readout(bands: list[Tensor]) -> list[Tensor]:
        """Per sub-band [N, C, h, w] -> [N, h, w]: colour mean, absolute value, divided by its maximum."""
        out = []
        for band in bands:
            band = band.mean(1).abs()
            out.append(band / band.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12))
        return out

    def gradient_readout(self, bands: list[Tensor], target: int, size: tuple[int, int]) -> list[Tensor]:
        """Readout of the target logit's gradient with respect to coefficients [N, C, h, w] (N copies)."""
        bands = [band.detach().requires_grad_() for band in bands]
        with torch.enable_grad():
            logits = self.model(self.rebuild(bands, size))[:, target]
            gradients = torch.autograd.grad(logits.sum(), bands)  # copies are independent (eval mode)
        return self.readout(gradients)

    def explain_one(self, x: Tensor, target: int) -> Tensor:
        """Per-level maps [J, H, W] (finest first) for one tile x [1, 3, H, W]."""
        size = tuple(x.shape[-2:])
        if self.method == "smooth":
            generator = torch.Generator().manual_seed(self.seed)
            stdev = self.stdev_spread * (x.max() - x.min()).item()
            noise = stdev * torch.randn((self.n_samples, *x.shape[1:]), generator=generator).to(x.device)
            weights = torch.full((self.n_samples,), 1 / self.n_samples, device=x.device)
            inputs = [self.bands(x + noise[i:i + self.batch_size]) for i in range(0, self.n_samples, self.batch_size)]
        else:
            alphas = torch.linspace(0, 1, self.n_samples, device=x.device)
            weights = torch.ones_like(alphas)
            weights[0] = weights[-1] = 0.5  # trapezoidal rule, unit spacing
            z = self.bands(x)
            inputs = [[a[:, None, None, None] * band for band in z] for a in alphas.split(self.batch_size)]
        maps = None
        for chunk, w in zip(inputs, weights.split(self.batch_size)):
            summed = [(w[:, None, None] * m).sum(0) for m in self.gradient_readout(chunk, target, size)]
            maps = summed if maps is None else [a + b for a, b in zip(maps, summed)]
        if self.method == "integratedgrad":
            maps = [m * own[0] for m, own in zip(maps, self.readout(self.bands(x)))]
        levels = []
        for i in range(len(maps) - 3, 0, -3):  # finest level first; maps[0] is the approximation
            upsampled = F.interpolate(torch.stack(maps[i:i + 3])[:, None], size=size, mode="bilinear", align_corners=False)
            levels.append(upsampled.sum(0)[0])
        return torch.stack(levels)

    def explain(self, x: Tensor, target: Tensor) -> Tensor:
        self.scales = torch.stack([self.explain_one(x[i:i + 1], int(target[i])).detach() for i in range(len(x))])
        return self.scales.mean(1)
