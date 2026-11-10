from pathlib import Path

import torch
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from torch import Tensor, nn

from .starlet import B3_SPLINE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# ImageNet weights of Bonjean et al. (2026), pinned to a commit of github.com/vicbonj/learnlet (MIT).
IMAGENET_WEIGHTS = ("https://raw.githubusercontent.com/vicbonj/learnlet/fb2990b23e752a182fad9b6119ffdf14e6cfd43c/"
                    "weights/LEARNLET_FINAL_64_5_sc5_True_hard.pth")


class MiniNet(nn.Module):
    """Learned thresholds: a small MLP of a constant input, so one free number k_i in (0, 1) per scale."""

    def __init__(self, n: int):
        super().__init__()
        self.dense, self.dense2, self.dense3 = nn.Linear(1, 128), nn.Linear(128, 64), nn.Linear(64, n)

    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.dense3(self.dense2(self.dense(x))))


class NormalizeByL2(nn.Module):
    def forward(self, weight: Tensor) -> Tensor:
        return weight / (weight.norm(dim=(2, 3), keepdim=True) + 1e-8)


class Learnlet(nn.Module):
    """Learnlet (Ramzi et al., 2020) in the version of Bonjean et al. (2026, LCS) and their code.

    On each detail level of a fixed starlet transform: an identity filter plus `filters`
    learned analysis filters A (unit l2 norm), a threshold k_i * sigma with one learned
    k_i in (0, 5) per scale, and learned synthesis filters S. A level is rebuilt as
    u - S A u + S a from its identity coefficient u and learned coefficients a, so with
    nothing thresholded (a = A u) it is exactly u, and the levels add up to the image.
    The same `convs_A` serve both terms, as in the original code (the dictionarylearning
    port had a second copy, which broke this).

    Same parameter names as github.com/vicbonj/learnlet, so its ImageNet weights load
    (`pretrained`, only for the default sizes); `checkpoint` (path from the project
    root) loads a fine-tuned state dict instead. As a dictionary, `encode` skips the
    thresholding unless `sigma` is given; `forward(x, sigma)` is the denoiser.
    """

    def __init__(self, n_scales: int = 5, kernel_size: int = 5, filters: int = 64, thresh: str = "hard",
                 pretrained: bool = True, checkpoint: str | None = None):
        super().__init__()
        self.thresh = thresh
        pad = (kernel_size - 1) // 2
        self.convs_A, self.convs_S, self.convs_starlet = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(n_scales - 1):
            d = 2 ** i
            self.convs_A.append(nn.Conv2d(1, filters, kernel_size, bias=False, padding=pad * d, dilation=d,
                                          padding_mode="reflect"))
            parametrize.register_parametrization(self.convs_A[i], "weight", NormalizeByL2())
            self.convs_S.append(nn.Conv2d(filters, filters, kernel_size, bias=False, padding=pad * d, dilation=d,
                                          padding_mode="reflect", groups=filters))
            starlet = nn.Conv2d(1, 1, 5, bias=False, padding=2 * d, dilation=d, padding_mode="reflect")
            starlet.weight = nn.Parameter(torch.outer(B3_SPLINE, B3_SPLINE)[None, None], requires_grad=False)
            self.convs_starlet.append(starlet)
        self.k_init = nn.Parameter(torch.ones(1), requires_grad=False)
        self.mininet = MiniNet(n_scales - 1)
        if checkpoint is not None:
            self.load_state_dict(torch.load(PROJECT_ROOT / checkpoint, map_location="cpu", weights_only=True))
        elif pretrained:
            self.load_state_dict(torch.hub.load_state_dict_from_url(IMAGENET_WEIGHTS, map_location="cpu",
                                                                    weights_only=True))

    def thresholds(self) -> Tensor:
        """The learned factors k_i in (0, 5), one per detail level."""
        return self.mininet(self.k_init) * 5

    def encode(self, x: Tensor, sigma: float | Tensor | None = None) -> list[Tensor]:
        """Levels [B, C, 1 + filters, H, W] (identity coefficient first) and the coarse level [B, C, 1, H, W].

        With `sigma` (a number or one per image [B]) the coefficients are thresholded at k_i * sigma.
        """
        b, c, h, w = x.shape
        smooth, levels = x.reshape(b * c, 1, h, w), []
        if sigma is not None:
            sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).reshape(-1, 1, 1, 1, 1)
            k = self.thresholds()
        for i, (starlet, analysis) in enumerate(zip(self.convs_starlet, self.convs_A)):
            blurred = starlet(smooth)
            detail = smooth - blurred
            coefficients = torch.cat([detail, analysis(detail)], 1).view(b, c, -1, h, w)
            if sigma is not None:
                t = k[i] * sigma
                if self.thresh == "hard":  # differentiable hard thresholding, as in the original code
                    coefficients = coefficients * torch.sigmoid((coefficients.abs() - t) / 1e-3)
                else:
                    coefficients = coefficients.sign() * F.relu(coefficients.abs() - t)
            levels.append(coefficients)
            smooth = blurred
        return levels + [smooth.view(b, c, 1, h, w)]

    def decode(self, levels: list[Tensor]) -> Tensor:
        image = levels[-1][:, :, 0]
        b, c, h, w = image.shape
        for coefficients, analysis, synthesis in zip(levels[:-1], self.convs_A, self.convs_S):
            flat = coefficients.reshape(b * c, -1, h, w)
            identity = flat[:, :1]
            level = identity - synthesis(analysis(identity)).sum(1, keepdim=True) + synthesis(flat[:, 1:]).sum(1, keepdim=True)
            image = image + level.view(b, c, h, w)
        return image

    def forward(self, x: Tensor, sigma: float | Tensor) -> Tensor:
        """Denoise x [B, C, H, W] with noise level `sigma`."""
        return self.decode(self.encode(x, sigma))
