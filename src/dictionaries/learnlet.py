from pathlib import Path

import torch
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from torch import Tensor, nn

from .starlet import B3_SPLINE, scales_for

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# ImageNet weights of Bonjean et al. (2026), pinned to a commit of github.com/vicbonj/learnlet (MIT).
IMAGENET_WEIGHTS = ("https://raw.githubusercontent.com/vicbonj/learnlet/fb2990b23e752a182fad9b6119ffdf14e6cfd43c/"
                    "weights/LEARNLET_FINAL_64_5_sc5_True_hard.pth")
MAX_SCALES = 7  # built when n_scales is None: enough for 512 px tiles (scales_for(512))


def fit_levels(state: dict, n: int) -> dict:
    """A Learnlet state dict with any number of detail levels -> one with n of them.

    Extra levels are dropped (the first n are kept unchanged). Missing ones start as
    copies of the coarsest given level: its filters, applied at the new level's larger
    dilation, and its threshold. This is how the 4-level ImageNet weights start a
    Learnlet with more scales before fine-tuning.
    """
    given = sum(k.startswith("convs_S.") for k in state)
    out = {k: v for k, v in state.items() if not k.startswith(("convs_A.", "convs_S.", "convs_starlet.", "mininet.dense3."))}
    rows = [min(j, given - 1) for j in range(n)]
    for j, i in enumerate(rows):
        for key in ("convs_A.{}.parametrizations.weight.original", "convs_S.{}.weight", "convs_starlet.{}.weight"):
            out[key.format(j)] = state[key.format(i)]
    out["mininet.dense3.weight"] = state["mininet.dense3.weight"][rows]
    out["mininet.dense3.bias"] = state["mininet.dense3.bias"][rows]
    return out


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

    `n_scales` None builds MAX_SCALES scales and uses as many as the tile size allows
    (`scales_for`: 5, 6, 7 for 128, 256, 512 px), so one Learnlet serves every grid.
    Level i's filters do not depend on how many levels follow, so dropping the coarsest
    detail levels keeps the rest valid, and reconstruction stays exact.

    Same parameter names as github.com/vicbonj/learnlet, so its ImageNet weights load
    (`pretrained`; 64 filters of 5 x 5 only). They have 5 scales (4 detail levels);
    other numbers go through `fit_levels`: detail levels 5 and 6 (dilations 16, 32)
    start as copies of level 4 (dilation 8).
    `checkpoint` (path from the project root) loads a fine-tuned state dict instead,
    also through `fit_levels`. As a dictionary, `encode` skips the thresholding unless
    `sigma` is given; `forward(x, sigma)` is the denoiser.
    """

    def __init__(self, n_scales: int | None = None, kernel_size: int = 5, filters: int = 64, thresh: str = "hard",
                 pretrained: bool = True, checkpoint: str | None = None):
        super().__init__()
        self.n_scales, self.thresh = n_scales, thresh
        n_levels = (n_scales or MAX_SCALES) - 1
        pad = (kernel_size - 1) // 2
        self.convs_A, self.convs_S, self.convs_starlet = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(n_levels):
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
        self.mininet = MiniNet(n_levels)
        if checkpoint is not None:
            state = torch.load(PROJECT_ROOT / checkpoint, map_location="cpu", weights_only=True)
        elif pretrained:
            state = torch.hub.load_state_dict_from_url(IMAGENET_WEIGHTS, map_location="cpu", weights_only=True)
        if checkpoint is not None or pretrained:
            self.load_state_dict(fit_levels(state, n_levels))

    def thresholds(self) -> Tensor:
        """The learned factors k_i in (0, 5), one per detail level."""
        return self.mininet(self.k_init) * 5

    def encode(self, x: Tensor, sigma: float | Tensor | None = None) -> list[Tensor]:
        """Levels [B, C, 1 + filters, H, W] (identity coefficient first) and the coarse level [B, C, 1, H, W].

        Uses the first n_scales - 1 detail levels (n_scales: the given one, or by tile
        size, at most the number built). With `sigma` (a number or one per image [B])
        the coefficients are thresholded at k_i * sigma.
        """
        b, c, h, w = x.shape
        smooth, levels = x.reshape(b * c, 1, h, w), []
        if sigma is not None:
            sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).reshape(-1, 1, 1, 1, 1)
            k = self.thresholds()
        n_levels = (self.n_scales or min(scales_for(min(h, w)), len(self.convs_A) + 1)) - 1
        for i, (starlet, analysis) in enumerate(zip(self.convs_starlet[:n_levels], self.convs_A[:n_levels])):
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


def random_learnlet(seed: int = 0, n_scales: int | None = None, kernel_size: int = 5, filters: int = 64) -> Learnlet:
    """The Learnlet with untrained filters: the control that separates learning from redundancy.

    Same architecture and redundancy as `Learnlet` (1 + `filters` coefficients per detail
    level, pixel and colour), but the filters keep PyTorch's default initialisation, the
    one vicbonj/learnlet starts training from (analysis filters scaled to unit l2 norm).
    Reconstruction stays exact, as it holds for any filters. `seed` fixes the filters, so
    every tile and run sees the same dictionary; the global random state is left alone.

    Untrained, the synthesis does not undo the analysis: per level |S A delta| is 4-7,
    against ~1 for the ImageNet weights, so a level's 64 learned coefficients and its
    identity coefficient largely cancel instead of the learned ones carrying the level.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Learnlet(n_scales, kernel_size, filters, pretrained=False)
