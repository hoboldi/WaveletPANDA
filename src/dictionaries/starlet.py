import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

B3_SPLINE = torch.tensor([1, 4, 6, 4, 1]) / 16


def scales_for(size: int) -> int:
    """Default number of scales for a tile of `size` px: log2(size) - 2, i.e. 5, 6, 7 for
    128, 256, 512 px. The coarsest detail level's kernel (4 (2^j - 1) + 1 px for level j)
    then covers about half the tile: 61, 125, 253 px."""
    return max(2, int(math.log2(size)) - 2)


class Starlet(nn.Module):
    """Starlet: the isotropic undecimated (à trous) wavelet transform.

    Blurs `n_scales - 1` times with the B3-spline kernel, spread by 2^i at step i;
    each detail level is what one blur removed, and the last level is the remaining
    blur. The levels add up to the image. This is the fixed skeleton of the Learnlet.
    `n_scales` None picks it from the tile size (`scales_for`).
    """

    def __init__(self, n_scales: int | None = None):
        super().__init__()
        self.n_scales = n_scales
        self.register_buffer("kernel", torch.outer(B3_SPLINE, B3_SPLINE)[None, None])

    def encode(self, x: Tensor) -> list[Tensor]:
        b, c, h, w = x.shape
        smooth, levels = x.reshape(b * c, 1, h, w), []
        for i in range((self.n_scales or scales_for(min(h, w))) - 1):
            d = 2 ** i
            blurred = F.conv2d(F.pad(smooth, (2 * d,) * 4, mode="reflect"), self.kernel, dilation=d)
            levels.append((smooth - blurred).view(b, c, 1, h, w))
            smooth = blurred
        return levels + [smooth.view(b, c, 1, h, w)]

    def decode(self, levels: list[Tensor]) -> Tensor:
        return sum(level[:, :, 0] for level in levels)
