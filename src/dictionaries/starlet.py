import torch
import torch.nn.functional as F
from torch import Tensor, nn

B3_SPLINE = torch.tensor([1, 4, 6, 4, 1]) / 16


class Starlet(nn.Module):
    """Starlet: the isotropic undecimated (à trous) wavelet transform.

    Blurs `n_scales - 1` times with the B3-spline kernel, spread by 2^i at step i;
    each detail level is what one blur removed, and the last level is the remaining
    blur. The levels add up to the image. This is the fixed skeleton of the Learnlet.
    """

    def __init__(self, n_scales: int = 5):
        super().__init__()
        self.n_scales = n_scales
        self.register_buffer("kernel", torch.outer(B3_SPLINE, B3_SPLINE)[None, None])

    def encode(self, x: Tensor) -> list[Tensor]:
        b, c, h, w = x.shape
        smooth, levels = x.reshape(b * c, 1, h, w), []
        for i in range(self.n_scales - 1):
            d = 2 ** i
            blurred = F.conv2d(F.pad(smooth, (2 * d,) * 4, mode="reflect"), self.kernel, dilation=d)
            levels.append((smooth - blurred).view(b, c, 1, h, w))
            smooth = blurred
        return levels + [smooth.view(b, c, 1, h, w)]

    def decode(self, levels: list[Tensor]) -> Tensor:
        return sum(level[:, :, 0] for level in levels)
