import numpy as np
import pyshearlab
import torch
from pyshearlab import pyShearLab2D, pySLFilters, pySLUtilities
from torch import Tensor, nn


def filter_pair(name: str, kind: str) -> np.ndarray:
    """pySLFilters.dfilters as an object array, so that pyshearlab's `h0, h1 = dfilters(...) / np.sqrt(2)`
    divides each filter, as it did before NumPy 1.24, which refuses arrays of filters of different sizes."""
    pair = np.empty(2, dtype=object)
    pair[0], pair[1] = pySLFilters.dfilters(name, kind)
    return pair


pyShearLab2D.dfilters = pySLUtilities.dfilters = filter_pair


def shearlet_system(h: int, w: int, n_scales: int) -> tuple[Tensor, Tensor, Tensor]:
    """ShearLab's filters for an h × w image: spectra [N, H, W] (zero frequency in the
    centre), the scale of each [N] (1 coarsest, n_scales finest, 0 the lowpass) and the
    dual frame weights [H, W] (the sum of the squared spectra)."""
    system = pyshearlab.SLgetShearletSystem2D(0, h, w, n_scales)
    return (torch.from_numpy(system["shearlets"]).permute(2, 0, 1).float(),
            torch.from_numpy(system["shearletIdxs"][:, 1]),
            torch.from_numpy(system["dualFrameWeights"]).float())


class Shearlet(nn.Module):
    """Digital shearlets of ShearLab 3D (Kutyniok, Lim and Reisenhofer, 2016), as in ShearletX.

    The compactly supported, cone-adapted system of pyshearlab with `n_scales` scales:
    for 4 (ShearletX), 16 directions on each of the two finest scales, 8 on each of the
    two coarser ones and a lowpass, 49 filters. Filtering is done in the Fourier domain
    on the whole tile (periodic edges) and decoding divides by the dual frame weights,
    as pyshearlab's SLsheardec2D / SLshearrec2D do. Each level is one scale, its K
    coefficients its directions. The filters depend on the tile size and are built
    once per size and device.
    """

    def __init__(self, n_scales: int = 4):
        super().__init__()
        self.n_scales = n_scales
        self.systems = {}

    def system(self, h: int, w: int, device) -> tuple[Tensor, Tensor, list[int]]:
        """Spectra [N, H, W] (zero frequency at [0, 0]), finest scale first and the lowpass
        last, the dual frame weights [H, W] and the number of filters per level."""
        key = (h, w, str(device))
        if key not in self.systems:
            spectra, scales, weights = shearlet_system(h, w, self.n_scales)
            order = torch.argsort(scales, descending=True, stable=True)
            self.systems[key] = (torch.fft.ifftshift(spectra[order], dim=(-2, -1)).to(device),
                                 torch.fft.ifftshift(weights).to(device),
                                 torch.unique_consecutive(scales[order], return_counts=True)[1].tolist())
        return self.systems[key]

    def encode(self, x: Tensor) -> list[Tensor]:
        spectra, _, sizes = self.system(*x.shape[-2:], x.device)
        coefficients = torch.fft.ifft2(torch.fft.fft2(x)[:, :, None] * spectra).real
        return list(coefficients.split(sizes, dim=2))

    def decode(self, levels: list[Tensor]) -> Tensor:
        coefficients = torch.cat(levels, dim=2)
        spectra, weights, _ = self.system(*coefficients.shape[-2:], coefficients.device)
        return torch.fft.ifft2((torch.fft.fft2(coefficients) * spectra).sum(2) / weights).real
