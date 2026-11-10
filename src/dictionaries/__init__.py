"""Dictionaries: representations an explainer can mask instead of pixels.

Each one maps images [B, C, H, W] to a list of levels [B, C, K, H, W] (K coefficients
per pixel and colour, finest level first, the coarse level last) and back:

- `encode(x)` -> levels,
- `decode(levels)` -> images, linear in the coefficients, and decode(encode(x)) == x.

Every level keeps the image size (no decimation), so a mask over the coefficients
can be read as a map per pixel. Colours are processed separately with the same filters.

To add one: write it in a new file here, add it to DICTIONARIES and pick it in a
config, e.g. `explainer: {name: rde, representation: <key>, ...}`.
"""
from torch import nn

from .learnlet import Learnlet
from .pixel import Pixel
from .shearlet import Shearlet
from .starlet import Starlet

DICTIONARIES = {
    "pixel": Pixel,        # the image itself (plain RDE)
    "starlet": Starlet,    # fixed undecimated wavelet: the Learnlet without learned filters
    "learnlet": Learnlet,  # starlet + learned filters (ImageNet weights, or `checkpoint`)
    "shearlet": Shearlet,  # fixed directional frame of ShearletX (pyshearlab filters)
}


def build_dictionary(name: str, **kwargs) -> nn.Module:
    if name not in DICTIONARIES:
        raise ValueError(f"Unknown dictionary {name!r}, choose from {list(DICTIONARIES)}")
    return DICTIONARIES[name](**kwargs)
