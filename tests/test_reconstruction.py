"""Every dictionary must give the tile back: decode(encode(x)) == x on every tile size.

uv run python tests/test_reconstruction.py   (or pytest, if installed)

Explanations over coefficients rely on it: a mask that keeps everything has to give
back the input. Also checks that the untrained Learnlet is seeded and differs from the
trained one.
"""
import torch

from src.dictionaries import DICTIONARIES, build_dictionary

SIZES = (128, 256, 512)  # the model input of grid256, grid512, grid1024 at 0.97 µm/px
TOLERANCE = 1e-4         # max |decode(encode(x)) - x| for RGB in [0, 1], float32


def tile(size: int, seed: int = 0) -> torch.Tensor:
    """A random [2, 3, size, size] batch in [0, 1] with structure at every scale (noise on a smooth gradient)."""
    generator = torch.Generator().manual_seed(seed)
    ramp = torch.linspace(0, 1, size)
    smooth = 0.5 + 0.3 * torch.outer(ramp, ramp.flip(0))
    return (smooth + 0.2 * torch.rand(2, 3, size, size, generator=generator)).clamp(0, 1)


def test_reconstruction():
    for name in DICTIONARIES:
        dictionary = build_dictionary(name).eval()
        for size in SIZES:
            x = tile(size)
            with torch.no_grad():
                levels = dictionary.encode(x)
                error = (dictionary.decode(levels) - x).abs().max().item()
            coefficients = sum(level.shape[2] for level in levels)
            print(f"{name:16s} {size:4d} px: {len(levels)} levels, {coefficients:4d} coefficients per pixel and colour, "
                  f"max error {error:.1e}")
            assert error < TOLERANCE, f"{name} does not reconstruct {size} px tiles: max error {error}"


def test_random_learnlet():
    trained, untrained = build_dictionary("learnlet"), build_dictionary("learnlet_random")
    again, other = build_dictionary("learnlet_random"), build_dictionary("learnlet_random", seed=1)
    assert len(untrained.convs_A) == len(trained.convs_A)  # same architecture, so the same redundancy
    for a, b in zip(untrained.state_dict().items(), trained.state_dict().items()):
        assert a[0] == b[0] and a[1].shape == b[1].shape
    weight = lambda m: m.convs_A[0].weight
    assert torch.equal(weight(untrained), weight(again)), "the same seed must give the same filters"
    assert not torch.equal(weight(untrained), weight(other)), "another seed must give other filters"
    assert not torch.allclose(weight(untrained), weight(trained)), "the filters must not be the trained ones"
    assert torch.allclose(weight(untrained).flatten(1).norm(dim=1), torch.ones(1)), "analysis filters at unit norm"


if __name__ == "__main__":
    for test in (test_reconstruction, test_random_learnlet):
        test()
    print("all passed")
