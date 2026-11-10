from torch import Tensor, nn


class Pixel(nn.Module):
    """The identity: one level with one coefficient per pixel and colour."""

    def encode(self, x: Tensor) -> list[Tensor]:
        return [x[:, :, None]]

    def decode(self, levels: list[Tensor]) -> Tensor:
        return levels[0][:, :, 0]
