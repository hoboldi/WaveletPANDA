import math

import timm
import torch.nn.functional as F
from timm.layers import SwiGLUPacked
from torch import Tensor, nn

from .base import IMAGENET_MEAN, IMAGENET_STD, Classifier

# UNI2-h architecture, from its model card (huggingface.co/MahmoodLab/UNI2-h).
UNI2H = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
             mlp_ratio=2.66667 * 2, mlp_layer=SwiGLUPacked, act_layer=nn.SiLU, reg_tokens=8,
             no_embed_class=True)


class ViT(Classifier):
    """A timm ViT classifying its class token.

    Any input size works: timm pads the right and bottom edges to a multiple of the
    patch size (with the mean colour, as it pads after normalisation) and resizes the
    position embeddings. Nothing is resized, so µm/px stays the same.
    """

    def __init__(self, backbone: nn.Module, num_classes: int, mean, std, freeze: bool):
        super().__init__(backbone, backbone.num_features, num_classes, mean, std, freeze)
        self.patch_size = backbone.patch_embed.patch_size[0]

    @property
    def cam_layer(self) -> nn.Module:
        # The last block's input: its patch tokens still reach the class token through
        # attention. The patch tokens of the block's output never reach the head.
        return self.backbone.blocks[-1].norm1

    def to_grid(self, activation: Tensor, size) -> Tensor:
        """Tokens [B, N, C] -> [B, C, h, w], dropping the class and register tokens."""
        h, w = (math.ceil(s / self.patch_size) for s in size)
        patches = activation[:, self.backbone.num_prefix_tokens:]
        return patches.transpose(1, 2).reshape(len(patches), -1, h, w)

    def to_pixels(self, grid: Tensor, size) -> Tensor:
        """One token per patch_size x patch_size pixels; the padded edge is cut off."""
        pixels = F.interpolate(grid[:, None], scale_factor=self.patch_size, mode="bilinear", align_corners=False)
        return pixels[:, 0, :size[0], :size[1]]


def vit_b16(num_classes: int = 4, pretrained: bool = True, freeze: bool = False, **arch) -> ViT:
    """ViT-B/16 pretrained on ImageNet-21k and fine-tuned on ImageNet-1k (AugReg, Steiner et al., 2022).

    `arch` overrides the architecture (e.g. depth) for small test versions.
    """
    backbone = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=pretrained,
                                 num_classes=0, dynamic_img_size=True, dynamic_img_pad=True, **arch)
    return ViT(backbone, num_classes, backbone.pretrained_cfg["mean"], backbone.pretrained_cfg["std"], freeze)


def uni2h(num_classes: int = 4, pretrained: bool = True, freeze: bool = True, **arch) -> ViT:
    """UNI2-h (Mahmood Lab): ViT-H/14 with 8 register tokens, self-supervised (DINOv2 recipe)
    on H&E and IHC slides. Frozen by default, so only the head is trained.

    Gated: request access on Hugging Face and log in (`hf auth login`). With
    pretrained=False it builds the same architecture offline (`arch` can shrink it).
    """
    name = "hf-hub:MahmoodLab/UNI2-h" if pretrained else "vit_giant_patch14_224"
    backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, dynamic_img_size=True,
                                 dynamic_img_pad=True, **{**UNI2H, **arch})
    return ViT(backbone, num_classes, IMAGENET_MEAN, IMAGENET_STD, freeze)
