from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from .base import IMAGENET_MEAN, IMAGENET_STD, Classifier


class ResNet50(Classifier):
    """torchvision ResNet-50 (He et al., 2016) with the original ImageNet weights.

    torchvision's version, because LRP canonizers (e.g. zennit's ResNetCanonizer) and
    Grad-CAM examples target it. Grad-CAM hooks layer4 (stride 32): an 8 x 8 grid of
    31 µm cells on a 256 px tile at 0.97 µm/px.
    """

    def __init__(self, num_classes: int = 4, pretrained: bool = True, freeze: bool = False):
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        backbone.fc = nn.Identity()
        super().__init__(backbone, 2048, num_classes, IMAGENET_MEAN, IMAGENET_STD, freeze)

    @property
    def cam_layer(self) -> nn.Module:
        return self.backbone.layer4
