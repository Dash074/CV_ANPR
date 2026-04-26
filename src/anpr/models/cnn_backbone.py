"""CNN feature extractor using pretrained ImageNet backbones."""

from __future__ import annotations

import torch
from torch import nn


class CNNBackbone(nn.Module):
    """Spatial feature extractor built on a standard classification network.

    Strips the classification head and projects features down to
    *out_dim* channels via a 1×1 convolution followed by batch norm.

    Supports ``"resnet18"`` (default) and ``"efficientnet_b0"``.
    Optionally freezes the first *freeze_layers* layer groups to
    preserve pretrained representations during early training.
    """

    def __init__(
        self,
        out_dim: int = 256,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_layers: int = 2,
    ) -> None:
        super().__init__()

        if backbone == "efficientnet_b0":
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

            weight_spec = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            network = efficientnet_b0(weights=weight_spec)
            # Keep only the convolutional feature blocks → (B, 1280, H, W)
            self.features = network.features
            self.channel_proj = nn.Conv2d(1280, out_dim, kernel_size=1)
        else:
            from torchvision.models import resnet18, ResNet18_Weights

            weight_spec = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            network = resnet18(weights=weight_spec)
            # Remove AvgPool and FC layers → (B, 512, H, W)
            self.features = nn.Sequential(*list(network.children())[:-2])
            self.channel_proj = nn.Conv2d(512, out_dim, kernel_size=1)

            # Freeze early layers to protect low-level features
            child_layers = list(self.features.children())
            for layer_group in child_layers[:freeze_layers]:
                for p in layer_group.parameters():
                    p.requires_grad = False

        self.norm = nn.BatchNorm2d(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial features from the input image batch."""
        h = self.features(x)
        h = self.norm(self.channel_proj(h))
        return h
