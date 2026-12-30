"""ResNet-34 encoder with a feature pyramid decoder and one auxiliary head per pyramid level.

Pyramid design: Lin et al., "Feature Pyramid Networks for Object Detection" (CVPR 2017),
with the summed segmentation branches of Kirillov et al., "Panoptic Feature Pyramid
Networks" (CVPR 2019).

Attribute names (``p5``, ``seg_blocks``, ``block``, ``skip_conv``, ...) are the parameter
names stored in the trained checkpoints, so renaming them makes those checkpoints unloadable.
"""

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class StandaloneResNet34Encoder(nn.Module):
    """
    Pure PyTorch 5-stage ResNet-34 encoder with single-channel grayscale input support.
    """
    def __init__(self, in_channels: int = 1, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        base_resnet = models.resnet34(weights=weights)

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained and in_channels == 1:
            with torch.no_grad():
                self.conv1.weight.copy_(base_resnet.conv1.weight.sum(dim=1, keepdim=True))

        self.bn1 = base_resnet.bn1
        self.relu = base_resnet.relu
        self.maxpool = base_resnet.maxpool
        self.layer1 = base_resnet.layer1  # 64
        self.layer2 = base_resnet.layer2  # 128
        self.layer3 = base_resnet.layer3  # 256
        self.layer4 = base_resnet.layer4  # 512
        self.out_channels = [in_channels, 64, 64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c0 = x
        x = self.conv1(x)
        x = self.bn1(x)
        c1 = self.relu(x)
        x = self.maxpool(c1)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c0, c1, c2, c3, c4, c5]


class ConvUnit(nn.Module):
    """3x3 convolution, group norm and ReLU, with optional 2x bilinear upsampling."""

    def __init__(self, in_channels: int, out_channels: int, upsample: bool):
        super().__init__()
        self.upsample = upsample
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=32, num_channels=out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        return x


class LateralMerge(nn.Module):
    """Doubles the coarser pyramid level and adds the projected encoder features."""

    def __init__(self, encoder_channels: int, pyramid_channels: int):
        super().__init__()
        self.skip_conv = nn.Conv2d(encoder_channels, pyramid_channels, kernel_size=1)

    def forward(self, coarser: torch.Tensor, encoder_features: torch.Tensor) -> torch.Tensor:
        return F.interpolate(coarser, scale_factor=2, mode="nearest") + self.skip_conv(encoder_features)


class ScaleBranch(nn.Module):
    """Brings one pyramid level to 1/4 of the input resolution in ``doublings`` steps."""

    def __init__(self, in_channels: int, out_channels: int, doublings: int):
        super().__init__()
        units = max(doublings, 1)
        self.block = nn.Sequential(*(
            ConvUnit(in_channels if i == 0 else out_channels, out_channels, upsample=doublings > 0)
            for i in range(units)
        ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FPNDecoder(nn.Module):
    """Top-down pyramid over encoder stages 2-5, one segmentation branch per level.

    Returns the fused features and the four per-level feature maps, coarsest first.
    """

    def __init__(self, encoder_channels: Sequence[int] = (64, 128, 256, 512),
                 pyramid_channels: int = 256, segmentation_channels: int = 128, dropout: float = 0.2):
        super().__init__()
        c2, c3, c4, c5 = encoder_channels
        self.p5 = nn.Conv2d(c5, pyramid_channels, kernel_size=1)
        self.p4 = LateralMerge(c4, pyramid_channels)
        self.p3 = LateralMerge(c3, pyramid_channels)
        self.p2 = LateralMerge(c2, pyramid_channels)
        self.seg_blocks = nn.ModuleList(
            ScaleBranch(pyramid_channels, segmentation_channels, doublings) for doublings in (3, 2, 1, 0)
        )
        self.dropout = nn.Dropout2d(p=dropout)

    @staticmethod
    def merge(branches: Sequence[torch.Tensor]) -> torch.Tensor:
        return sum(branches)

    def forward(self, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor,
                c5: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        p5 = self.p5(c5)
        p4 = self.p4(p5, c4)
        p3 = self.p3(p4, c3)
        p2 = self.p2(p3, c2)
        branches = [branch(level) for branch, level in zip(self.seg_blocks, (p5, p4, p3, p2))]
        return self.dropout(self.merge(branches)), branches


class SegmentationHead(nn.Sequential):
    """1x1 classifier followed by bilinear upsampling. Outputs logits."""

    def __init__(self, in_channels: int, out_channels: int, upsampling: int = 4):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.UpsamplingBilinear2d(scale_factor=upsampling),
        )


class Net(nn.Module):
    """Segmentation network returning ``(logits, auxiliary_logits)``.

    ``auxiliary_logits`` has one map per pyramid level, coarsest first, in both
    training and evaluation mode. Input height and width must be multiples of 32.
    """

    def __init__(self, in_c: int = 1, out_c: int = 1, encoder_name: str = "resnet34",
                 encoder_weights: Optional[str] = None, pyramid_channels: int = 256,
                 segmentation_channels: int = 128):
        super().__init__()
        if encoder_name != "resnet34":
            raise ValueError(f"only the resnet34 encoder is available, got {encoder_name!r}")
        if encoder_weights not in (None, "imagenet"):
            raise ValueError(f"encoder_weights must be None or 'imagenet', got {encoder_weights!r}")
        self.encoder = StandaloneResNet34Encoder(in_channels=in_c, pretrained=encoder_weights == "imagenet")
        self.decoder = FPNDecoder(self.encoder.out_channels[2:], pyramid_channels, segmentation_channels)
        self.segmentation_head = SegmentationHead(segmentation_channels, out_c)
        self.aux_segmentation_head_list = nn.ModuleList(
            SegmentationHead(segmentation_channels, out_c) for _ in self.decoder.seg_blocks
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fused, branches = self.decoder(*self.encoder(x)[2:])
        auxiliary = [head(branch) for head, branch in zip(self.aux_segmentation_head_list, branches)]
        return self.segmentation_head(fused), auxiliary
