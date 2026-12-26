"""Shared CNN extraction and an FPN on integer-centered camera grids."""

from torch import nn
from torch.nn import functional as F

from .registry import register


def _conv(in_channels, out_channels, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, kernel//2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


@register("feature", "mvs_cnn")
class MVSFeatures(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            _conv(3,width), _conv(width,width),
            _conv(width,2*width,5,2), _conv(2*width,2*width), _conv(2*width,2*width),
            _conv(2*width,4*width,5,2), _conv(4*width,4*width),
            nn.Conv2d(4*width,4*width,3,padding=1,bias=False),
        )
        self.channels = {4: 4 * width}

    def forward(self, images):
        return {4: self.layers(images)}


@register("feature", "fpn")
class FeaturePyramid(nn.Module):
    def __init__(self, width):
        super().__init__()
        c = 4 * width
        self.level1 = nn.Sequential(_conv(3,width), _conv(width,width))
        self.level2 = nn.Sequential(_conv(width,2*width,5,2), _conv(2*width,2*width), _conv(2*width,2*width))
        self.level4 = nn.Sequential(_conv(2*width,c,5,2), _conv(c,c), _conv(c,c))
        self.lateral2 = nn.Conv2d(2*width,c,1)
        self.lateral1 = nn.Conv2d(width,c,1)
        self.out4 = nn.Conv2d(c,c,1,bias=False)
        self.out2 = nn.Conv2d(c,2*width,3,padding=1,bias=False)
        self.out1 = nn.Conv2d(c,width,3,padding=1,bias=False)
        self.channels = {4: c, 2: 2*width, 1: width}

    def forward(self, images):
        fine = self.level1(images)
        middle = self.level2(fine)
        coarse = self.level4(middle)
        pyramid2 = F.interpolate(coarse, scale_factor=2, mode="nearest")
        pyramid2 = pyramid2[..., :middle.shape[-2], :middle.shape[-1]] + self.lateral2(middle)
        pyramid1 = F.interpolate(pyramid2, scale_factor=2, mode="nearest")
        pyramid1 = pyramid1[..., :fine.shape[-2], :fine.shape[-1]] + self.lateral1(fine)
        return {4: self.out4(coarse), 2: self.out2(pyramid2), 1: self.out1(pyramid1)}
