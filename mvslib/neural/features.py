"""Shared CNN extraction and an FPN on integer-centered camera grids."""

import torch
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


def _pyramid_encoder(width):
    return (
        nn.Sequential(_conv(3,width),_conv(width,width)),
        nn.Sequential(_conv(width,2*width,5,2),_conv(2*width,2*width),_conv(2*width,2*width)),
        nn.Sequential(_conv(2*width,4*width,5,2),_conv(4*width,4*width),_conv(4*width,4*width)),
    )


@register("feature", "fpn")
class FeaturePyramid(nn.Module):
    def __init__(self, width):
        super().__init__()
        c = 4 * width
        self.level1,self.level2,self.level4 = _pyramid_encoder(width)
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


@register("feature", "ucs_unet")
class UCSFeaturePyramid(nn.Module):
    """U-Net feature path for the uncertainty cascade."""

    def __init__(self,width):
        super().__init__()
        self.level1,self.level2,self.level4 = _pyramid_encoder(width)
        self.channels = {4:4*width,2:2*width,1:width}
        self.out4 = nn.Conv2d(4*width,4*width,1,bias=False)
        self.up2 = nn.ConvTranspose2d(4*width,2*width,3,stride=2,padding=1,output_padding=1,bias=False)
        self.up1 = nn.ConvTranspose2d(2*width,width,3,stride=2,padding=1,output_padding=1,bias=False)
        self.fuse2 = _conv(4*width,2*width)
        self.fuse1 = _conv(2*width,width)
        self.out2 = nn.Conv2d(2*width,2*width,1,bias=False)
        self.out1 = nn.Conv2d(width,width,1,bias=False)

    def forward(self,images):
        fine = self.level1(images)
        middle = self.level2(fine)
        coarse = self.level4(middle)
        up2 = self.up2(coarse)[...,:middle.shape[-2],:middle.shape[-1]]
        middle = self.fuse2(torch.cat((up2,middle),dim=1))
        up1 = self.up1(middle)[...,:fine.shape[-2],:fine.shape[-1]]
        fine = self.fuse1(torch.cat((up1,fine),dim=1))
        return {4:self.out4(coarse),2:self.out2(middle),1:self.out1(fine)}
