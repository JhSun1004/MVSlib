"""3D convolutional encoder-decoder regularization."""

import torch
from torch import nn
from torch.nn import functional as F

from .registry import register


def _conv3d(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv3d(cin,cout,3,stride,padding=1,bias=False),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
    )


@register("regularizer", "costregnet")
class CostRegNet(nn.Module):
    def __init__(self, channels, width, levels=3):
        super().__init__()
        if type(levels) is not int or levels < 1:
            raise ValueError("CostRegNet requires at least one downsampling level")
        self.stem = _conv3d(channels,width)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for level in range(levels):
            c = width * 2**level
            self.down.append(nn.Sequential(_conv3d(c,2*c,2), _conv3d(2*c,2*c)))
            self.up.append(nn.Sequential(
                nn.ConvTranspose3d(2*c,c,3,2,padding=1,output_padding=1,bias=False),
                nn.BatchNorm3d(c),
                nn.ReLU(inplace=True),
            ))
        self.head = nn.Conv3d(width,1,3,padding=1,bias=False)

    def forward(self, volume, valid):
        volume = torch.where(valid[:,None], volume, 0)
        # Freeze odd-size alignment with high-side padding and an origin-preserving crop.
        d, h, w = volume.shape[-3:]
        factor = 2**len(self.down)
        pad = (0, -w % factor, 0, -h % factor, 0, -d % factor)
        x = self.stem(F.pad(volume,pad))
        skips = []
        for down in self.down:
            skips.append(x)
            x = down(x)
        for up, skip in zip(reversed(self.up), reversed(skips)):
            x = up(x) + skip
        return self.head(x)[:,0,:d,:h,:w]
