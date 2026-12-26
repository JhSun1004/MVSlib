"""A small trainable residual cost regularizer registered by a trusted launcher."""

import torch
from torch import nn

from mvslib.neural import register
from mvslib.neural.cli import main


@register("regularizer", "tutorial_residual3d")
class ResidualCostRegularizer(nn.Module):
    """Accept a cost volume [B,C,D,H,W] and emit logits [B,D,H,W]."""

    def __init__(self, channels, width, levels):
        super().__init__()
        self.stem = nn.Conv3d(channels,width,3,padding=1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv3d(width,width,3,padding=1),
            nn.LeakyReLU(.1),
            nn.Conv3d(width,width,3,padding=1),
        ) for _ in range(levels))
        self.output = nn.Conv3d(width,1,1)

    def forward(self,volume,valid):
        x = self.stem(torch.where(valid[:,None],volume,0))
        for block in self.blocks:
            x = x + block(x)
        return self.output(x)[:,0]


if __name__ == "__main__":
    main()
