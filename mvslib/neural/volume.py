"""Cost-volume projection interface on a calibrated native feature grid."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .geometry import warp
from .registry import register


@dataclass(frozen=True)
class VolumeInput:
    """B,V,C,h,w features and B,D,h,w positive camera-Z hypotheses in metres.

    Intrinsics are feature-grid pixels, poses are world-to-camera with metre
    translations, slot zero is the reference, and pixel/view/candidate masks
    are Boolean. A builder preserves feature channels and source slot order.
    """

    features: Tensor
    candidates: Tensor
    intrinsics: Tensor
    world_to_camera: Tensor
    view_valid: Tensor
    proposal_valid: Tensor
    pixel_valid: Tensor | None


@dataclass(frozen=True)
class WarpedVolume:
    sources: Tensor  # [B,V-1,C,D,h,w]
    support: Tensor  # [B,V-1,D,h,w]


@register("volume", "plane_sweep")
def plane_sweep(request):
    values, support = [], []
    pixels = request.pixel_valid
    for j in range(1, request.features.shape[1]):
        sample, valid = warp(
            request.features[:, j], request.candidates,
            request.intrinsics[:, 0], request.intrinsics[:, j],
            request.world_to_camera[:, 0], request.world_to_camera[:, j],
            None if pixels is None else pixels[:, j],
        )
        values.append(sample)
        support.append(valid)
    return WarpedVolume(torch.stack(values, 1), torch.stack(support, 1))
