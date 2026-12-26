"""Tensor contracts with an explicit reference slot and ordered source slots."""

from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor


@dataclass(frozen=True)
class MVSBatch:
    """RGB [B,V,3,H,W], K [B,V,3,3], world_to_camera [B,V,4,4], bounds [B,2].

    RGB is in [0,1]. Camera translations, bounds and optional target use metres.
    view_ids [B,V] are physical identifiers. Slot 0 is the reference.
    view_valid [B,V] marks padding. pixel_valid [B,V,H,W] marks usable pixels.
    target [B,H,W] and target_valid [B,H,W] are only consumed by the loss.
    """

    rgb: Tensor
    K: Tensor
    world_to_camera: Tensor
    bounds: Tensor
    view_ids: Tensor
    view_valid: Tensor
    pixel_valid: Tensor | None = None
    target: Tensor | None = None
    target_valid: Tensor | None = None

    def validate(self):
        if self.rgb.ndim != 5:
            raise ValueError("Expected RGB with shape [B,V,3,H,W]")
        b, v, c, h, w = self.rgb.shape
        if min(b, h, w) < 1 or v < 2 or c != 3:
            raise ValueError("Expected RGB reference and at least one source slot")
        if (self.K.shape != (b,v,3,3) or self.world_to_camera.shape != (b,v,4,4)
                or self.bounds.shape != (b,2) or self.view_ids.shape != (b,v)
                or self.view_valid.shape != (b,v)):
            raise ValueError("Camera, view or depth-bound shape mismatch")
        if self.view_ids.dtype != torch.long or self.view_valid.dtype != torch.bool:
            raise ValueError("View IDs must be int64 and view validity boolean")
        if not self.view_valid[:,0].all() or not self.view_valid[:,1:].any(dim=1).all():
            raise ValueError("Each reference needs at least one valid source")
        equal = self.view_ids[:,:,None] == self.view_ids[:,None,:]
        active = self.view_valid[:,:,None] & self.view_valid[:,None,:]
        if (equal & active).triu(1).any() or (self.view_ids[self.view_valid] < 0).any():
            raise ValueError("Active physical view IDs must be distinct and nonnegative")
        if not (torch.isfinite(self.bounds).all()
                and (self.bounds[:,0] > 0).all()
                and (self.bounds[:,1] > self.bounds[:,0]).all()):
            raise ValueError("Expected finite positive ascending depth bounds")
        if self.pixel_valid is not None and (
            self.pixel_valid.shape != (b,v,h,w) or self.pixel_valid.dtype != torch.bool
        ):
            raise ValueError("Pixel validity must be boolean [B,V,H,W]")
        if self.target is not None and self.target.shape != (b,h,w):
            raise ValueError("Target must have shape [B,H,W]")
        if self.target_valid is not None and (
            self.target is None or self.target_valid.shape != (b,h,w)
            or self.target_valid.dtype != torch.bool
        ):
            raise ValueError("Target validity needs a target and boolean [B,H,W]")

    def to(self, device):
        return replace(self, **{
            f.name: value.to(device) for f in fields(self)
            if isinstance(value := getattr(self, f.name), Tensor)
        })


@dataclass(frozen=True)
class StagePrediction:
    """Higher logits favor depth. Candidate slots are ascending along dim 1.

    candidates [B,D,h,w], candidate_valid [B,D,h,w], logits and probability
    [B,D,h,w], depth and confidence [B,h,w], intrinsics [B,V,3,3].
    view_support [B,V-1,D,h,w] follows the original source slot order.
    proposal_valid records validity before matching. Optional evidence has
    shape [B,V-1,C_or_G,D,h,w], with unsupported entries set to zero.
    Retained features follow [B,V,C,h,w]; pre_regularization is [B,C_or_G,D,h,w].
    """

    stride: int
    intrinsics: Tensor
    candidates: Tensor
    candidate_valid: Tensor
    view_support: Tensor
    logits: Tensor
    probability: Tensor
    depth: Tensor
    confidence: Tensor
    proposal_valid: Tensor
    evidence: Tensor | None = None
    features: Tensor | None = None
    pre_regularization: Tensor | None = None


@dataclass(frozen=True)
class Prediction:
    """Final image-grid depth/confidence [B,H,W] and optional stage diagnostics."""

    depth: Tensor
    confidence: Tensor
    stages: tuple[StagePrediction, ...] = ()


def collate_mvs(samples):
    """Collate singleton reference batches with variable view counts for DataLoader/DDP."""
    if not samples:
        raise ValueError("Expected at least one reference sample")
    height,width = samples[0].rgb.shape[-2:]
    max_views = max(x.rgb.shape[1] for x in samples)
    prepared = []
    for x in samples:
        x.validate()
        if x.rgb.shape[0] != 1 or x.rgb.shape[-2:] != (height,width):
            raise ValueError("Collate requires singleton batches on a common RGB grid")
        if (x.target is None) != (samples[0].target is None):
            raise ValueError("Use distinct labeled and inference batches")
        pad = max_views-x.rgb.shape[1]

        def views(array,value=0):
            return torch.cat((array,array.new_full((1,pad,*array.shape[2:]),value)),dim=1)

        pixels = x.pixel_valid
        if pixels is None:
            pixels = x.view_valid[:,:,None,None].expand(-1,-1,height,width)
        target_valid = x.target_valid
        if target_valid is None and x.target is not None:
            target_valid = x.target.isfinite() & (x.target > 0)
        prepared.append(MVSBatch(
            views(x.rgb),views(x.K),views(x.world_to_camera),x.bounds,
            views(x.view_ids,-1),views(x.view_valid,False),views(pixels,False),
            x.target,target_valid,
        ))
    return MVSBatch(**{
        f.name: torch.cat([getattr(x,f.name) for x in prepared],dim=0)
        if getattr(prepared[0],f.name) is not None else None
        for f in fields(MVSBatch)
    })
