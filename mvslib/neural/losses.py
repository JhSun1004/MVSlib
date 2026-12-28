"""Masked metric-depth supervision."""

import torch
from torch.nn import functional as F


from .registry import register


@register("loss", "masked_depth")
def depth_supervision(batch, prediction, kind="l1", stage_weights=None, beta_m=.01):
    if batch.target is None:
        raise ValueError("Depth supervision requires a camera-Z target")
    gt = batch.target
    valid = gt.isfinite() & (gt > 0)
    if batch.target_valid is not None:
        valid = valid & batch.target_valid
    if batch.pixel_valid is not None:
        valid = valid & batch.pixel_valid[:,0]
    valid = valid & (gt >= batch.bounds[:,0,None,None]) & (gt <= batch.bounds[:,1,None,None])
    stages = prediction.stages
    readouts = [(s.stride,s.depth,s.candidate_valid.any(1)) for s in stages]
    if not readouts:
        readouts = [(1,prediction.depth,prediction.depth > 0)]
    weights = stage_weights if stage_weights is not None else [1] * len(readouts)
    if len(weights) != len(readouts) or any(w <= 0 for w in weights):
        raise ValueError("Expected a positive weight per supervised readout")
    if kind not in {"l1","smooth_l1"} or beta_m <= 0:
        raise ValueError("Invalid depth loss or smooth L1 transition")
    losses = []
    for weight,(stride,depth,support) in zip(weights,readouts):
        mask = valid[:,::stride,::stride] & support
        target = gt[:,::stride,::stride]
        error = torch.where(mask,depth.float(),0) - torch.where(mask,target.float(),0)
        loss = error.abs() if kind == "l1" else F.smooth_l1_loss(
            error,torch.zeros_like(error),reduction="none",beta=beta_m,
        )
        losses.append(weight * loss.sum() / mask.sum().clamp_min(1))
    final_mask = valid & (prediction.depth > 0)
    final_error = torch.where(final_mask,prediction.depth.float(),0) - torch.where(final_mask,gt.float(),0)
    return torch.stack(losses).sum(), final_error.abs().sum(), final_mask.sum()
