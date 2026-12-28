"""Per-source evidence and reduction for plane-sweep cost volumes."""

import torch

from .registry import register


def _groups(channels, groups):
    if type(groups) is not int or groups < 1 or channels % groups:
        raise ValueError("Feature channels must be divisible by positive correlation groups")
    return groups


@register("matching", "identity", contract=("warped_features", lambda channels, groups: channels))
def identity(reference, warped, groups=1):
    return warped


@register("matching", "groupwise_correlation", contract=("groupwise_similarity", _groups))
def groupwise_correlation(reference, warped, groups):
    """reference [B,C,D,H,W], warped [B,S,C,D,H,W] -> [B,S,G,D,H,W]."""
    b, s, c, d, h, w = warped.shape
    _groups(c, groups)
    return (reference[:,None] * warped).reshape(b,s,groups,c//groups,d,h,w).mean(3)


@register("aggregation", "variance", contract=("warped_features", lambda channels, feature_channels: feature_channels))
def variance(reference, evidence, valid, active_views):
    """Population variance, including the reference, across valid views."""
    mask = valid[:,:,None]
    reference = reference.float()
    evidence = torch.where(mask, evidence.float(), 0)
    count = 1 + mask.sum(1)
    mean = (reference + evidence.sum(1)) / count
    centered = torch.where(mask, evidence - mean[:,None], 0)
    return ((reference - mean).square() + centered.square().sum(1)) / count


@register("aggregation", "weighted", contract=("groupwise_similarity", lambda channels, feature_channels: channels))
def weighted(reference, evidence, valid, active_views):
    """Similarity-weighted correlation with masked source softmax."""
    evidence = torch.where(valid[:,:,None], evidence.float(), 0)
    scores = evidence.mean(2).masked_fill(~valid, -torch.inf)
    supported = valid.any(1, keepdim=True)
    weights = torch.where(supported, scores, 0).softmax(1) * valid
    return (weights[:,:,None] * evidence).sum(1)
