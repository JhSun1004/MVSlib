"""Masked volume normalization and depth readouts."""

import torch

from .registry import register


def masked_probability(logits, valid):
    support = valid.any(1, keepdim=True)
    masked = logits.float().masked_fill(~valid, -torch.inf)
    return torch.where(support, masked, 0).softmax(1) * valid


@register("regression", "soft_argmin")
def soft_argmin(probability, candidates):
    return (probability * candidates).sum(1)


@register("regression", "map")
def map_depth(probability, candidates):
    return candidates.gather(1, probability.argmax(1, keepdim=True)).squeeze(1)


@register("regression", "local_peak")
def local_peak(probability, candidates):
    slots = torch.arange(probability.shape[1], device=probability.device)[None,:,None,None]
    window = (slots - probability.argmax(1, keepdim=True)).abs() <= 1
    p = probability * window
    return soft_argmin(p, candidates) / p.sum(1).clamp_min(1e-12)


@register("confidence", "photometric")
def photometric_confidence(probability):
    """Sum four adjacent probability slots around the floored expected slot."""
    slots = torch.arange(probability.shape[1], device=probability.device)[None,:,None,None]
    center = (probability * slots).sum(1, keepdim=True).floor()
    return (probability * ((slots >= center - 1) & (slots <= center + 2))).sum(1)
