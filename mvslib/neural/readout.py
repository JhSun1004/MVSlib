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


@register("confidence", "peak")
def peak_confidence(probability):
    """Maximum posterior mass. The score is zero without support."""
    return probability.max(1).values


@register("confidence", "entropy")
def entropy_confidence(probability):
    """One minus normalized entropy over the nonzero posterior slots."""
    entropy = -(probability * probability.clamp_min(1e-12).log()).sum(1)
    count = (probability > 0).sum(1)
    max_entropy = count.clamp_min(2).float().log()
    return torch.where(count > 0,(1 - entropy/max_entropy).clamp(0,1),0)


@register("regression", "local_peak_5")
def local_peak_five(probability, candidates):
    """Five-slot posterior expectation centered on the mode."""
    slots = torch.arange(probability.shape[1],device=probability.device)[None,:,None,None]
    weight = probability*((slots - probability.argmax(1,keepdim=True)).abs() <= 2)
    return soft_argmin(weight,candidates) / weight.sum(1).clamp_min(1e-12)
