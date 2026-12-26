"""Global and pixel-dependent depth proposals."""

import torch
from .geometry import resample_map

from .registry import register


def _axis(lo, hi, count):
    if type(count) is not int or count < 2:
        raise ValueError("At least two candidate slots are required")
    alpha = torch.linspace(0, 1, count, device=lo.device, dtype=lo.dtype)[None,:,None,None]
    return torch.lerp(lo[:,None], hi[:,None], alpha)


@register("hypothesis", "uniform")
def uniform(bounds, count, size, previous=None, interval_ratio=None, stride=1):
    lo, hi = bounds.float()[:,:,None,None].unbind(1)
    return _axis(lo, hi, count).expand(-1,-1,*size)


@register("hypothesis", "inverse")
def inverse(bounds, count, size, previous=None, interval_ratio=None, stride=1):
    lo, hi = bounds.float()[:,:,None,None].unbind(1)
    return _axis(lo.reciprocal(), hi.reciprocal(), count).reciprocal().expand(-1,-1,*size)


def _centered(bounds, count, center, half_width, valid):
    lo, hi = bounds.float()[:,:,None,None].unbind(1)
    width = torch.minimum(2 * half_width, hi - lo)
    start = torch.minimum(torch.maximum(center - width / 2, lo), hi - width)
    end = start + width
    return _axis(torch.where(valid, start, lo), torch.where(valid, end, hi), count)


def _previous_moments(stage, size, stride):
    probability = stage.probability
    depth = (probability * stage.candidates).sum(1)
    variance = (probability * (stage.candidates - depth[:,None]).square()).sum(1)
    mass = resample_map(stage.candidate_valid.any(1).float(), size, stage.stride, stride)
    scale = mass.clamp_min(1e-6)
    center = resample_map(depth, size, stage.stride, stride) / scale
    # Interpolate local uncertainty separately from the mean.
    return center, resample_map(variance, size, stage.stride, stride) / scale, mass > 0


@register("hypothesis", "cascade")
def cascade(bounds, count, size, previous=None, interval_ratio=None, stride=1):
    """A fixed scheduled interval around the previous readout, with detached centers."""
    if previous is None:
        return uniform(bounds, count, size)
    interval, ratio = interval_ratio
    support = resample_map(previous.candidate_valid.any(1).float(), size, previous.stride, stride)
    center = resample_map(previous.depth.detach(), size, previous.stride, stride) / support.clamp_min(1e-6)
    half_width = count * interval[:,None,None] * ratio / 2
    local = _axis(center - half_width, center + half_width, count)
    return torch.where(support[:,None] > 0, local, uniform(bounds, count, size))


@register("hypothesis", "adaptive")
def adaptive(bounds, count, size, previous=None, interval_ratio=None, stride=1):
    """Uncertainty-guided experiment. Use a floor to avoid duplicate slots."""
    if previous is None:
        return uniform(bounds, count, size)
    center, variance, valid = _previous_moments(previous, size, stride)
    min_width = (bounds[:,1] - bounds[:,0])[:,None,None] / 100
    half_width = torch.maximum(2 * variance.clamp_min(1e-12).sqrt(), min_width)
    return _centered(bounds, count, center, half_width, valid)


@register("hypothesis", "ucs_uncertainty")
def ucs_uncertainty(bounds,count,size,previous=None,interval_ratio=None,stride=1):
    """Detached posterior mean ± 1.5 standard deviations for the native UCS graph."""
    if previous is None:
        return uniform(bounds,count,size)
    probability = previous.probability.detach()
    depths = previous.candidates.detach()
    center = previous.depth.detach()
    deviation = (probability*(depths-center[:,None]).square()).sum(1).sqrt()
    s = previous.stride
    mass = resample_map(previous.candidate_valid.any(1).float(),size,s,stride)
    valid = mass > 0
    support = mass.clamp_min(1e-6)
    center = resample_map(center,size,s,stride) / support
    width = 1.5 * resample_map(deviation,size,s,stride) / support
    # A saturated posterior still needs distinct, positive candidate slots.
    width = torch.maximum(width,center.abs().clamp_min(.01)*1e-5)
    lower = torch.maximum(center-width,center.new_tensor(1e-6))
    axis = _axis(lower,center+width,count)
    return torch.where(valid[:,None],axis,uniform(bounds,count,size))
