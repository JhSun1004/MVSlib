"""Explicitly calibrated sparse matching evidence and candidate ranking."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class RankedCandidates:
    """Ranked scores and camera-Z depths. Missing ranks use index -1 and zero payloads."""

    index: Tensor
    score: Tensor
    depth_m: Tensor
    valid: Tensor


def rank_candidates(scores: Tensor, depth_m: Tensor, valid: Tensor, *, count: int = 2) -> RankedCandidates:
    """Rank along dim 1, highest first, keeping original slot order on ties."""
    if (scores.ndim < 2 or scores.shape != depth_m.shape or scores.shape != valid.shape
            or not scores.is_floating_point() or not depth_m.is_floating_point()
            or valid.dtype != torch.bool or scores.device != depth_m.device
            or scores.device != valid.device or type(count) is not int
            or not 1 <= count <= scores.shape[1]):
        raise ValueError("Expected matching [B,D,...] scores, depths and Boolean validity")
    usable = valid & scores.isfinite() & depth_m.isfinite() & (depth_m > 0)
    order = torch.argsort(scores.masked_fill(~usable, -torch.inf), dim=1, descending=True, stable=True)
    index = order.narrow(1, 0, count)
    kept = usable.gather(1, index)
    return RankedCandidates(
        index.masked_fill(~kept, -1),
        scores.gather(1, index).masked_fill(~kept, 0),
        depth_m.gather(1, index).masked_fill(~kept, 0),
        kept,
    )


@dataclass(frozen=True)
class SparseMatches:
    """Source-specific matches from an external matcher such as RoMa.

    Source IDs [B,S] follow the supplied source cameras. Reference and source
    coordinates [B,S,N,2] are xy in integer-centered pixels on those cameras'
    calibrated image grids. Confidence and validity are [B,S,N]. Convert
    resized or normalized matcher coordinates to this grid before calling.
    """

    source_ids: Tensor
    ref_xy: Tensor
    src_xy: Tensor
    confidence: Tensor
    valid: Tensor


@dataclass(frozen=True)
class SparseMatchEvidence:
    """Independent [B,S,N,D] evidence, preserving physical source IDs."""

    source_ids: Tensor
    residual_px: Tensor
    confidence: Tensor
    valid: Tensor


def sparse_match_evidence(
    matches: SparseMatches, depth_m: Tensor, candidate_valid: Tensor,
    K: Tensor, world_to_camera: Tensor, view_ids: Tensor,
) -> SparseMatchEvidence:
    """Measure source reprojection distance for sparse matches and depth slots.

    Cameras are [B,1+S,3,3] and [B,1+S,4,4], with the reference first.
    Candidates are [B,S,N,D] reference camera-Z metres. Source positions
    outside the camera image must be masked by the caller. No interpolation,
    confidence activation, score fusion or implicit camera resizing is used.
    """
    if depth_m.ndim != 4 or any(n == 0 for n in depth_m.shape):
        raise ValueError("Expected nonempty [B,S,N,D] camera-Z candidates")
    b, s, n, _ = depth_m.shape
    shapes = (
        (matches.source_ids, (b, s)), (matches.ref_xy, (b, s, n, 2)),
        (matches.src_xy, (b, s, n, 2)), (matches.confidence, (b, s, n)),
        (matches.valid, (b, s, n)), (candidate_valid, depth_m.shape),
        (K, (b, s + 1, 3, 3)), (world_to_camera, (b, s + 1, 4, 4)),
        (view_ids, (b, s + 1)),
    )
    if (any(t.shape != shape or t.device != depth_m.device for t, shape in shapes)
            or matches.valid.dtype != torch.bool or candidate_valid.dtype != torch.bool
            or matches.source_ids.dtype != torch.long or view_ids.dtype != torch.long
            or not torch.equal(matches.source_ids, view_ids[:, 1:])
            or not all(x.is_floating_point() for x in (matches.ref_xy, matches.src_xy,
                        matches.confidence, depth_m, K, world_to_camera))):
        raise ValueError("Sparse coordinates, masks and calibrated source slots must agree")
    valid_match = matches.valid
    finite_match = (matches.ref_xy.isfinite().all(-1) & matches.src_xy.isfinite().all(-1)
                    & matches.confidence.isfinite() & (matches.confidence >= 0)
                    & (matches.confidence <= 1))
    if (valid_match & ~finite_match).any():
        raise ValueError("Valid matches require finite coordinates and confidence in [0,1]")
    dtype = torch.float64 if depth_m.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=depth_m.device.type, enabled=False):
        z_valid = candidate_valid & depth_m.isfinite() & (depth_m > 0)
        z = torch.where(z_valid, depth_m, 0).to(dtype)
        uv = torch.where(valid_match[..., None], matches.ref_xy, 0).to(dtype)
        target = torch.where(valid_match[..., None], matches.src_xy, 0).to(dtype)
        homogeneous = torch.cat((uv, torch.ones_like(uv[..., :1])), -1)
        k = K.to(dtype)
        rays = torch.linalg.solve(k[:, :1], homogeneous.transpose(-1, -2))
        pose = world_to_camera.to(dtype)
        ref, src = pose[:, :1], pose[:, 1:]
        rotation = src[..., :3, :3] @ ref[..., :3, :3].transpose(-1, -2)
        translation = src[..., :3, 3:4] - rotation @ ref[..., :3, 3:4]
        xyz = (rotation @ rays).transpose(-1, -2)[..., None, :] * z[..., None]
        xyz = xyz + translation.squeeze(-1)[:, :, None, None, :]
        front = xyz[..., 2] > 1e-8
        image = (k[:, 1:, None, None] @ xyz[..., None]).squeeze(-1)
        projected = image[..., :2] / torch.where(front, xyz[..., 2], 1)[..., None]
        valid = valid_match[..., None] & z_valid & front & projected.isfinite().all(-1)
        delta = torch.where(valid[..., None], projected - target[..., None, :], 0)
        residual = torch.linalg.vector_norm(delta, dim=-1)
        confidence = torch.where(valid, matches.confidence.to(dtype)[..., None], 0)
    return SparseMatchEvidence(matches.source_ids, residual, confidence, valid)
