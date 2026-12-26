"""Differentiable reference-to-source plane sweeping in camera-Z metres."""

import torch
from torch.nn import functional as F


def scale_intrinsics(K, sx, sy, *, offset_x=0.0, offset_y=0.0):
    """Apply x' = sx*x + offset_x and y' = sy*y + offset_y to K."""
    transform = K.new_tensor([[sx,0,offset_x], [0,sy,offset_y], [0,0,1]])
    return transform @ K


def warp(source, candidates, ref_K, src_K, ref_T, src_T, source_valid=None):
    """Return [B,C,D,H,W] samples and [B,D,H,W] projection validity.

    Accepts [B,D] global or [B,D,H,W] per-pixel candidates. Coordinates are
    integer-centered. Bilinear sampling uses zero padding and align_corners=False.
    Unsupported samples are zero. Camera and depth operations run in at least FP32.
    """
    b, c, hs, ws = source.shape
    if candidates.ndim == 2:
        candidates = candidates[:,:,None,None].expand(-1,-1,hs,ws)
    if candidates.ndim != 4 or candidates.shape[0] != b:
        raise ValueError("Expected global or per-pixel depth candidates")
    _, d, h, w = candidates.shape
    dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=source.device.type, enabled=False):
        z = candidates.to(dtype)
        positive = z.isfinite() & (z > 0)
        z = torch.where(positive, z, 0)
        y, x = torch.meshgrid(
            torch.arange(h, device=z.device, dtype=dtype),
            torch.arange(w, device=z.device, dtype=dtype), indexing="ij",
        )
        homogeneous = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1)
        rays = torch.linalg.solve(ref_K.to(dtype), homogeneous.expand(b,-1,-1))
        # Relative rigid transform from the reference camera to the source camera.
        ref_T, src_T = ref_T.to(dtype), src_T.to(dtype)
        R = src_T[:,:3,:3] @ ref_T[:,:3,:3].transpose(-1,-2)
        t = src_T[:,:3,3] - (R @ ref_T[:,:3,3:4]).squeeze(-1)
        xyz = (R @ rays)[:,:,None] * z.flatten(2)[:,None] + t[:,:,None,None]
        projected = torch.einsum("bij,bjdn->bidn", src_K.to(dtype), xyz)
        src_z = xyz[:,2]
        front = src_z > 1e-8
        xy = projected[:,:2] / torch.where(front, src_z, 1)[:,None]
        px, py = xy.unbind(1)
        # Allow round-off at projection boundaries without accepting off-image support.
        edge_eps = 1e-5
        valid = (front & positive.flatten(2) & xy.isfinite().all(1)
                 & (px >= -edge_eps) & (px <= ws-1+edge_eps)
                 & (py >= -edge_eps) & (py <= hs-1+edge_eps))
        grid = torch.stack((
            2 * (px.clamp(0, ws-1) + .5) / ws - 1,
            2 * (py.clamp(0, hs-1) + .5) / hs - 1,
        ), dim=-1)
        grid = torch.where(valid[...,None], grid, 2).reshape(b,d*h,w,2)
        if source_valid is not None:
            support = F.grid_sample(source_valid[:,None].to(dtype), grid, align_corners=False)
            valid = valid & (support.reshape(b,d,h*w) >= 1 - 1e-5)
        sampled = F.grid_sample(source.to(dtype), grid, align_corners=False).reshape(b,c,d,h,w)
        valid = valid.reshape(b,d,h,w)
        return torch.where(valid[:,None], sampled, 0), valid


def resample_map(values, size, source_stride, target_stride):
    """Bilinear map sampling on grids anchored at RGB pixel (0,0)."""
    if values.shape[-2:] == size and source_stride == target_stride:
        return values
    h, w = values.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(size[0], device=values.device, dtype=values.dtype),
        torch.arange(size[1], device=values.device, dtype=values.dtype),
        indexing="ij",
    )
    scale = target_stride / source_stride
    grid = torch.stack((2*(x*scale+.5)/w-1, 2*(y*scale+.5)/h-1), -1)
    return F.grid_sample(
        values[:,None], grid[None].expand(len(values),-1,-1,-1),
        padding_mode="border", align_corners=False,
    )[:,0]
