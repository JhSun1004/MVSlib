"""Source-resolved method descriptions and a CPU reader for existing captures."""

import json
from dataclasses import dataclass
from importlib.resources import files

import numpy as np


def source_mechanisms(method=None):
    """Return source-audited author-path metadata for one method or all methods."""
    resource = files("mvslib").joinpath("source_atlas.json")
    catalog = json.loads(resource.read_text(encoding="utf-8"))
    if catalog["schema_version"] != 1:
        raise ValueError("Unsupported source atlas version")
    methods = catalog["methods"]
    return methods if method is None else methods[method]


@dataclass(frozen=True)
class SourceCapture:
    """Explicit source order for a captured stage, independent of model runtime."""

    axes: str
    source_ids: np.ndarray
    evidence: np.ndarray
    valid: np.ndarray

    def for_source(self, physical_id, *, batch=0):
        """Read one source's values and support mask, without reshaping its axes."""
        slots = np.flatnonzero(self.source_ids[batch] == physical_id)
        if len(slots) != 1:
            raise KeyError(f"Source {physical_id} absent from batch {batch}")
        slot = slots[0]
        return self.evidence[batch, slot], self.valid[batch, slot]


def read_source_capture(path):
    """Validate an NPZ from a pre-aggregation observer.

    For BSCDHW, valid has shape BSDHW. For BSND (sparse evidence), valid
    has shape BSND. Ids are [B,S] physical camera IDs in original slot
    order. This format does not infer validity from evidence magnitude.
    """
    with np.load(path, allow_pickle=False) as capture:
        axes = str(capture["axes"].item())
        ids = capture["source_ids"]
        evidence = capture["evidence"]
        valid = capture["valid"]
    if axes not in ("BSCDHW", "BSND") or evidence.ndim != len(axes) or not all(evidence.shape):
        raise ValueError("Expected a dense BSCDHW or sparse BSND evidence tensor")
    spatial_shape = (*evidence.shape[:2], *evidence.shape[3:]) if axes == "BSCDHW" else evidence.shape
    if ids.shape != evidence.shape[:2] or ids.dtype.kind not in "iu" or (ids < 0).any():
        raise ValueError("Expected nonnegative physical source IDs aligned with the batch/source axes")
    if any(len(set(row)) != len(row) for row in ids):
        raise ValueError("Repeated physical source ID in one reference")
    if valid.shape != spatial_shape or valid.dtype != np.bool_:
        raise ValueError("Expected a boolean support mask with no channel axis")
    if evidence.dtype.kind != "f":
        raise ValueError("Expected real floating-point matching evidence")
    supported = valid[:, :, None] if axes == "BSCDHW" else valid
    if np.any(~np.isfinite(evidence) & supported):
        raise ValueError("Nonfinite evidence at a supported location")
    return SourceCapture(axes, ids, evidence, valid)
