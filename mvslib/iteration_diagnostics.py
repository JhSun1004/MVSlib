"""Measure recurrent depth updates on an unchanged physical-reference grid."""

import math

import numpy as np


def depth_update_metrics(previous, current, *, labels=None, tolerance_mm=1.):
    """Compare consecutive camera-Z depth maps in millimetres.

    Missing outputs remain missing. With labels, use one fixed positive,
    finite label population and count correctness gains and losses on it.
    """
    previous, current = np.asarray(previous), np.asarray(current)
    if current.ndim != 2 or previous.shape != current.shape or not current.size:
        raise ValueError("Expected matching nonempty two-dimensional depth maps")
    if not math.isfinite(tolerance_mm) or tolerance_mm <= 0:
        raise ValueError("Expected a positive finite tolerance in millimetres")
    prev_valid = np.isfinite(previous) & (previous > 0)
    curr_valid = np.isfinite(current) & (current > 0)
    both = prev_valid & curr_valid
    changes = np.abs(current[both].astype(np.float64) - previous[both])
    result = dict(pixels=current.size, previous_valid=int(prev_valid.sum()), current_valid=int(curr_valid.sum()),
                  shared_valid=int(both.sum()), became_valid=int((~prev_valid & curr_valid).sum()),
                  became_missing=int((prev_valid & ~curr_valid).sum()), absolute_delta_mm=None)
    if changes.size:
        p50, p95 = np.percentile(changes, (50, 95))
        result["absolute_delta_mm"] = dict(mean=float(changes.mean()), p50=float(p50), p95=float(p95))
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != current.shape:
            raise ValueError("Labels must be on exactly the same raster")
        population = np.isfinite(labels) & (labels > 0)
        before, after = np.zeros(labels.shape, bool), np.zeros(labels.shape, bool)
        for estimate, valid, correct in ((previous, prev_valid, before), (current, curr_valid, after)):
            test = population & valid
            error = np.abs(estimate[test].astype(np.float64) - labels[test])
            correct[test] = error <= tolerance_mm
        result["accuracy_transition"] = dict(
            tolerance_mm=tolerance_mm, label_population=int(population.sum()),
            previously_correct=int(before.sum()), currently_correct=int(after.sum()),
            corrected=int((after & ~before).sum()), original_correct_lost=int((before & ~after).sum()),
        )
    return result
