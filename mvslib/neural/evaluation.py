"""Raw, aligned engineering diagnostics with explicit metric units."""

import numpy as np
from scipy.spatial import cKDTree

from ..scene import UNIT_TO_METRES


def point_metrics(points, reference, *, thresholds_mm=(.5,1,2,4), unit="mm", baseline=None, severe_mm=20.):
    if unit not in UNIT_TO_METRES:
        raise ValueError("Expected cloud units mm, cm or m")
    if not np.isfinite(severe_mm) or severe_mm <= 0:
        raise ValueError("Expected a positive severe-distance threshold in millimetres")
    scale = UNIT_TO_METRES[unit]*1000
    thresholds = tuple(float(t) for t in thresholds_mm)
    if not thresholds or len(set(thresholds)) != len(thresholds) or any(
        not np.isfinite(t) or t <= 0 for t in thresholds
    ):
        raise ValueError("Expected distinct positive finite thresholds in mm")

    def xyz(array):
        array = np.asarray(array,dtype=np.float64)*scale
        if array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
            raise ValueError("Expected nonempty finite aligned N x 3 clouds")
        return array

    pred = xyz(points)
    gt = xyz(reference)
    accuracy = cKDTree(gt).query(pred)[0]
    complete = cKDTree(pred).query(gt)[0]
    base = cKDTree(xyz(baseline)).query(gt)[0] if baseline is not None else None
    rows = []
    for threshold in thresholds:
        now = complete <= threshold
        precision = (accuracy <= threshold).mean().item()
        recall = now.mean().item()
        row = dict(
            threshold_mm=threshold,precision=precision,recall=recall,
            f=2*precision*recall/(precision+recall) if precision+recall else 0.,
        )
        if base is not None:
            old = base <= threshold
            row.update(new=int((now & ~old).sum()),lost=int((old & ~now).sum()),
                       retained=int((now & old).sum()),net=int(now.sum()-old.sum()))
        rows.append(row)
    return dict(
        protocol="engineering_raw_aligned",unit="mm",accuracy_mm=accuracy.mean().item(),
        completeness_mm=complete.mean().item(),overall_mm=(accuracy.mean()+complete.mean()).item()/2,
        prediction_points=len(pred),reference_queries=len(gt),thresholds=rows,
        severe_distance_mm=severe_mm,severe_predicted=int((accuracy>=severe_mm).sum()),
        severe_predicted_fraction=float((accuracy>=severe_mm).mean()),
    )


def depth_metrics(scene, predictions):
    """Score exported depths against explicitly supplied image-grid labels."""
    eligible = predicted = 0
    absolute_error = 0.
    for ref in scene.refs:
        target, label_valid = scene.target(ref)
        target_mm = target[0].numpy()*1000
        mask = label_valid[0].numpy()
        with np.load(predictions/f"{ref:08d}.npz",allow_pickle=False) as maps:
            pred = maps["z_mm"]
        if pred.shape != target_mm.shape or not np.isfinite(pred).all():
            raise ValueError(f"Prediction/label grid mismatch for {ref}")
        both = mask & (pred > 0)
        eligible += int(mask.sum())
        predicted += int(both.sum())
        absolute_error += float(np.abs(pred[both]-target_mm[both]).sum(dtype=np.float64))
    return dict(
        protocol="engineering_aligned_depth",depth_mae_mm=absolute_error/predicted if predicted else None,
        predicted_label_pixels=predicted,label_pixels=eligible,
        label_coverage=predicted/eligible if eligible else None,
    )
