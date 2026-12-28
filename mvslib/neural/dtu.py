"""Deterministic DTU point-cloud protocol using independent laser reference assets."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from ..benchmark import digest,read_cloud


@dataclass(frozen=True)
class DTUReference:
    laser: np.ndarray
    observed: np.ndarray
    bounds_mm: np.ndarray
    resolution_mm: np.ndarray
    plane: np.ndarray
    sha256: dict

    @classmethod
    def read(cls, reference,observations,ground_plane):
        reference,observations,ground_plane=map(Path,(reference,observations,ground_plane))
        mat=loadmat(observations)
        return cls(
            _xyz(read_cloud(reference)),mat["ObsMask"].astype(bool),
            np.asarray(mat["BB"],dtype=np.float32),np.asarray(mat["Res"]).reshape(-1),
            np.asarray(loadmat(ground_plane)["P"]).reshape(-1),
            dict(laser=digest(reference),observation=digest(observations),plane=digest(ground_plane)),
        )

    def validate(self):
        if (self.observed.ndim!=3 or self.bounds_mm.shape!=(2,3) or self.plane.shape!=(4,)
                or self.resolution_mm.shape not in {(1,),(3,)}
                or not all(np.isfinite(v).all() for v in (self.bounds_mm,self.resolution_mm,self.plane))
                or not (self.resolution_mm>0).all() or not (self.bounds_mm[1]>self.bounds_mm[0]).all()
                or not np.any(self.plane[:3])):
            raise ValueError("Invalid DTU observation grid, world bounds or ground plane")


def _xyz(points):
    points=np.asarray(points,dtype=np.float64)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected nonempty finite XYZ point cloud in DTU millimetres")
    return points


def _radius_thin(points,radius,seed):
    """Greedy Euclidean radius suppression, with a fixed permutation for auditing."""
    if radius==0:
        return points
    order=np.random.default_rng(seed).permutation(len(points))
    data=points[order]
    tree=cKDTree(data)
    removed=np.zeros(len(data),dtype=bool)
    for i,point in enumerate(data):
        if not removed[i]:
            removed[tree.query_ball_point(point,radius)]=True
            removed[i]=False
    return data[~removed]


def _distances(points,reference,radius,patch,seed,workers):
    down=_radius_thin(_xyz(points),radius,seed)
    lo,hi=reference.bounds_mm
    inbound=down[((down>=lo-patch)&(down<hi+2*patch)).all(axis=1)]
    voxel=np.rint((inbound-lo)/reference.resolution_mm).astype(np.int64)
    inside=((voxel>=0)&(voxel<reference.observed.shape)).all(axis=1)
    obs=inbound[inside]
    obs=obs[reference.observed[tuple(voxel[inside].T)]]
    laser=_xyz(reference.laser)
    target=laser[(laser@reference.plane[:3]+reference.plane[3])>0]
    if not len(obs) or not len(target):
        raise ValueError("Empty prediction observation population or above-plane laser reference")
    accuracy=cKDTree(laser).query(obs,workers=workers)[0]
    completeness=cKDTree(inbound).query(target,workers=workers)[0]
    return accuracy,completeness,len(down),len(inbound)


def score_dtu_points(
    points,reference,*,baseline=None,thresholds_mm=(.5,1,2,4),radius_mm=.2,patch_mm=60.,
    max_mm=20.,seed=2020,workers=1,
):
    """Score point clouds in the calibrated DTU world using its observed populations.

    This deterministic Python protocol is suitable for authorized TRAIN comparisons.
    Mean accuracy/completeness use the strict maximum-distance cutoff. P/R/F retain
    the eligible denominators and count reference-row coverage using one laser query set.
    """
    reference.validate()
    thresholds=tuple(float(t) for t in thresholds_mm)
    if (not thresholds or min(thresholds)<=0 or len(thresholds)!=len(set(thresholds))
            or not np.isfinite([*thresholds,radius_mm,patch_mm,max_mm]).all()
            or min(radius_mm,patch_mm)<0 or max_mm<=0 or not (workers==-1 or workers>=1)):
        raise ValueError("Invalid DTU sampling, threshold or worker parameters")
    start=perf_counter()
    distances=_distances(points,reference,radius_mm,patch_mm,seed,workers)
    previous=None
    if baseline is not None:
        previous=distances[1] if baseline is points else _distances(
            baseline,reference,radius_mm,patch_mm,seed,workers,
        )[1]
    return _summarize(points,reference,distances,previous,thresholds,radius_mm,patch_mm,max_mm,seed,start)


class DTUComparison:
    """Score successive clouds with one fixed cached baseline query result."""

    def __init__(self, baseline, reference, *, workers=1):
        reference.validate()
        if workers != -1 and workers < 1:
            raise ValueError("Expected positive workers or -1")
        self.reference=reference
        self.baseline=baseline
        self.workers=workers
        started=perf_counter()
        self.distances=_distances(baseline,reference,.2,60.,2020,workers)
        self.baseline_score=self._report(baseline,self.distances,started)

    def _report(self, points, distances, started):
        return _summarize(points,self.reference,distances,self.distances[1],(.5,1,2,4),.2,60.,20.,2020,started)

    def score(self, points):
        if points is self.baseline:
            return self.baseline_score
        started=perf_counter()
        distances=_distances(points,self.reference,.2,60.,2020,self.workers)
        return self._report(points,distances,started)


def _summarize(points,reference,distances,previous,thresholds,radius_mm,patch_mm,max_mm,seed,start):
    acc,comp,n_down,n_in=distances
    mean_a=acc[acc<max_mm]
    mean_c=comp[comp<max_mm]
    a=float(mean_a.mean()) if len(mean_a) else None
    c=float(mean_c.mean()) if len(mean_c) else None
    rows=[]
    for limit in thresholds:
        covered=comp<=limit
        precision=float((acc<=limit).mean())
        recall=float(covered.mean())
        row=dict(threshold_mm=limit,precision=precision,recall=recall,
                 f=2*precision*recall/(precision+recall) if precision+recall else 0.)
        if previous is not None:
            before=previous<=limit
            row.update(new=int((covered&~before).sum()),lost=int((before&~covered).sum()),
                       retained=int((before&covered).sum()),net=int(covered.sum()-before.sum()))
        rows.append(row)
    return dict(
        protocol="dtu_pointcloud_seeded_python_v1",unit="mm",reference_sha256=reference.sha256,
        prediction_points=len(points),sampled_points=n_down,in_bounds_points=n_in,
        accuracy_population=len(acc),completeness_population=len(comp),
        accuracy_trimmed_population=len(mean_a),completeness_trimmed_population=len(mean_c),
        accuracy_mm=a,completeness_mm=c,overall_mm=(a+c)/2 if a is not None and c is not None else None,
        accuracy_p95_mm=float(np.percentile(acc,95)),completeness_p95_mm=float(np.percentile(comp,95)),
        severe_distance_mm=max_mm,severe_predicted=int((acc>=max_mm).sum()),
        severe_predicted_fraction=float((acc>=max_mm).mean()),
        radius_mm=radius_mm,patch_mm=patch_mm,strict_mean_cutoff_mm=max_mm,seed=seed,
        thresholds=rows,seconds=perf_counter()-start,
    )
