"""Offline diagnostics for aligned point sets. All thresholds in mm."""
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from dataclasses import asdict,replace
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.spatial import cKDTree
from .core import Config, predict, resolve, volume
from .scene import load_scene
from . import __version__


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()


def save_json(path,d):
    path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def load_config(path):
    return Config(**json.loads(Path(path).read_text())) if path else Config()


def write_ply(path,xyz,colors):
    if not len(xyz):
        raise ValueError('No point survived fusion. Check units, scene and thresholds.')
    a=np.empty(len(xyz),dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
    a['xyz']=xyz
    a['rgb']=np.rint(np.clip(colors,0,1)*255)
    with Path(path).open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(xyz)+
                 'property float x\nproperty float y\nproperty float z\nproperty uchar red\n'
                 'property uchar green\nproperty uchar blue\nend_header\n').encode())
        a.tofile(f)


def read_cloud(path, *, colors=False):
    p=Path(path)
    if p.suffix=='.npy':
        if colors:
            raise ValueError('RGB comparison requires a colored PLY')
        return np.load(p,allow_pickle=False)
    types=dict(char='i1',uchar='u1',short='i2',ushort='u2',int='i4',uint='u4',float='f4',double='f8')
    types.update(dict(int8='i1',uint8='u1',int16='i2',uint16='u2',
                      int32='i4',uint32='u4',float32='f4',float64='f8'))
    with p.open('rb') as f:
        if f.readline().strip()!=b'ply':
            raise ValueError('Expected PLY or NPY')
        props=[]; n=None; fmt=None; vertex=False
        for _ in range(1024):
            tok=f.readline().decode('ascii').split()
            if not tok: raise ValueError('Invalid PLY header')
            if tok[0]=='format':fmt=tok[1]
            if tok[0]=='element':
                vertex=tok[1]=='vertex'
                if n is None and not vertex:raise ValueError("Vertex must come first")
                if vertex:n=int(tok[2])
            if vertex and tok[0]=='property':props.append((tok[2],types[tok[1]]))
            if tok[0]=='end_header': break
        else: raise ValueError('Missing end_header')
        if not n or n<0:raise ValueError('Empty PLY')
        if fmt in {'binary_little_endian','binary_big_endian'}:
            dtype=np.dtype(props).newbyteorder('<' if fmt=='binary_little_endian' else '>')
            if n*dtype.itemsize>p.stat().st_size-f.tell():raise ValueError('Short PLY')
            v=np.fromfile(f,dtype,count=n)
        elif fmt=='ascii':
            v=np.loadtxt(f,dtype=props,max_rows=n,ndmin=1)
        else:raise ValueError('Unsupported PLY encoding')
        if len(v)!=n: raise ValueError("Short PLY")
        xyz = np.column_stack([v[k] for k in 'xyz'])
        if colors:
            channels = ("red","green","blue")
            if not all(k in v.dtype.names and v.dtype[k] == np.dtype("u1") for k in channels):
                raise ValueError("RGB comparison requires uchar red, green and blue properties")
            return xyz,np.column_stack([v[k] for k in channels])
        return xyz


def metrics(pred,gt):
    for a in (pred,gt):
        if a.ndim!=2 or a.shape[1]!=3 or len(a)==0 or not np.isfinite(a).all():
            raise ValueError('Expected nonempty finite N x 3 XYZ in mm')
    d=cKDTree(gt).query(pred)[0]
    r=cKDTree(pred).query(gt)[0]
    out=dict(accuracy_mm=float(d.mean()),completeness_mm=float(r.mean()),
             overall_mm=float((d.mean()+r.mean())/2),outside20=int((d>20).sum()))
    for t in (.5,1,2,4):
        precision=float((d<=t).mean()); recall=float((r<=t).mean())
        out[f'precision@{t}']=precision
        out[f'recall@{t}']=recall
        out[f'f@{t}']=2*precision*recall/(precision+recall) if precision+recall else 0.
    return out,r


def pfm(path):
    with path.open('rb') as f:
        if f.readline().strip()!=b'Pf':raise ValueError("Grayscale PFM required")
        w,h=map(int,f.readline().split())
        scale=float(f.readline())
        if not np.isfinite(scale) or abs(scale)!=1 or min(h,w)<=0:
            raise ValueError("Expected unit-scale PFM with positive dimensions")
        return np.flipud(np.fromfile(f,dtype='<f4' if scale<0 else '>f4').reshape(h,w)).copy()


def import_depths(root,views):
    depths={}
    for i,v in views.items():
        stem=f'{i:08d}'
        d=pfm(root/'depth_est'/(stem+'.pfm'))
        candidates=[p for p in (root/'confidence'/(stem+'.npy'),root/'confidence'/(stem+'.pfm')) if p.is_file()]
        if len(candidates)!=1:raise ValueError('Expected one confidence map per view')
        f=candidates[0]
        p=np.load(f,allow_pickle=False) if f.suffix=='.npy' else pfm(f)
        if d.shape!=v.rgb.shape[:2] or p.shape!=d.shape or not np.isfinite(d).all() or not np.isfinite(p).all():
            raise ValueError(f'Depth/image/confidence mismatch at {i}')
        depths[i]=d,p
    return depths


def fit(scene,c,out):
    """Fit one positive temperature on labeled depth maps via nearest-slot NLL."""
    views,pairs=load_scene(scene)
    data=[]
    for i,src in pairs.items():
        cost,z=volume(views,src,i,c)
        gt=np.load(scene/'labels'/f'{i:08d}.npy',allow_pickle=False)
        if gt.shape!=cost.shape[1:]:raise ValueError("Depth shape")
        target=np.argmin(abs(z[:,None,None]-gt),0)
        gt_cost=np.take_along_axis(cost,target[None],axis=0)[0]
        valid=(gt>=c.near)&(gt<=c.far)&np.isfinite(gt_cost)
        data.append(cost[:,valid]-gt_cost[valid])
    x=np.concatenate(data,axis=1)
    if not x.shape[1]:raise ValueError("No valid labels")
    loss=lambda log_t:float(logsumexp(-x/np.exp(log_t),axis=0).mean())
    r=minimize_scalar(loss,bounds=(-10,2),method='bounded')
    old=loss(np.log(c.temperature))
    if not r.success:raise ValueError("Optimizer did not converge")
    selected=float(np.exp(r.x)) if r.fun<old else c.temperature
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/'config.json',asdict(replace(c,temperature=selected)))
    report=dict(samples=x.shape[1],nll_before=old,nll_after=loss(np.log(selected)),temperature=selected)
    save_json(out/'fit.json',report)
    return report


def run(root,out,c,reference=None,pair_file=None,external=False):
    views,pairs=load_scene(root,pair_file)
    if min(map(len,pairs.values()))<c.sources:raise ValueError("Insufficient distinct sources")
    out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    depths=import_depths(root,views) if external else predict(views,pairs,c)
    mid=perf_counter()
    xyz,col=resolve('fusion',c.fusion)(views,pairs,depths,c)
    elapsed=perf_counter()-mid
    write_ply(out/'cloud.ply',xyz,col)
    for i,(d,p) in depths.items():
        np.savez_compressed(out/f'{i:08d}.npz',z_mm=d,confidence=p)
    report=dict(version=__version__,protocol='raw_aligned_mm',views=len(views),points=len(xyz),
                mode='external' if external else 'cpu',predict_or_import_s=mid-start,
                fusion_s=elapsed,config=asdict(c),cloud_sha256=digest(out/'cloud.ply'))
    if external:
        report['ignored_for_import']=['feature','candidate','match','aggregate','regularize','readout','confidence','slots','near','far','temperature']
    files=[p for sub in (['images','cams','depth_est','confidence'] if external else ['images','cams'])
           for p in sorted((root/sub).iterdir()) if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.txt','.pfm','.npy')]
    hashes={str(p.relative_to(root)):digest(p) for p in files}
    hashes['pair.txt']=digest(pair_file or root/'pair.txt')
    save_json(out/'inputs.json',hashes)
    report['inputs_sha256']=digest(out/'inputs.json')
    distances=None
    if reference:
        scores,distances=metrics(read_cloud(out/'cloud.ply'),read_cloud(reference))
        report.update(scores,reference_sha256=digest(reference))
    save_json(out/'run.json',report)
    return report,distances


def compare(scene,out,reference,configs):
    if len(configs)<2:raise ValueError('Need at least two configs')
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for i,path in enumerate(configs):
        report,d=run(scene,out/f'{i:02d}',load_config(path),reference)
        if not i:
            base=d<=2
            identity=report['inputs_sha256'],report['reference_sha256']
        if (report['inputs_sha256'],report['reference_sha256'])!=identity:
            raise ValueError('Changed scene or reference')
        now=d<=2
        gain=int((now&~base).sum()); loss=int((base&~now).sum())
        rows.append(dict(run=i,config=path.name,points=report['points'],overall_mm=report['overall_mm'],
                         f2=report['f@2'],gain=gain,loss=loss,net=gain-loss,
                         retained=float((base&now).sum()/base.sum()) if base.any() else None))
    with (out/'paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader(); w.writerows(rows)
    return rows
