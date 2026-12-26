"""Reference CPU components. Costs are lower-is-better; probability axis is axis 0."""
from dataclasses import asdict, dataclass
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import softmax
from .registry import register, resolve, STAGES
from .scene import backproject, project


@dataclass(frozen=True)
class Config:
    feature: str = "rgb"
    candidate: str = "linear"
    match: str = "l1"
    aggregate: str = "mean"
    regularize: str = "box"
    readout: str = "map"
    confidence: str = "peak"
    fusion: str = "consistent"
    near: float = 450.
    far: float = 650.
    slots: int = 41
    sources: int = 4
    votes: int = 2
    temperature: float = 0.012
    min_conf: float = 0.
    z_threshold: float = 6.
    pixel_threshold: float = 1.

    def __post_init__(self):
        for k in STAGES:
            resolve(k,getattr(self,k))
        if (not all(type(x) is int for x in (self.slots,self.sources,self.votes))
            or not 1<=self.votes<=self.sources or self.slots<2
            or not all(np.isfinite(v) for k,v in asdict(self).items() if k not in STAGES)
            or not (0<self.near<self.far and self.temperature>0 and 0<=self.min_conf<=1
                    and min(self.z_threshold,self.pixel_threshold)>0)):
            raise ValueError("Invalid geometry, support, temperature or interval")


@register('feature','rgb')
def rgb(x):
    return x


@register('feature','rgb_grad')
def rgb_grad(x):
    gy,gx=np.gradient(x.mean(-1))
    return np.concatenate([x,gx[...,None],gy[...,None]],axis=-1)


@register('candidate','linear')
def linear(c):
    return np.linspace(c.near,c.far,c.slots)


@register('candidate','inverse')
def inverse(c):
    return 1/np.linspace(1/c.near,1/c.far,c.slots)


@register('match','l1')
def l1(a,b):
    return np.abs(a-b).mean(-1)


@register('match','l2')
def l2(a,b):
    return ((a-b)**2).mean(-1)


@register('aggregate','mean')
def mean(cost,valid,c):
    return np.where(valid,cost,0).sum(0)/np.maximum(valid.sum(0),1)


@register('aggregate','best_k')
def best(cost,valid,c):
    return np.sort(np.where(valid,cost,np.inf),axis=0)[:c.votes].mean(0)


@register('regularize','none')
def none(cost,valid):
    return cost


@register('regularize','box')
def box(cost,valid):
    smooth=lambda a:uniform_filter(a.astype(float),size=(1,3,3),mode='nearest')
    return smooth(np.where(valid,cost,0))/np.maximum(smooth(valid),1e-8)


@register('readout','map')
def map_depth(prob,z):
    return z[prob.argmax(0)]


@register('readout','expectation')
def expectation(prob,z):
    return (prob*z[:,None,None]).sum(0)


@register('readout','peak_local')
def peak_local(prob,z):
    ids=np.arange(len(z))[:,None,None]
    x=prob*(np.abs(ids-prob.argmax(0))<=1)
    return expectation(x,z)/np.maximum(x.sum(0),1e-12)


@register('confidence','peak')
def peak(p):
    return p.max(0)


@register('confidence','margin')
def margin(p):
    v=np.partition(p,-2,axis=0)
    return v[-1]-v[-2]


def bilinear(feat,xy):
    h,w=feat.shape[:2]
    x,y=np.clip(xy,[0,0],[w-1,h-1]).transpose(2,0,1)
    a,b=x.astype(int),y.astype(int)
    u,v=np.minimum(a+1,w-1),np.minimum(b+1,h-1)
    wx,wy=(x-a)[...,None],(y-b)[...,None]
    return (1-wy)*((1-wx)*feat[b,a]+wx*feat[b,u])+wy*((1-wx)*feat[v,a]+wx*feat[v,u])


def volume(views,sources,ref,c):
    if len(sources)<c.sources:
        raise ValueError(f"Not enough physical sources for {ref}")
    ids=sources[:c.sources]
    v=views[ref]
    feat={i:resolve('feature',c.feature)(views[i].rgb) for i in [ref,*ids]}
    z=np.asarray(resolve('candidate',c.candidate)(c))
    if z.shape!=(c.slots,) or not np.all(np.diff(z)>0) or z[0]<=0 or not np.isfinite(z).all():
        raise ValueError("Expected strictly increasing finite z slots")
    costs=[]; valid=[]
    for d in z:
        xyz=backproject(v,np.full(v.rgb.shape[:2],d))
        src_cost=[]; src_mask=[]
        for i in ids:
            xy,_,mask=project(views[i],xyz)
            src_cost.append(resolve('match',c.match)(feat[ref],bilinear(feat[i],xy)))
            src_mask.append(mask)
        mask=np.stack(src_mask)
        costs.append(resolve('aggregate',c.aggregate)(np.stack(src_cost),mask,c))
        valid.append(mask.sum(0)>=c.votes)
    ok=np.stack(valid)
    reg=resolve('regularize',c.regularize)(np.stack(costs),ok)
    if reg.shape!=ok.shape or not np.isfinite(reg[ok]).all():
        raise ValueError('Bad regularized cost')
    return np.where(ok,reg,np.inf),z


def infer(cost,z,c):
    good=np.isfinite(cost).any(0)
    p=softmax(-np.where(good,cost,0)/c.temperature,axis=0)*good
    depth=resolve('readout',c.readout)(p,z)
    conf=resolve('confidence',c.confidence)(p)
    return np.where(good,depth,0).astype('f4'),np.where(good,conf,0).astype('f4')


def predict(views,pairs,c):
    return {i:infer(*volume(views,src,i,c),c) for i,src in pairs.items()}


@register('fusion','consistent')
def consistent(views,pairs,depths,c):
    points=[]; colors=[]
    for i,src in pairs.items():
        v=views[i]
        d,quality=depths[i]
        xyz=backproject(v,d)
        yy,xx=np.indices(d.shape)
        n=np.zeros_like(d,dtype=np.int32)
        for j in src[:c.sources]:
            w=views[j]
            ds,cs=depths[j]
            xy,z,vis=project(w,xyz)
            ix,iy=np.rint(np.clip(xy,[0,0],[ds.shape[1]-1,ds.shape[0]-1])).astype(int).transpose(2,0,1)
            dep=ds[iy,ix]
            p=np.stack((ix,iy,np.ones_like(ix)),axis=-1)
            back=(p@np.linalg.inv(w.K).T*dep[...,None]-w.T[:3,3])@w.T[:3,:3]
            uv,zb,inside=project(v,back)
            n+=vis&inside&(dep>0)&(cs[iy,ix]>=c.min_conf)&(abs(dep-z)<=c.z_threshold)&(abs(zb-d)<=c.z_threshold)&(np.hypot(uv[...,0]-xx,uv[...,1]-yy)<=c.pixel_threshold)
        use=(d>0)&(quality>=c.min_conf)&(n>=c.votes)
        points.append(xyz[use]); colors.append(v.rgb[use])
    return np.concatenate(points),np.concatenate(colors)


@register('fusion','unfiltered')
def unfiltered(views,pairs,depths,c):
    pts=[]; rgb=[]
    for i,(d,p) in depths.items():
        ok=(d>0)&(p>=c.min_conf)
        pts.append(backproject(views[i],d)[ok])
        rgb.append(views[i].rgb[ok])
    return np.concatenate(pts),np.concatenate(rgb)
