"""MVSNet calibrated scenes. World-to-camera poses; camera-Z in millimetres."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image

UNIT_TO_METRES = {"mm": .001, "cm": .01, "m": 1.0}


@dataclass
class View:
    rgb: np.ndarray
    K: np.ndarray
    T: np.ndarray


def rays(v):
    y,x=np.indices(v.rgb.shape[:2])
    return np.stack((x,y,np.ones_like(x)),axis=-1) @ np.linalg.inv(v.K).T


def backproject(v, depth):
    return (rays(v)*depth[...,None]-v.T[:3,3]) @ v.T[:3,:3]


def project(v, world):
    cam=world @ v.T[:3,:3].T+v.T[:3,3]
    pix=cam @ v.K.T
    z=cam[...,2]
    xy=pix[...,:2]/np.maximum(z[...,None],1e-9)
    h,w=v.rgb.shape[:2]
    valid=(z>0)&(xy[...,0]>=0)&(xy[...,1]>=0)&(xy[...,0]<=w-1)&(xy[...,1]<=h-1)
    return xy,z,valid


def read_pairs(pair_file):
    lines=[i.strip() for i in Path(pair_file).read_text().splitlines() if i.strip()]
    pairs={}
    if int(lines[0])<2 or len(lines)!=1+2*int(lines[0]):
        raise ValueError("Expected a complete scene with at least two reference views")
    for i in range(1,len(lines),2):
        ref=int(lines[i])
        tokens=lines[i+1].split()
        sources=list(map(int,tokens[1::2]))
        if (ref<0 or ref in pairs or not sources or int(tokens[0])*2+1!=len(tokens)
                or len({ref,*sources})!=1+len(sources)):
            raise ValueError(f"Invalid physical camera IDs for {ref}")
        pairs[ref]=sources
    if any(s not in pairs for sources in pairs.values() for s in sources):
        raise ValueError("A source has no reference entry for reverse depth verification")
    return pairs


def read_camera(path):
    cam=Path(path).read_text().split()
    a,b=cam.index('extrinsic')+1,cam.index('intrinsic')+1
    T=np.array(cam[a:a+16],float).reshape(4,4)
    K=np.array(cam[b:b+9],float).reshape(3,3)
    R=T[:3,:3]
    if not (np.isfinite(T).all() and np.isfinite(K).all() and min(K[0,0],K[1,1])>0
            and np.allclose(K[2],[0,0,1]) and np.allclose(T[3],[0,0,0,1])
            and np.allclose(R.T@R,np.eye(3),atol=1e-4) and abs(np.linalg.det(R)-1)<1e-4):
        raise ValueError(f"Invalid pinhole camera {path}")
    return K,T,cam[b+9:]


def load_scene(path,pair_file=None):
    root=Path(path)
    pairs=read_pairs(pair_file or root/"pair.txt")
    views={}
    for i in pairs:
        files=[root/'images'/f'{i:08d}.{ext}' for ext in ('jpg','jpeg','png')]
        files=[p for p in files if p.is_file()]
        if len(files)!=1:
            raise ValueError(f"Need exactly one RGB file for camera {i}")
        with Image.open(files[0]) as img:
            rgb=np.asarray(img.convert('RGB'),dtype=np.float32)/255.
        K,T,_=read_camera(root/'cams'/f'{i:08d}_cam.txt')
        views[i]=View(rgb,K,T)
    return views,pairs


def demo_scene(path, seed=0):
    """Render a textured rectangular occluder and a separate plane by ray intersection."""
    root=Path(path)
    root.mkdir(parents=True,exist_ok=False)
    for sub in ('images','cams','labels'):
        (root/sub).mkdir()
    ids=[8,2,11,7,3]
    lines=[str(len(ids))]
    h,w=60,88
    K=np.array([[100.,0,43.5],[0,100.,29.5],[0,0,1]])
    rng=np.random.default_rng(seed)
    phase=rng.uniform(0,6.28,6)
    for i,cx in zip(ids,[-60,-30,0,30,60]):
        T=np.eye(4)
        T[0,3]=-cx
        r=rays(View(np.empty((h,w,3)),K,T))
        front=(abs(r[...,0]*500+cx)<76)&(abs(r[...,1]*500)<69)
        depth=np.where(front,500.,600.)
        x=r[...,0]*depth+cx
        y=r[...,1]*depth
        rgb=np.stack([.48+.21*np.sin((.13+.025*j)*x+.07*y+phase[j])+
                      .18*np.cos(.19*y-(.11-.014*j)*x+phase[j+3])+
                      .09*front*(1 if j==0 else -1) for j in range(3)],axis=-1)
        Image.fromarray(np.uint8(np.clip(rgb*255,0,255))).save(root/'images'/f'{i:08d}.png')
        np.save(root/'labels'/f'{i:08d}.npy',depth)
        mat=lambda m:'\n'.join(' '.join(map(str,row)) for row in m)
        (root/'cams'/f'{i:08d}_cam.txt').write_text('extrinsic\n'+mat(T)+'\n\nintrinsic\n'+mat(K)+'\n\n450 5 41 650\n')
        lines.extend([str(i),'4 '+' '.join(f'{j} 1.0' for j in ids if j!=i)])
    (root/'pair.txt').write_text('\n'.join(lines)+'\n')
    # Reference surface from a single central camera. Never read by prediction.
    views,_=load_scene(root)
    np.save(root/'reference.npy',backproject(views[11],np.load(root/'labels/00000011.npy')).reshape(-1,3))
