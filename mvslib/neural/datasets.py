"""Calibrated scenes and DTU's MVSNet-style preprocessed evaluation layout."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..benchmark import digest, pfm
from ..scene import UNIT_TO_METRES, load_scene, read_camera, read_pairs
from .contracts import MVSBatch


class CalibratedScene(Dataset):
    def __init__(
        self, root, *, dataset="calibrated", unit="mm", sources=None,
        depth_count=192, interval_scale=1., bounds=None, supervised=False,
    ):
        if dataset not in {"calibrated", "dtu", "eth3d", "tanks-and-temples", "industrial", "blendedmvs", "scannet", "d405"} or unit not in UNIT_TO_METRES:
            raise ValueError("Expected a calibrated or preprocessed DTU scene with mm, cm or m units")
        if dataset == "dtu" and unit != "mm":
            raise ValueError("Preprocessed DTU camera files must be interpreted in millimetres")
        if sources is not None and (type(sources) is not int or sources < 1):
            raise ValueError("Expected a positive integer source cap")
        if type(depth_count) is not int or depth_count < 2 or not np.isfinite(interval_scale) or interval_scale <= 0:
            raise ValueError("Invalid camera depth sampling defaults")
        self.root = Path(root)
        self.views, pairs = load_scene(self.root)
        self.pairs = {ref: ids[:sources] for ref, ids in pairs.items()}
        self.refs = tuple(self.pairs)
        self.scale = UNIT_TO_METRES[unit]
        self.unit = unit
        self.supervised = supervised
        self.bounds = {}
        self.inputs = {"pair.txt": digest(self.root/"pair.txt")}
        self.labels = {}
        for ref in self.views:
            stem = f"{ref:08d}"
            cam = self.root/"cams"/f"{stem}_cam.txt"
            _, _, tail = read_camera(cam)
            if bounds is not None:
                interval = np.asarray(bounds,dtype=float)
            elif len(tail) in (2,3,4):
                lo, step = map(float,tail[:2])
                count = int(float(tail[2])) if len(tail) >= 3 else depth_count
                if count < 2 or step <= 0:
                    raise ValueError(f"Bad depth interval for camera {ref}")
                hi = float(tail[3]) if len(tail) == 4 and interval_scale == 1 else lo + step * interval_scale * (count - 1)
                interval = np.asarray([lo,hi])
            else:
                raise ValueError(f"Missing camera bounds for {ref}; provide data.bounds")
            if interval.shape != (2,) or not np.isfinite(interval).all() or not 0 < interval[0] < interval[1]:
                raise ValueError(f"Invalid depth bounds for {ref}")
            self.bounds[ref] = interval * self.scale
            image = next(f for f in (self.root/"images").glob(f"{stem}.*")
                         if f.suffix in {".jpg",".jpeg",".png"})
            for file in (cam,image):
                self.inputs[file.relative_to(self.root).as_posix()] = digest(file)
            if supervised:
                choices = [self.root/"labels"/f"{stem}.{ext}" for ext in ("npy","pfm")]
                files = [f for f in choices if f.is_file()]
                if len(files) != 1:
                    raise ValueError(f"Expected one aligned NPY or PFM label for reference {ref}")
                mask = self.root/"masks"/f"{stem}.npy"
                self.labels[ref] = files[0], mask if mask.is_file() else None
                for file in self.labels[ref]:
                    if file is not None:
                        self.inputs[file.relative_to(self.root).as_posix()] = digest(file)

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, index):
        ref = self.refs[index]
        ids = [ref,*self.pairs[ref]]
        views = [self.views[i] for i in ids]
        if any(v.rgb.shape != views[0].rgb.shape for v in views):
            raise ValueError("Preprocess paired RGBs and intrinsics to a common image size")
        rgb = torch.from_numpy(np.stack([v.rgb for v in views])).permute(0,3,1,2)[None]
        K = torch.tensor(np.stack([v.K for v in views]),dtype=torch.float32)[None]
        T = torch.tensor(np.stack([v.T for v in views]),dtype=torch.float32)[None]
        T[:,:,:3,3] *= self.scale
        depth, valid = self.target(ref) if self.supervised else (None,None)
        return MVSBatch(
            rgb,K,T,torch.tensor(self.bounds[ref],dtype=torch.float32)[None],
            torch.tensor([ids]),torch.ones((1,len(ids)),dtype=torch.bool),
            target=depth,target_valid=valid,
        )

    def target(self, ref):
        path, mask_path = self.labels[ref]
        depth = np.load(path,allow_pickle=False) if path.suffix == ".npy" else pfm(path)
        if depth.shape != self.views[ref].rgb.shape[:2]:
            raise ValueError(f"Depth labels must align with reference RGB for {ref}")
        valid = np.isfinite(depth) & (depth > 0)
        if mask_path is not None:
            mask = np.load(mask_path,allow_pickle=False)
            if mask.shape != depth.shape or mask.dtype != np.bool_:
                raise ValueError("Expected a boolean label mask aligned to RGB")
            valid &= mask
        return torch.tensor(depth[None]*self.scale,dtype=torch.float32),torch.from_numpy(valid[None])


def fusion_views_mm(scene):
    """Convert only camera translations from the scene unit to the legacy fusion unit."""
    from dataclasses import replace

    views = {}
    for ref, view in scene.views.items():
        T = view.T.copy()
        T[:3,3] *= 1000 * scene.scale
        views[ref] = replace(view,T=T)
    return views


class DTUTrainingScan(Dataset):
    """MVSNet/CasMVSNet preprocessed DTU TRAIN reader with lazy image access."""

    def __init__(self, root, scan, *, lights=(3,), sources=4, depth_count=192, interval_scale=1.06):
        self.root = Path(root)
        if not scan or Path(scan).name != scan or scan in {".",".."}:
            raise ValueError("Supply an explicit DTU training scan name")
        if (type(sources) is not int or sources < 1 or type(depth_count) is not int or depth_count < 2
                or not np.isfinite(interval_scale) or interval_scale <= 0):
            raise ValueError("Invalid DTU training view or depth budget")
        if not lights or len(set(lights)) != len(lights) or any(type(x) is not int or not 0 <= x <= 6 for x in lights):
            raise ValueError("DTU light indices must be distinct integers from 0 through 6")
        self.scan = scan
        pair_file = self.root/"Cameras/pair.txt"
        self.pairs = {ref: ids[:sources] for ref,ids in read_pairs(pair_file).items()}
        self.samples = [(light,ref) for light in lights for ref in self.pairs]
        self.refs = tuple(ref for _,ref in self.samples)
        self.cameras = {}
        self.inputs = {"Cameras/pair.txt":digest(pair_file)}
        for ref in self.pairs:
            path = self.root/"Cameras/train"/f"{ref:08d}_cam.txt"
            K,T,tail = read_camera(path)
            if len(tail) < 2:
                raise ValueError(f"Missing DTU training depth interval for view {ref}")
            lo, step = map(float,tail[:2])
            if not np.isfinite([lo,step]).all() or min(lo,step) <= 0:
                raise ValueError(f"Invalid DTU training depth interval for view {ref}")
            K[:2] *= 4
            T[:3,3] *= .001
            self.cameras[ref] = K,T,(.001*lo,.001*(lo+step*interval_scale*(depth_count-1)))
            for file in (path,*self._labels(ref),*(self._image(ref,l) for l in lights)):
                self.inputs[file.relative_to(self.root).as_posix()] = digest(file)

    def _image(self, ref, light):
        return self.root/"Rectified"/f"{self.scan}_train"/f"rect_{ref+1:03d}_{light}_r5000.png"

    def _labels(self, ref):
        root = self.root/"Depths_raw"/self.scan
        return root/f"depth_map_{ref:04d}.pfm",root/f"depth_visual_{ref:04d}.png"

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _label_grid(arr):
        half = arr[::2,::2]
        h,w = half.shape
        y,x = (h-512)//2,(w-640)//2
        if min(y,x) < 0:
            raise ValueError("DTU raw labels are too small for the standard center crop")
        return half[y:y+512,x:x+640]

    def __getitem__(self, index):
        from PIL import Image

        light, ref = self.samples[index]
        ids = [ref,*self.pairs[ref]]
        rgb = []
        K,T = [],[]
        for view in ids:
            with Image.open(self._image(view,light)) as image:
                if image.size != (640,512):
                    raise ValueError("Expected the preprocessed 640 x 512 DTU training RGB")
                rgb.append(np.asarray(image.convert("RGB"),dtype=np.float32)/255)
            intrinsics, extrinsics, _ = self.cameras[view]
            K.append(intrinsics)
            T.append(extrinsics)
        depth_path, mask_path = self._labels(ref)
        depth = self._label_grid(pfm(depth_path)) * .001
        with Image.open(mask_path) as image:
            mask = self._label_grid(np.asarray(image.convert("L"))) > 10
        mask &= np.isfinite(depth) & (depth > 0)
        return MVSBatch(
            torch.from_numpy(np.stack(rgb)).permute(0,3,1,2)[None],
            torch.tensor(np.stack(K),dtype=torch.float32)[None],
            torch.tensor(np.stack(T),dtype=torch.float32)[None],
            torch.tensor([self.cameras[ref][2]],dtype=torch.float32),
            torch.tensor([ids]),torch.ones((1,len(ids)),dtype=torch.bool),
            target=torch.from_numpy(depth.copy())[None],target_valid=torch.from_numpy(mask)[None],
        )
