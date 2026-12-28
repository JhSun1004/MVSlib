"""CasMVSNet FPN checkpoint compatibility for the pinned author architecture."""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import Prediction, StagePrediction
from .features import FeaturePyramid
from .geometry import scale_intrinsics
from .readout import photometric_confidence, soft_argmin
from .registry import register
from .regularizers import CostRegNet

CAS_REVISION = "2ae7da65515c82025383a0fbee8d6fe063dc7101"


def _warp(source, depths, ref_projection, src_projection, align_corners):
    """Preserve the author's normalized grid and zero-padded boundary samples."""
    b, c, h, w = source.shape
    d = depths.shape[1]
    with torch.no_grad():
        transform = src_projection @ torch.linalg.inv(ref_projection)
        y,x = torch.meshgrid(
            torch.arange(h,device=source.device,dtype=source.dtype),
            torch.arange(w,device=source.device,dtype=source.dtype),indexing="ij",
        )
        xyz = torch.stack((x,y,torch.ones_like(x))).reshape(3,-1).expand(b,-1,-1)
        projected = (transform[:,:3,:3] @ xyz)[:,:,None] * depths.flatten(2)[:,None]
        projected = projected + transform[:,:3,3,None,None]
        xy = projected[:,:2] / projected[:,2:3]
        px,py = xy.unbind(dim=1)
        grid = torch.stack((px/((w-1)/2)-1,py/((h-1)/2)-1),dim=-1)
        geometric = (
            (projected[:,2] > 0) & (px >= 0) & (px <= w-1) & (py >= 0) & (py <= h-1)
        ).reshape(b,d,h,w)
    sample = F.grid_sample(
        source,grid.reshape(b,d*h,w,2),mode="bilinear",padding_mode="zeros",
        align_corners=align_corners,
    )
    return sample.reshape(b,c,d,h,w),geometric


@register("model","casmvsnet_author")
class AuthorCascade(nn.Module):
    """Compatibility graph for three-stage FPN, separate CostRegNets and no refinement."""

    def __init__(self, depths=(48,32,8), interval_ratios=(4,2,1), base_depth_count=192,
                 warp_align_corners=True):
        super().__init__()
        if (len(depths) != 3 or any(type(d) is not int or d < 8 or d % 8 for d in depths)
                or len(interval_ratios) != 3 or any(r <= 0 for r in interval_ratios)
                or base_depth_count < 2 or type(warp_align_corners) is not bool):
            raise ValueError("Expected the three-stage CasMVSNet FPN configuration")
        self.extract = FeaturePyramid(8)
        self.regularize = nn.ModuleList(CostRegNet(c,8,3) for c in (32,16,8))
        self.depths = tuple(depths)
        self.interval_ratios = tuple(interval_ratios)
        self.base_depth_count = base_depth_count
        self.align_corners = warp_align_corners

    def forward(self,batch):
        batch.validate()
        b,v,_,height,width = batch.rgb.shape
        if (b != 1 or height % 32 or width % 32 or not batch.view_valid.all()
                or (batch.pixel_valid is not None and not batch.pixel_valid.all())):
            raise ValueError("Author compatibility requires B=1, complete views and H/W multiples of 32")
        if torch.is_autocast_enabled(batch.rgb.device.type):
            raise ValueError("Author compatibility runs in FP32")
        # The pinned evaluation loader uses RGB in [0, 1] and millimetre cameras.
        features = [self.extract(batch.rgb[:,i].float()) for i in range(v)]
        T = batch.world_to_camera.float().clone()
        T[:,:,:3,3] *= 1000
        lo,hi = (batch.bounds.float()*1000).unbind(dim=1)
        interval = (hi-lo) / self.base_depth_count
        previous = None
        stages = []
        for stride,count,ratio,regularize in zip(
            (4,2,1),self.depths,self.interval_ratios,self.regularize
        ):
            h,w = height//stride,width//stride
            K = scale_intrinsics(batch.K.float(),1/stride,1/stride)
            projection = T.clone()
            projection[:,:,:3] = K @ T[:,:,:3]
            index = torch.arange(count,dtype=lo.dtype,device=lo.device)[None,:,None,None]
            if previous is None:
                depths = (lo[:,None,None,None] + (hi-lo)[:,None,None,None]/(count-1)*index)
                depths = depths.expand(b,count,h,w)
            else:
                center = F.interpolate(
                    previous[:,None].detach(),size=(height,width),mode="bilinear",align_corners=False,
                )
                half_width = count/2 * interval[:,None,None,None] * ratio
                lower,upper = center-half_width,center+half_width
                full = lower + index * (upper-lower)/(count-1)
                depths = F.interpolate(
                    full[:,None],size=(count,h,w),mode="trilinear",align_corners=False,
                )[:,0]
            if not (torch.isfinite(depths).all() and (depths > 0).all()):
                raise ValueError("Author sweep produced a nonpositive or nonfinite candidate")
            ref = features[0][stride][:,:,None].expand(-1,-1,count,-1,-1)
            total = ref
            square_total = ref.square()
            support = []
            for j in range(1,v):
                sampled,visible = _warp(
                    features[j][stride],depths,projection[:,0],projection[:,j],self.align_corners,
                )
                total = total + sampled
                square_total = square_total + sampled.square()
                support.append(visible)
            variance = square_total/v - (total/v).square()
            valid = torch.ones_like(depths,dtype=torch.bool)
            logits = regularize(variance,valid)
            probability = logits.softmax(dim=1)
            previous = soft_argmin(probability,depths)
            with torch.no_grad():
                confidence = photometric_confidence(probability)
            stages.append(StagePrediction(
                stride,K,depths/1000,valid,torch.stack(support,1),logits,probability,
                previous/1000,confidence,valid,
            ))
        last = stages[-1]
        return Prediction(last.depth,last.confidence,tuple(stages))


def _layer(mapping,author,native):
    for upstream,local in (("conv","0"),("bn","1")):
        for key in (("weight","bias","running_mean","running_var","num_batches_tracked")
                    if upstream == "bn" else ("weight",)):
            mapping[f"{author}.{upstream}.{key}"] = f"{native}.{local}.{key}"


def cascade_state_dict(payload,model):
    """Map all author tensors onto an unmodified compatibility graph, or fail."""
    if isinstance(payload,Mapping) and "model" in payload:
        payload = payload["model"]
    if not isinstance(model,AuthorCascade) or not isinstance(payload,Mapping):
        raise ValueError("Expected a CasMVSNet author torch state dictionary")
    mapping = {}
    for i,n in enumerate((2,3,3)):
        for j in range(n):
            _layer(mapping,f"feature.conv{i}.{j}",f"extract.level{2**i}.{j}")
    for author,native in (("out1","out4"),("out2","out2"),("out3","out1")):
        mapping[f"feature.{author}.weight"] = f"extract.{native}.weight"
    for i in (1,2):
        for key in ("weight","bias"):
            mapping[f"feature.inner{i}.{key}"] = f"extract.lateral{3-i}.{key}"
    for stage in range(3):
        prefix = f"cost_regularization.{stage}"
        destination = f"regularize.{stage}"
        _layer(mapping,f"{prefix}.conv0",f"{destination}.stem")
        for i in range(3):
            _layer(mapping,f"{prefix}.conv{2*i+1}",f"{destination}.down.{i}.0")
            _layer(mapping,f"{prefix}.conv{2*i+2}",f"{destination}.down.{i}.1")
            _layer(mapping,f"{prefix}.conv{11-2*i}",f"{destination}.up.{i}")
        mapping[f"{prefix}.prob.weight"] = f"{destination}.head.weight"

    normalized = {}
    for key,tensor in payload.items():
        if not isinstance(key,str):
            raise ValueError("Non-string checkpoint key")
        key = key.removeprefix("module.")
        if key in normalized:
            raise ValueError(f"Duplicate normalized key {key}")
        normalized[key] = tensor
    extra = set(normalized) - mapping.keys()
    missing = mapping.keys() - normalized.keys()
    optional = {k for k in missing if k.endswith(".num_batches_tracked")}
    if extra or missing-optional:
        raise ValueError(f"Incompatible author checkpoint. Missing {sorted(missing-optional)}, unexpected {sorted(extra)}")
    expected = model.state_dict()
    result = {mapping[key]:value for key,value in normalized.items()}
    for key in optional:
        result[mapping[key]] = expected[mapping[key]]
    for key,value in result.items():
        if (not isinstance(value,torch.Tensor) or value.shape != expected[key].shape
                or value.dtype != expected[key].dtype or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid author checkpoint tensor {key}")
    return result
