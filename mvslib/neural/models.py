"""Independent MVSNet and cascade implementations with configurable components."""

from collections.abc import Mapping
import math

import torch
from torch import nn

from . import author_cascade, features, hypotheses, matching, readout, regularizers  # Register built-ins.
from .contracts import Prediction, StagePrediction
from .geometry import resample_map, scale_intrinsics
from .registry import component_contract, register, resolve
from .volume import VolumeInput, WarpedVolume


class PlaneSweepNet(nn.Module):
    def __init__(
        self, *, strides, depths, interval_ratios, feature, hypothesis, matching,
        aggregation, regularizer, regression, confidence="photometric", width=8,
        regularizer_width=8, regularizer_levels=3, groups=4, base_depth_count=192,
        retain_evidence=False, volume="plane_sweep",
    ):
        super().__init__()
        if (len(strides) != len(depths) or len(strides) != len(interval_ratios)
                or not strides or any(type(d) is not int or d < 2 for d in depths)
                or any(not math.isfinite(r) or r <= 0 for r in interval_ratios)
                or type(base_depth_count) is not int or base_depth_count < 2):
            raise ValueError("Invalid stage depths or interval schedule")
        if aggregation == "groupwise_correlation":
            if matching != "identity":
                raise ValueError("groupwise_correlation shorthand expects default matching")
            matching, aggregation = "groupwise_correlation", "weighted"
        match_layout, match_channels = component_contract("matching",matching)
        aggregate_layout, aggregate_channels = component_contract("aggregation",aggregation)
        if match_layout != aggregate_layout:
            raise ValueError(f"{aggregation} requires {aggregate_layout}; {matching} supplies {match_layout}")
        self.evidence_layout = match_layout
        self.volume = resolve("volume",volume)
        self.evidence_channels = {}
        self.cost_channels = {}
        self.strides = tuple(strides)
        self.depths = tuple(depths)
        self.interval_ratios = tuple(interval_ratios)
        self.base_depth_count = base_depth_count
        self.extract = resolve("feature",feature)(width)
        self.sample = resolve("hypothesis",hypothesis)
        self.match = resolve("matching",matching)
        self.aggregate = resolve("aggregation",aggregation)
        self.regress = resolve("regression",regression)
        self.confidence = resolve("confidence",confidence)
        self.groups = groups
        self.retain_evidence = retain_evidence
        self.regularize = nn.ModuleList()
        for stride in strides:
            cin = self.extract.channels.get(stride)
            if cin is None:
                raise ValueError(f"{feature} lacks stride {stride}")
            evidence_count = match_channels(cin,groups)
            cost_count = aggregate_channels(evidence_count,cin)
            if any(type(n) is not int or n < 1 for n in (evidence_count,cost_count)):
                raise ValueError("Component channel contracts must produce positive integer channel counts")
            self.evidence_channels[stride] = evidence_count
            self.cost_channels[stride] = cost_count
            self.regularize.append(resolve("regularizer",regularizer)(cost_count,regularizer_width,regularizer_levels))

    def forward(self, batch, *, candidate_overrides=None):
        """Optionally replace camera-Z hypotheses by feature stride for this run."""
        if candidate_overrides is None:
            candidate_overrides = {}
        if (not isinstance(candidate_overrides,Mapping)
                or any(type(k) is not int or k not in self.strides for k in candidate_overrides)):
            raise ValueError("Candidate overrides must map existing integer feature strides to tensors")
        batch.validate()
        rgb = batch.rgb
        b, v, _, height, width = rgb.shape
        view_valid = batch.view_valid
        if batch.pixel_valid is not None:
            rgb = torch.where(batch.pixel_valid[:,:,None],rgb,0)
        # Exclude padding from feature batch-normalization.
        active_ids = view_valid.flatten().nonzero().flatten()
        levels = self.extract(rgb.flatten(0,1).index_select(0,active_ids))
        interval = (batch.bounds[:,1] - batch.bounds[:,0]).float() / self.base_depth_count
        stages = []
        previous = None
        for stride, count, ratio, regularize in zip(
            self.strides,self.depths,self.interval_ratios,self.regularize
        ):
            active = levels[stride]
            _, c, h, w = active.shape
            if (c,(h,w)) != (self.extract.channels[stride],
                              ((height+stride-1)//stride,(width+stride-1)//stride)):
                raise ValueError(f"Feature tensor violates the declared stride-{stride} grid or channels")
            feat = active.new_zeros((b*v,c,h,w)).index_copy(0,active_ids,active).reshape(b,v,c,h,w)
            if stride in candidate_overrides:
                z = candidate_overrides[stride]
                raw = z[0] if isinstance(z,tuple) and len(z)==2 else z
                if (not isinstance(raw,torch.Tensor) or raw.ndim not in (2,4)
                        or raw.shape[1] < 2 or raw.device != rgb.device or not raw.is_floating_point()):
                    raise ValueError("Candidate override needs at least two floating-point slots on the batch device")
                count = raw.shape[1]
            else:
                z = self.sample(batch.bounds,count,(h,w),previous,(interval,ratio),stride)
            # Plugin axes can supply a separate validity tensor for padded/invalid slots.
            if isinstance(z,tuple):
                z, proposal_valid = z
            else:
                proposal_valid = torch.ones_like(z,dtype=torch.bool)
            if (not isinstance(proposal_valid,torch.Tensor) or proposal_valid.shape != z.shape
                    or proposal_valid.dtype != torch.bool or proposal_valid.device != z.device):
                raise ValueError("Candidate validity must be a Boolean mask on the candidate grid")
            if z.shape == (b,count):
                z = z[:,:,None,None].expand(-1,-1,h,w)
                proposal_valid = proposal_valid[:,:,None,None].expand_as(z)
            if z.shape != (b,count,h,w) or proposal_valid.shape != z.shape or proposal_valid.dtype != torch.bool:
                raise ValueError("Candidate and validity contract mismatch")
            # Invalid candidate values never propagate into matching or depth readout.
            proposal_valid = proposal_valid & z.isfinite() & (z > 0)
            z = torch.where(proposal_valid,z.float(),0)
            if ((z[:,1:] <= z.cummax(1).values[:,:-1]) & proposal_valid[:,1:]).any():
                raise ValueError("Valid candidates must be strictly ascending in camera-Z")
            with torch.autocast(device_type=rgb.device.type,enabled=False):
                K = scale_intrinsics(batch.K.float(),1/stride,1/stride)
            T = batch.world_to_camera
            # Padded entries need not supply calibrated matrices or images.
            K = torch.where(view_valid[:,:,None,None],K,K[:,:1])
            T = torch.where(view_valid[:,:,None,None],T,T[:,:1])
            pixels = None if batch.pixel_valid is None else batch.pixel_valid[...,::stride,::stride]
            ref = feat[:,0,:,None].expand(-1,-1,count,-1,-1)
            volume = self.volume(VolumeInput(feat,z,K,T,view_valid,proposal_valid,pixels))
            expected = (b,v-1,count,h,w)
            if (not isinstance(volume,WarpedVolume) or volume.support.shape != expected
                    or volume.support.dtype != torch.bool or volume.support.device != rgb.device
                    or volume.sources.shape != (b,v-1,c,count,h,w)
                    or volume.sources.device != rgb.device or not volume.sources.is_floating_point()):
                raise ValueError("Cost volume builder returned an incompatible source grid or mask")
            support = volume.support & view_valid[:,1:,None,None,None] & proposal_valid[:,None]
            if pixels is not None:
                support = support & pixels[:,0,None,None]
            warped = torch.where(support[:,:,None],volume.sources,0)
            evidence = self.match(ref.float(),warped,self.groups)
            if evidence.shape != (b,v-1,self.evidence_channels[stride],count,h,w):
                raise ValueError("Matching result violates declared evidence channels")
            cost = self.aggregate(ref,evidence,support,view_valid[:,1:])
            if cost.shape != (b,self.cost_channels[stride],count,h,w):
                raise ValueError("Aggregation result violates declared cost channels")
            valid = support.any(1)
            logits = regularize(cost,valid).float()
            if logits.shape != valid.shape:
                raise ValueError("Regularizer must return logits on the candidate grid")
            probability = readout.masked_probability(logits,valid)
            usable = valid.any(1)
            depth = torch.where(usable,self.regress(probability,z),0)
            confidence = torch.where(usable,self.confidence(probability),0)
            diagnostics = torch.where(support[:,:,None],evidence,0) if self.retain_evidence else None
            previous = StagePrediction(
                stride,K,z,valid,support,logits,probability,depth,confidence,proposal_valid,diagnostics,
                feat if self.retain_evidence else None,cost if self.retain_evidence else None,
            )
            stages.append(previous)

        size = (height,width)
        mask = previous.candidate_valid.any(1).float()
        mass = resample_map(mask,size,previous.stride,1)
        # Keep output invalid where the nearest native anchor has no support.
        iy = (torch.arange(height,device=rgb.device)/previous.stride).round().long().clamp_max(mask.shape[-2]-1)
        ix = (torch.arange(width,device=rgb.device)/previous.stride).round().long().clamp_max(mask.shape[-1]-1)
        valid = mask[:,iy[:,None],ix].bool()
        if batch.pixel_valid is not None:
            valid = valid & batch.pixel_valid[:,0]
        depth = resample_map(previous.depth,size,previous.stride,1) / mass.clamp_min(1e-6)
        confidence = resample_map(previous.confidence,size,previous.stride,1) / mass.clamp_min(1e-6)
        return Prediction(torch.where(valid,depth,0),torch.where(valid,confidence,0),tuple(stages))


@register("model", "mvsnet")
def mvsnet(*, depths=(192,), feature="mvs_cnn", hypothesis="uniform", matching="identity",
           aggregation="variance", regularizer="costregnet", regression="soft_argmin", **options):
    return PlaneSweepNet(
        strides=(4,),depths=depths,interval_ratios=(1,),feature=feature,hypothesis=hypothesis,
        matching=matching,aggregation=aggregation,regularizer=regularizer,regression=regression,**options,
    )


@register("model", "casmvsnet")
def casmvsnet(*, depths=(48,32,8), interval_ratios=(4,2,1), feature="fpn",
              hypothesis="cascade", matching="identity", aggregation="variance",
              regularizer="costregnet", regression="soft_argmin", **options):
    return PlaneSweepNet(
        strides=(4,2,1),depths=depths,interval_ratios=interval_ratios,feature=feature,
        hypothesis=hypothesis,matching=matching,aggregation=aggregation,
        regularizer=regularizer,regression=regression,**options,
    )


@register("model", "ucsnet")
def ucsnet(*, depths=(64,32,8), feature="ucs_unet", hypothesis="ucs_uncertainty",
           matching="identity", aggregation="variance", regularizer="costregnet",
           regression="soft_argmin", **options):
    return PlaneSweepNet(
        strides=(4,2,1),depths=depths,interval_ratios=(1,1,1),feature=feature,
        hypothesis=hypothesis,matching=matching,aggregation=aggregation,
        regularizer=regularizer,regression=regression,**options,
    )


def build_model(name, **options):
    """A registered model can implement any graph accepting MVSBatch and returning Prediction."""
    return resolve("model",name)(**options)
