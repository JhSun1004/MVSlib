"""Pinned MVSFormer++ inference and stage interfaces, using user-supplied upstream code."""

import copy
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path, PosixPath
import subprocess
import sys

import torch
from torch import Tensor
from torch.nn import functional as F

from .geometry import scale_intrinsics

FORMER_REVISION = "bdd980cfbae9a863b5489e2ed973612b192d11a5"


class CheckpointConfig:
    """Inert holder for the author's serialized configuration state."""


def check_author_repo(repo,revision,tracked):
    repo = Path(repo).resolve()
    head = subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if head != revision:
        raise ValueError(f"Expected author repository revision {revision}")
    subprocess.run(["git","-C",str(repo),"diff","--quiet","HEAD","--",*tracked],check=True)
    untracked = subprocess.check_output(
        ["git","-C",str(repo),"ls-files","--others","--exclude-standard","--",*tracked],text=True,
    )
    if untracked.strip():
        raise ValueError("Expected a clean checkout in author source paths")
    return repo


def flash_layout_sdpa(q,k,v,*,dropout_p=0.,softmax_scale=None,causal=False):
    """Apply the author's BLHD attention contract using PyTorch SDPA."""
    values = F.scaled_dot_product_attention(
        q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
        dropout_p=dropout_p,scale=softmax_scale,is_causal=causal,
    )
    return values.transpose(1,2).contiguous()


def _flash_packed_sdpa(qkv,**options):
    return flash_layout_sdpa(*qkv.unbind(2),**options)


def load_former(repo,checkpoint,*,attention_backend="torch-sdpa"):
    repo = check_author_repo(repo,FORMER_REVISION,("models","config","base"))
    with torch.serialization.safe_globals([
        (CheckpointConfig,"base.parse_config.ConfigParser"),PosixPath,
    ]):
        saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    holder = saved["config"]
    config = holder if isinstance(holder,dict) else holder._config
    arch = config["arch"]
    options = copy.deepcopy(arch["args"])
    if options.get("model_type") != "DINOv2-base":
        raise ValueError(f"Unsupported MVSFormer++ author architecture {options.get('model_type')}")
    # The full checkpoint restores DINOv2. The constructor's optional separate
    # pre-initialization is redundant and can depend on a training machine path.
    options["vit_path"] = ""
    sys.path.insert(0,str(repo))
    try:
        attention = import_module("models.dino.layers.attention")
        if attention_backend == "torch-sdpa":
            attention.flash_attn_func = flash_layout_sdpa
            attention.flash_attn_qkvpacked_func = _flash_packed_sdpa
            attention.FLASH_AVAILABLE = True
        elif attention_backend != "flash-attn" or not attention.FLASH_AVAILABLE:
            raise RuntimeError("The requested upstream flash-attn backend is unavailable")
        cls = import_module("models.networks.DINOv2_mvsformer_model").DINOv2MVSNet
        model = cls(options)
    finally:
        sys.path.pop(0)
    state = {}
    ignored = []
    for key,value in saved["state_dict"].items():
        key = key.removeprefix("module.")
        if "pe_dict" in key:
            ignored.append(key)
            continue
        if key in state:
            raise ValueError(f"Duplicate author checkpoint key {key}")
        state[key] = value
    model.load_state_dict(state,strict=True)
    return model,dict(architecture="DINOv2MVSNet",normalized_key_count=len(state),positional_cache_keys=ignored,
                      stage_depth_counts=list(model.ndepths),inverse_depth=bool(model.inverse_depth),
                      attention_backend=attention_backend)


def _shared_author_inputs(batch, count, strides, normalized):
    """Convert calibrated metre tensors to authors' millimetre camera packages."""
    if batch.rgb.shape[0] != 1 or not batch.view_valid.all() or (
        batch.pixel_valid is not None and not batch.pixel_valid.all()
    ):
        raise ValueError("Author interface requires B=1 and complete unpadded image grids")
    rgb = batch.rgb.float()
    if normalized:
        mean = rgb.new_tensor([.485,.456,.406])[None,None,:,None,None]
        std = rgb.new_tensor([.229,.224,.225])[None,None,:,None,None]
        rgb = (rgb-mean)/std
    T_mm = batch.world_to_camera.float().clone()
    T_mm[:,:,:3,3] *= 1000
    calibrated = {}
    for i,stride in enumerate(strides,1):
        camera = torch.zeros_like(T_mm)
        camera[:,:,:3,:3] = scale_intrinsics(batch.K.float(),1/stride,1/stride)
        calibrated[f"stage{i}"] = torch.stack((T_mm,camera),dim=2)
    near,far = (batch.bounds.float()*1000).unbind(1)
    index = torch.arange(count,dtype=near.dtype,device=near.device)
    depth = near[:,None] + index[None]*(far-near)[:,None]/(count-1)
    return rgb,calibrated,depth


@dataclass(frozen=True)
class FormerStage:
    """Native-author stage fields. Candidate order is intentionally preserved."""

    stride: int
    candidates_mm: Tensor
    logits: Tensor
    probability: Tensor
    depth_mm: Tensor
    confidence: Tensor


def former_forward(model,batch,*,depth_count=192,temperature=(5.,5.,5.,1.),amp=False):
    if any(size % 64 for size in batch.rgb.shape[-2:]):
        raise ValueError("MVSFormer++ integration requires a 64-aligned calibrated RGB grid")
    strides = (8,4,2,1)
    rgb,cameras,depth = _shared_author_inputs(batch,depth_count,strides,True)
    with torch.autocast(device_type=rgb.device.type,dtype=torch.bfloat16,enabled=amp):
        output = model(rgb,cameras,depth,tmp=list(temperature))
    stages = []
    for i,stride in enumerate(strides,1):
        s = output[f"stage{i}"]
        stages.append(FormerStage(
            stride,s["depth_values"],s["prob_volume_pre"],s["prob_volume"],
            s["depth"],s["photometric_confidence"],
        ))
    return output["refined_depth"].float(),output["photometric_confidence"].float(),tuple(stages)
