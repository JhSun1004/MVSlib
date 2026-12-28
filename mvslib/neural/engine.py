"""Single-device training, prediction and common reconstruction."""

import json
import math
from pathlib import Path
from time import perf_counter
from types import FunctionType

import numpy as np
import torch

from .. import __version__
from ..benchmark import digest, save_json, write_ply
from ..core import Config as CPUConfig
from ..registry import resolve as resolve_cpu
from .config import model_spec
from .datasets import CalibratedScene, DTUTrainingScan, fusion_views_mm
from . import losses  # Register built-in training objectives.
from .models import PlaneSweepNet, build_model
from .registry import component_contract, resolve


def _device(device):
    device = torch.device(device)
    if device.type not in {"cpu","cuda"}:
        raise ValueError("Use CPU or CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    return device


def _stats(model, device):
    return dict(
        device=str(device),
        torch_version=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters()),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    )


def _save_checkpoint(path, state):
    pending = path.with_suffix(".tmp")
    torch.save(state,pending)
    pending.replace(path)


def _optimizer_groups(model, frozen, groups):
    """Assign parameter path prefixes to explicit Adam learning-rate groups."""
    if not isinstance(frozen,list) or not isinstance(groups,list):
        raise ValueError("freeze and parameter_groups must be lists")
    named = dict(model.named_parameters())

    def select(prefix):
        if not isinstance(prefix,str) or not prefix:
            raise ValueError("Expected a nonempty parameter prefix")
        matches = {name for name in named if name == prefix or name.startswith(prefix+".")}
        if not matches:
            raise ValueError(f"No parameters match {prefix!r}")
        return matches

    disabled = set().union(*(select(prefix) for prefix in frozen))
    for name in disabled:
        named[name].requires_grad_(False)
    available = {n for n,p in named.items() if p.requires_grad}
    selected = set()
    result = []
    for group in groups:
        if not isinstance(group,dict) or set(group) != {"prefix","lr"}:
            raise ValueError("Each parameter group requires prefix and lr")
        lr = group["lr"]
        names = select(group["prefix"])
        if (type(lr) not in (int,float) or not math.isfinite(lr) or lr <= 0
                or not names <= available or names & selected):
            raise ValueError("Parameter groups require positive rates and disjoint trainable parameters")
        selected.update(names)
        result.append(dict(params=[p for n,p in named.items() if n in names],lr=lr))
    defaults = available-selected
    if defaults:
        result.append(dict(params=[p for n,p in named.items() if n in defaults]))
    if not result:
        raise ValueError("Optimizer has no trainable parameters")
    return result


def train(config, roots, out, *, device="cpu", resume=None, event_sink=None):
    out = Path(out)
    device = _device(device)
    seed = config.get("seed",0)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Seed must be a nonnegative 63-bit integer")
    torch.manual_seed(seed)
    roots = tuple(Path(root) for root in roots)
    if not roots or len({root.resolve() for root in roots}) != len(roots):
        raise ValueError("Supply distinct labeled training scenes or a DTU training root")
    data = dict(config.get("data",{}))
    if data.get("dataset") == "dtu_train":
        data.pop("dataset")
        scans = data.pop("scans",None)
        if len(roots) != 1 or not isinstance(scans,list) or not scans or len(scans) != len(set(scans)):
            raise ValueError("DTU training requires one root and an explicit list of distinct scans")
        scenes = [DTUTrainingScan(roots[0],scan,**data) for scan in scans]
    else:
        scenes = [CalibratedScene(root,supervised=True,**data) for root in roots]
    manifest = [s.inputs for s in scenes]
    examples = [(scene,i) for scene in scenes for i in range(len(scene))]
    name, options = model_spec(config)
    model = build_model(name,**options).to(device)
    training = dict(config.get("training",{}))
    steps = training.pop("steps",100)
    lr = training.pop("lr",.001)
    amp = training.pop("amp",False)
    save_every = training.pop("save_every",100)
    capture_step_stats = training.pop("capture_step_stats",False)
    if (type(steps) is not int or steps < 1 or type(save_every) is not int or save_every < 1
            or not math.isfinite(lr) or lr <= 0 or type(amp) is not bool
            or type(capture_step_stats) is not bool):
        raise ValueError("Invalid training budget, learning rate or AMP config")
    if amp and device.type != "cuda":
        raise ValueError("This engine enables mixed-precision training on CUDA")
    train_spec = (name,options,seed,lr,amp,dict(training),config.get("data",{}))
    plugins = config.get("plugin_sources",{})
    objective = resolve("loss",training.pop("loss","masked_depth"))
    groups = _optimizer_groups(model,training.pop("freeze",[]),training.pop("parameter_groups",[]))
    optimizer = torch.optim.Adam(groups,lr=lr)
    scaler = torch.amp.GradScaler("cuda",enabled=amp)
    start = 0
    history = []
    if resume is not None:
        saved = torch.load(resume,map_location="cpu",weights_only=True)
        if saved["spec"] != train_spec or saved["inputs"] != manifest or saved.get("plugins",{}) != plugins:
            raise ValueError("Resume requires identical model, training settings and input bytes")
        start, history = saved["step"],saved["history"]
        if start >= steps:
            raise ValueError("Set training.steps above the checkpoint step")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            if saved["cuda_rng"] is None:
                raise ValueError("CUDA resume requires a CUDA checkpoint")
            torch.cuda.set_rng_state(saved["cuda_rng"],device)
        elif saved["cuda_rng"] is not None:
            raise ValueError("Exact continuation of a CUDA checkpoint requires CUDA")
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"config.json",{**config,"seed":seed})
    save_json(out/"inputs.json",manifest)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    model.train()
    order = None
    first_update = None
    for step in range(start,steps):
        epoch, position = divmod(step,len(examples))
        if position == 0 or order is None:
            order = torch.randperm(len(examples),generator=torch.Generator().manual_seed(seed+epoch)).tolist()
        scene, index = examples[order[position]]
        batch = scene[index].to(device)
        optimizer.zero_grad(set_to_none=True)
        if capture_step_stats and step == start:
            _synchronize(device)
            step_start = perf_counter()
        with torch.autocast(device_type=device.type,enabled=amp,dtype=torch.float16):
            prediction = model(batch)
        loss, abs_error, count = objective(batch,prediction,**training)
        if not count.item():
            raise ValueError(f"No supervised reference pixels for view {scene.refs[index]}")
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Training loss became non-finite")
        scaler.scale(loss).backward()
        first = capture_step_stats and step == start
        if first:
            scaler.unscale_(optimizer)
            grads = [(name,p) for name,p in model.named_parameters() if p.grad is not None]
            magnitudes = [(name,float(p.grad.float().norm())) for name,p in grads]
            if not magnitudes or not all(math.isfinite(norm) for _,norm in magnitudes):
                raise FloatingPointError("Non-finite first-step gradients")
            sample_weights = {name:p.detach().clone() for (name,p),(_,norm) in zip(grads,magnitudes) if norm > 0}
            first_update = dict(
                rgb_shape=list(batch.rgb.shape),depth_shape=list(prediction.depth.shape),
                views=batch.view_ids.cpu().tolist(),
                stage_logits_shapes=[list(s.logits.shape) for s in prediction.stages],
                grad_tensor_count=len(grads),
                grad_l2=math.sqrt(sum(norm*norm for _,norm in magnitudes)),
                input_bounds_m=batch.bounds.cpu().tolist(),
            )
        scaler.step(optimizer)
        scaler.update()
        if first:
            _synchronize(device)
            first_update.update(
                changed_tensors=sum(not torch.equal(sample_weights[n],p) for n,p in grads if n in sample_weights),
                synchronized_step_s=perf_counter()-step_start,
            )
            if not first_update["changed_tensors"]:
                raise RuntimeError("The first optimizer step changed no parameter")
            save_json(out/"first_update.json",first_update)
        history.append(dict(
            step=step+1, scene=scene.scan if isinstance(scene,DTUTrainingScan) else scene.root.name,
            ref=scene.refs[index], loss_m=loss.item(),
            depth_mae_mm=1000*abs_error.item()/count.item(), valid_pixels=count.item(),
        ))
        with (out/"steps.jsonl").open("a") as journal:
            journal.write(json.dumps(history[-1],allow_nan=False)+"\n")
        if event_sink is not None:
            event_sink(dict(history[-1]))
        if (step+1) % save_every == 0 or step+1 == steps:
            _save_checkpoint(out/"model.ckpt",dict(
                format=1, spec=train_spec, inputs=manifest, step=step+1, plugins=plugins,
                model=model.state_dict(), optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(), history=history, rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            ))
            save_json(out/"training.json",history)
    report = dict(
        software_version=__version__, model=name, seed=seed, steps=steps, initial_step=start,
        elapsed_s=perf_counter()-started, checkpoint_sha256=digest(out/"model.ckpt"),
        **_stats(model,device),
    )
    save_json(out/"run.json",report)
    return report


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


FROZEN_COMPONENTS = {
    "hypothesis":"sample","volume":"volume","matching":"match","aggregation":"aggregate",
    "regression":"regress","confidence":"confidence",
}


def prepare_frozen(model, scene, overrides, *, max_warp_cells):
    """Apply only function substitutions, with a shared nominal projection budget."""
    if not isinstance(model,PlaneSweepNet) or not isinstance(overrides,dict) or set(overrides)-set(FROZEN_COMPONENTS):
        raise ValueError("Frozen overrides support only native functions with compatible layouts")
    if type(max_warp_cells) is not int or max_warp_cells < 1:
        raise ValueError("Frozen experiments require a positive max_warp_cells")
    count=0
    grids=[]
    for ref,sources in scene.pairs.items():
        h,w=scene.views[ref].rgb.shape[:2]
        shapes=[(depth,(h+s-1)//s,(w+s-1)//s) for s,depth in zip(model.strides,model.depths)]
        grids.append(shapes)
        count+=len(sources)*sum(d*y*x for d,y,x in shapes)
    if count>max_warp_cells:
        raise ValueError(f"Nominal warp budget exceeded before forward: {count} > {max_warp_cells}")
    for kind,name in overrides.items():
        function=resolve(kind,name)
        if not isinstance(function,FunctionType):
            raise ValueError(f"Frozen {kind} override must be a registered function")
        if kind in ("matching","aggregation"):
            layout,channels=component_contract(kind,name)
            if layout!=model.evidence_layout:
                raise ValueError(f"Frozen {kind} override changes the declared representation")
            for stride in model.strides:
                features=model.extract.channels[stride]
                evidence=model.evidence_channels[stride]
                actual = channels(features,model.groups) if kind=="matching" else channels(evidence,features)
                expected = evidence if kind=="matching" else model.cost_channels[stride]
                if actual != expected:
                    raise ValueError(f"Frozen {kind} override changes its stage channels")
        setattr(model,FROZEN_COMPONENTS[kind],function)
    return count,grids


def infer(config, root, out, checkpoint, *, device="cpu", frozen_overrides=None, max_warp_cells=None, profile_flops=False):
    out = Path(out)
    device = _device(device)
    scene = CalibratedScene(root,**config.get("data",{}))
    name, options = model_spec(config)
    model = build_model(name,**options).to(device)
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    enrollment = state.get("plugins",{})
    active = config.get("plugin_sources",{})
    frozen = frozen_overrides is not None
    plugins_match = all(active.get(k)==v for k,v in enrollment.items()) if frozen else enrollment==active
    if tuple(state["spec"][:2]) != (name,options) or not plugins_match:
        raise ValueError("Checkpoint architecture or enrolled plugin differs from the inference config")
    if frozen and any(
        key in state["model"] and value.dtype != state["model"][key].dtype
        for key,value in model.state_dict().items()
    ):
        raise ValueError("Frozen inference requires the checkpoint tensor dtypes")
    model.load_state_dict(state["model"],strict=True)
    if frozen:
        budget,grids = prepare_frozen(model,scene,frozen_overrides,max_warp_cells=max_warp_cells)
    model.eval()
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"config.json",config)
    save_json(out/"inputs.json",scene.inputs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seconds = 0.
    refs = []
    wall_start = perf_counter()
    with torch.inference_mode():
        for i, ref in enumerate(scene.refs):
            batch = scene[i].to(device)
            _synchronize(device)
            started = perf_counter()
            result = model(batch)
            if frozen and [tuple(s.logits.shape[1:]) for s in result.stages] != grids[i]:
                raise ValueError("Frozen intervention changed the nominal stage grid")
            _synchronize(device)
            elapsed = perf_counter()-started
            seconds += elapsed
            depth = result.depth[0].cpu().numpy()*1000
            confidence = result.confidence[0].cpu().numpy()
            if not np.isfinite(depth).all() or not np.isfinite(confidence).all():
                raise FloatingPointError(f"Non-finite predictions in view {ref}")
            np.savez_compressed(out/f"{ref:08d}.npz",z_mm=depth,confidence=confidence)
            refs.append(dict(
                ref=ref,sources=scene.pairs[ref],seconds=elapsed,valid_pixels=int((depth>0).sum()),
                rgb_shape=list(batch.rgb.shape),depth_shape=list(result.depth.shape),
                stage_logits_shapes=[list(s.logits.shape) for s in result.stages],
            ))
    report = dict(
        software_version=__version__, model=name, views=refs, inference_s=seconds,
        checkpoint_sha256=digest(checkpoint), scene_wall_s=perf_counter()-wall_start, **_stats(model,device),
    )
    if frozen:
        if any(not torch.equal(value.detach().cpu(),state["model"][key]) for key,value in model.state_dict().items()):
            raise ValueError("Frozen intervention mutated checkpoint tensors")
        report.update(frozen=True,frozen_overrides=frozen_overrides,nominal_warp_cells=budget,
                      max_warp_cells=max_warp_cells)
    if profile_flops:
        from torch.utils.flop_counter import FlopCounterMode

        # Profiling runs separately to preserve the measured forward time and peak.
        with torch.inference_mode(), FlopCounterMode(display=False) as counts:
            model(scene[0].to(device))
        report["flops_profile"] = dict(
            counted_flops=int(counts.get_total_flops()), reference=refs[0]["ref"],
            rgb_shape=refs[0]["rgb_shape"], method="torch_flop_counter_supported_ops_only",
        )
    save_json(out/"run.json",report)
    return report


def fuse(config, root, predictions, out):
    out, predictions = Path(out), Path(predictions)
    scene = CalibratedScene(root,**config.get("data",{}))
    observed = json.loads((predictions/"inputs.json").read_text())
    previous_data = json.loads((predictions/"config.json").read_text()).get("data",{})
    if observed != scene.inputs or previous_data != config.get("data",{}):
        raise ValueError("Prediction provenance does not match the requested scene and preprocessing")
    depths = {}
    for ref, view in scene.views.items():
        with np.load(predictions/f"{ref:08d}.npz",allow_pickle=False) as maps:
            depth, confidence = maps["z_mm"],maps["confidence"]
        if (depth.shape != view.rgb.shape[:2] or confidence.shape != depth.shape
                or not np.isfinite(depth).all() or not np.isfinite(confidence).all()):
            raise ValueError(f"Invalid prediction shape or values for {ref}")
        depths[ref] = depth,confidence
    parameters = dict(config.get("fusion",{}))
    fusion = parameters.pop("method","consistent")
    parameters.setdefault("votes",1)
    parameters.setdefault("sources",max(map(len,scene.pairs.values())))
    backend = parameters.pop("backend","reference")
    views = fusion_views_mm(scene)
    start = perf_counter()
    if backend == "reference":
        protocol = "mvs_common_fusion_mm"
        cfg = CPUConfig(fusion=fusion,**parameters)
        xyz, rgb = resolve_cpu("fusion",fusion)(views,scene.pairs,depths,cfg)
    elif backend == "plugin":
        protocol = component_contract("fusion",fusion)
        if not isinstance(protocol,str) or not protocol or protocol == "mvs_common_fusion_mm":
            raise ValueError("A fusion plugin must declare its own protocol identifier")
        xyz, rgb = resolve("fusion",fusion)(views,scene.pairs,depths,parameters)
    else:
        raise ValueError(f"Unknown fusion backend {backend}")
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape
            or not np.isfinite(xyz).all() or not np.isfinite(rgb).all()
            or (rgb < 0).any() or (rgb > 1).any()):
        raise ValueError("Fusion must return finite N×3 millimetre points and N×3 RGB in [0,1]")
    seconds = perf_counter()-start
    out.mkdir(parents=True,exist_ok=False)
    write_ply(out/"cloud.ply",xyz,rgb)
    save_json(out/"config.json",config)
    save_json(out/"inputs.json",scene.inputs)
    report = dict(
        mode=fusion, protocol=protocol, points=len(xyz), fusion_s=seconds,
        cloud_sha256=digest(out/"cloud.ply"),
    )
    save_json(out/"run.json",report)
    return report
