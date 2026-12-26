"""Import a local, compatible author checkpoint into the MVSlib inference format."""

import argparse
from pathlib import Path

import torch

from mvslib.benchmark import digest, save_json
from mvslib.neural.author_cascade import CAS_REVISION, cascade_state_dict
from mvslib.neural.config import load_config, model_spec
from mvslib.neural.engine import _save_checkpoint
from mvslib.neural.models import build_model
from mvslib.neural.legacy_cascade import LEGACY_SHA256, load_legacy_cascade


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--sha256",help="Expected SHA-256 of the author artifact")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    name,options = model_spec(config)
    if name != "casmvsnet_author":
        parser.error("This converter supports the pinned CasMVSNet FPN architecture")
    sha = digest(args.checkpoint)
    if args.sha256 is not None and sha != args.sha256.lower():
        raise ValueError("Author checkpoint digest mismatch")
    model = build_model(name,**options)
    if sha == LEGACY_SHA256:
        payload = load_legacy_cascade(args.checkpoint.read_bytes())
    else:
        payload = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(cascade_state_dict(payload,model),strict=True)
    record = dict(author_revision=CAS_REVISION,author_checkpoint_sha256=sha,
                  options=options,checkpoint_purpose="inference")
    args.out.mkdir(parents=True,exist_ok=False)
    _save_checkpoint(args.out/"model.ckpt",dict(
        format=1,spec=(name,options),model=model.state_dict(),provenance=record,
    ))
    save_json(args.out/"import.json",{**record,"checkpoint_sha256":digest(args.out/"model.ckpt")})


if __name__ == "__main__":
    main()
