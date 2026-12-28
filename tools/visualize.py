"""Render an actual calibrated RGB, metric depth and confidence PNG triptych."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--prediction",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--range-mm",nargs=2,type=float)
    p.add_argument("--confidence-range",nargs=2,type=float,metavar=("LOW","HIGH"))
    args = p.parse_args()
    with Image.open(args.image) as img:
        rgb = img.convert("RGB")
    with np.load(args.prediction,allow_pickle=False) as maps:
        z,confidence = maps["z_mm"],maps["confidence"]
    if z.shape != rgb.size[::-1] or confidence.shape != z.shape:
        raise ValueError("RGB and exported maps must share their calibrated pixel grid")
    valid = (z > 0) & np.isfinite(z) & np.isfinite(confidence)
    if not valid.any():
        raise ValueError("No valid depth pixels to visualize")
    if args.range_mm:
        lo,hi = args.range_mm
        if not np.isfinite([lo,hi]).all() or lo >= hi:
            raise ValueError("Provide an ascending finite display range")
    else:
        lo,hi = np.percentile(z[valid],[2,98])
        hi = max(hi,lo+1e-3)
    normalized = np.clip((np.where(valid,z,lo)-lo)/(hi-lo),0,1)
    stops = np.array([[31,49,119],[12,129,156],[97,196,137],[247,231,89]])
    color = np.stack([np.interp(normalized,np.linspace(0,1,len(stops)),c) for c in stops.T],-1)
    depth = Image.fromarray(np.where(valid[...,None],color,0).astype(np.uint8))
    if args.confidence_range is not None:
        conf_lo,conf_hi = args.confidence_range
    else:
        conf_lo = min(0.,float(confidence[valid].min()))
        conf_hi = max(1.,float(confidence[valid].max()))
    if not np.isfinite([conf_lo,conf_hi]).all() or conf_lo>=conf_hi:
        raise ValueError("Provide an ascending finite confidence display range")
    norm_conf=np.clip((np.where(valid,confidence,conf_lo)-conf_lo)/(conf_hi-conf_lo),0,1)
    values = np.rint(255 * norm_conf).astype(np.uint8)
    conf = Image.fromarray(values).convert("RGB")
    width,height = rgb.size
    canvas = Image.new("RGB",(3*width+32,height+47),(13,22,36))
    draw = ImageDraw.Draw(canvas)
    for index,(image,title) in enumerate(zip(
        (rgb,depth,conf),
        ("Calibrated RGB",f"Depth {lo:.0f}–{hi:.0f} mm",f"Confidence score {conf_lo:.3g}–{conf_hi:.3g}"),
    )):
        x = 8+index*(width+8)
        canvas.paste(image,(x,30))
        draw.text((x,9),title,fill=(235,242,249))
    with args.out.open("xb") as f:
        canvas.save(f,format="PNG")


if __name__ == "__main__":
    main()
