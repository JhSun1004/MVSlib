"""Render aligned point-cloud errors from a fixed, calibrated camera."""

import argparse
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from mvslib.benchmark import read_cloud
from mvslib.scene import read_camera, UNIT_TO_METRES


def render(points, K, T, size, reference, scale, cap, rgb=None):
    width, height = size
    xyz = points @ T[:3,:3].T + T[:3,3]
    front = xyz[:,2] > 0
    xyz = xyz[front]
    pixel = xyz @ K.T
    uv = np.rint(pixel[:,:2]/pixel[:,2:]).astype(np.int64)
    valid = ((uv>=0) & (uv<[width,height])).all(axis=1)
    uv, z = uv[valid], xyz[valid,2]
    point_ids = np.flatnonzero(front)[valid]
    # Sort by depth inside each pixel and retain the nearest visible point.
    index = uv[:,1]*width+uv[:,0]
    order = np.lexsort((z,index))
    _, first = np.unique(index[order],return_index=True)
    visible = order[first]
    frame = np.zeros((height*width,3),dtype=np.uint8)
    frame_rgb = np.zeros_like(frame) if rgb is not None else None
    errors = np.full(height*width,np.nan,dtype=float)
    if len(visible):
        # Only visible z-buffer winners contribute to the rendered error map.
        error = reference.query(points[point_ids[visible]])[0] * scale
        distance = np.clip(error/cap,0,1)
        colors = np.column_stack((255*distance,220*(1-distance),210*(1-distance))).astype(np.uint8)
        frame[index[visible]] = colors
        errors[index[visible]] = error
        if frame_rgb is not None:
            frame_rgb[index[visible]] = rgb[point_ids[visible]]
    error_view = Image.fromarray(frame.reshape(height,width,3))
    rgb_view = Image.fromarray(frame_rgb.reshape(height,width,3)) if frame_rgb is not None else None
    return error_view,rgb_view,errors.reshape(height,width)


def _failure_tiles(errors, cap, tile=32):
    valid = np.isfinite(errors)
    above = valid & (errors > cap)
    rows = []
    h,w = errors.shape
    for y in range(0,h,tile):
        for x in range(0,w,tile):
            stop_y,stop_x = min(y+tile,h),min(x+tile,w)
            area = np.s_[y:stop_y,x:stop_x]
            hits = int(above[area].sum())
            if hits:
                rows.append(dict(yx=[y,x],size=[stop_y-y,stop_x-x],
                                 above=hits,visible=int(valid[area].sum())))
    rows.sort(key=lambda row:(-row["above"],row["yx"]))
    return dict(threshold_mm=cap,visible=int(valid.sum()),above=int(above.sum()),worst_tiles=rows[:3])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera",type=Path,required=True)
    p.add_argument("--image-size",nargs=2,type=int,required=True,metavar=("WIDTH","HEIGHT"))
    p.add_argument("--cloud",nargs=2,action="append",required=True,metavar=("LABEL","PATH"))
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--unit",choices=UNIT_TO_METRES,default="mm")
    p.add_argument("--cap-mm",type=float,default=10.)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rgb-out",type=Path)
    p.add_argument("--failures",type=Path)
    args=p.parse_args()
    if min(args.image_size)<1 or not np.isfinite(args.cap_mm) or args.cap_mm<=0:
        p.error("Expected positive image dimensions and a finite error cap")
    K,T,_=read_camera(args.camera)
    scale=UNIT_TO_METRES[args.unit]*1000
    reference=cKDTree(read_cloud(args.reference))
    width,height=args.image_size
    zoom=max(1,(208+width-1)//width)
    panel_width,panel_height=width*zoom,height*zoom
    canvas=Image.new("RGB",(panel_width*len(args.cloud),panel_height+42),(20,26,34))
    text=ImageDraw.Draw(canvas)
    rgb_canvas=Image.new("RGB",canvas.size,(20,26,34)) if args.rgb_out else None
    rgb_text=ImageDraw.Draw(rgb_canvas) if rgb_canvas is not None else None
    failures=[]
    for i,(label,path) in enumerate(args.cloud):
        points,rgb=read_cloud(path,colors=True) if args.rgb_out else (read_cloud(path),None)
        view,rgb_view,errors=render(points,K,T,args.image_size,reference,scale,args.cap_mm,rgb)
        if args.failures:
            failures.append(dict(arm=label,**_failure_tiles(errors,args.cap_mm)))
        panel_x=i*panel_width
        canvas.paste(view.resize((panel_width,panel_height),Image.Resampling.NEAREST),(panel_x,42))
        text.text((panel_x+6,5),label,fill="white")
        text.text((panel_x+6,22),f"Nearest-surface error 0 to {args.cap_mm:g} mm",fill="white")
        if rgb_canvas is not None:
            rgb_canvas.paste(rgb_view.resize((panel_width,panel_height),Image.Resampling.NEAREST),(panel_x,42))
            rgb_text.text((panel_x+6,5),label,fill="white")
            rgb_text.text((panel_x+6,22),"Observed point-cloud RGB",fill="white")
    with args.out.open("xb") as f:
        canvas.save(f,format="PNG")
    if args.rgb_out:
        with args.rgb_out.open("xb") as f:
            rgb_canvas.save(f,format="PNG")
    if args.failures:
        with args.failures.open("x") as f:
            json.dump(dict(width=width,height=height,tile_size=32,arms=failures),f,indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
