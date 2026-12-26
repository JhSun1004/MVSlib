"""Optional bridges to locally installed programs. No vendored models or weights."""
from pathlib import Path
import subprocess
import sys


def plan(model,repo,scene,out,weights,*,python=sys.executable,scene_list=None,upstream=None,branch=None):
    root,scene,out,weights=(Path(x).expanduser().resolve() for x in (repo,scene,out,weights))
    if out.exists():
        raise FileExistsError(out)
    if not weights.is_file() or not scene.is_dir():
        raise FileNotFoundError("Check model weights and input directory")
    if model=='gmce':
        if not (root/'gmce_mvs'/'__main__.py').is_file() or not upstream or not branch:
            raise ValueError("A compatible gmce_mvs install, upstream and branch are required")
        if not Path(upstream).is_dir() or not Path(branch).is_file():
            raise FileNotFoundError('Missing upstream or branch weights')
        args=[python,'-m','gmce_mvs','predict',scene,out,'--upstream',Path(upstream).resolve(),
              '--author-weights',weights,'--branch-weights',Path(branch).resolve(),'--protocol','calibrated']
    elif model in ('casmvsnet','mvsformer++'):
        if not (root/'test.py').is_file() or not scene_list:
            raise ValueError("Need upstream test.py directory and explicit scene list")
        scans=Path(scene_list).resolve()
        ids=scans.read_text().splitlines()
        if not ids or len(ids)!=len(set(ids)) or any(not name or name.strip()!=name or
                name in ('.','..') or Path(name).name!=name or not (scene/name).is_dir() for name in ids):
            raise ValueError("Expected unique local scene directory names")
        args=[python,'test.py','--testpath',scene,'--testlist',scans,'--outdir',out,
              '--interval_scale','1.06','--num_view','5','--numdepth','192','--batch_size','1',
              '--max_h','1152','--max_w','1536']
        if model=='casmvsnet':
            args+=['--dataset','dtu_yao_eval','--loadckpt',weights,'--filter_method','normal','--thres_view','2']
        else:
            args+=['--dataset','dtu','--resume',weights,'--filter_method','pcd']
    else:
        raise ValueError("Unknown adapter")
    return dict(cwd=str(root),argv=list(map(str,args)))


def launch(spec):
    return subprocess.run(spec['argv'],cwd=spec['cwd'],check=True,shell=False).returncode
