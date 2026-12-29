import argparse
import csv
import json
import sys
from pathlib import Path
from . import adapters
from .benchmark import compare,fit,load_config,metrics,read_cloud,run
from .registry import REGISTRY
from .scene import demo_scene


def catalog():
    with Path(__file__).with_name('catalog.csv').open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def main(argv=None):
    from .model_cli import COMMANDS, main as model_main

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in COMMANDS:
        return model_main(argv[0], argv[1:])
    p=argparse.ArgumentParser(prog="mvslib")
    sub=p.add_subparsers(dest='task',required=True)
    for command in sorted(COMMANDS):
        sub.add_parser(command, help="See the model-platform command help")
    sub.add_parser('modules')
    c=sub.add_parser('papers')
    c.add_argument('query',nargs='?',default='')
    d=sub.add_parser('demo')
    d.add_argument('folder',type=Path)
    d.add_argument('--seed',type=int,default=0)
    for name in ('fit','run','fuse','compare'):
        q=sub.add_parser(name)
        q.add_argument('scene',type=Path)
        q.add_argument('out',type=Path)
        if name=='compare':
            q.add_argument('configs',type=Path,nargs='+')
        else:q.add_argument('--config',type=Path)
        if name!='fit':
            q.add_argument('--reference',type=Path,required=name=='compare')
        if name=='fuse':
            q.add_argument('--pair-file',type=Path)
    geometry=sub.add_parser('inspect-geometry',help="Inspect sparse XYZ and fixed-camera provenance")
    geometry.add_argument('scene',type=Path)
    geometry.add_argument('--unit',required=True,choices=('m','cm','mm'))
    geometry.add_argument('--sparse-manifest',type=Path)
    e=sub.add_parser('evaluate')
    e.add_argument('cloud',type=Path)
    e.add_argument('reference',type=Path)
    u=sub.add_parser('upstream')
    u.add_argument('model',choices=['casmvsnet','mvsformer++','gmce'])
    for key in ['repo','scene','out','weights','scene-list','upstream','branch']:
        u.add_argument('--'+key,type=Path,required=key in ('repo','scene','out','weights'))
    u.add_argument('--python',default=sys.executable)
    u.add_argument('--execute',action='store_true')
    a=p.parse_args(argv)
    if a.task=='modules':
        result={k:sorted(v) for k,v in REGISTRY.items()}
    elif a.task=='papers':
        result=[r for r in catalog() if a.query.lower() in ' '.join(r.values()).lower()]
    elif a.task=='demo':
        demo_scene(a.folder,a.seed)
        result={'scene':str(a.folder),'seed':a.seed}
    elif a.task=='fit':
        result=fit(a.scene,load_config(a.config),a.out)
    elif a.task=='inspect-geometry':
        from .geometry_inputs import inspect_sparse_geometry, scene_identity
        result=(inspect_sparse_geometry(a.scene,a.sparse_manifest,unit=a.unit)
                if a.sparse_manifest else dict(unit=a.unit,camera_inputs=scene_identity(a.scene)))
    elif a.task=='evaluate':
        result=metrics(read_cloud(a.cloud),read_cloud(a.reference))[0]
    elif a.task=='compare':
        result=compare(a.scene,a.out,a.reference,a.configs)
    elif a.task=='upstream':
        result=adapters.plan(a.model,a.repo,a.scene,a.out,a.weights,python=a.python,
                             scene_list=a.scene_list,upstream=a.upstream,branch=a.branch)
        if a.execute: adapters.launch(result)
    else:
        result=run(a.scene,a.out,load_config(a.config),a.reference,getattr(a,'pair_file',None),a.task=='fuse')[0]
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
