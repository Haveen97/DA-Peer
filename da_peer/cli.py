"""Command-line training for the full DA-Peer model only."""
import argparse
import json
import platform
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import sklearn
import torch
from .config import DATASET_SLUGS, EXTRA, RECIPE, SPLIT_SEED, CAP, BATCH, STEPS, WARM, LR, MIN_LR
from .data import load_ton, load_unsw, load_iot, validate_and_fingerprint
from .extra_data import prepare
from .training import fit_one
from .plots import confusion_figure

CORE = [('TON-IoT','multiclass'),('UNSW-NB15','binary'),('IoT-23','binary')]
PAPER = CORE + [(d,t) for d in EXTRA for t in ('binary','multiclass')]
METRICS = ['Accuracy','Macro_F1','ROC_AUC']
SCORES = ['Accuracy','Macro_Precision','Macro_Recall','Macro_F1','Weighted_F1','ROC_AUC','Balanced_Accuracy','FPR','FNR','Average_Precision','Normal_F1','Attack_F1']


def resolve_root(base, name):
    slug=DATASET_SLUGS[name]
    for candidate in (base/name, base/slug, base/slug.split('/')[-1]):
        if candidate.is_dir(): return candidate
    raise FileNotFoundError(f'Cannot find {name} under {base}; use --dataset-root for a single dataset.')


def export_tables(rows, out):
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'results_fraction.csv',index=False)
    percent=frame.copy()
    for c in SCORES:
        if c in percent: percent[c]*=100
    percent.to_csv(out/'results_percent.csv',index=False,float_format='%.8f')
    summary=percent.groupby(['Dataset','Task'],sort=False)[METRICS].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(out/'multi_seed_mean_sd_percent.csv',index=False,float_format='%.8f')
    table=[]
    for (name,task),g in percent.groupby(['Dataset','Task'],sort=False):
        for metric in METRICS:
            vals=g[metric]; item={'Dataset':name,'Task':task,'Metric':metric}
            item.update({f'Seed {int(r.Seed)}':float(getattr(r,metric)) for r in g.itertuples()})
            item['Mean ± SD']=f'{vals.mean():.2f} ± {vals.std(ddof=1):.2f}' if len(vals)>1 else f'{vals.mean():.2f} (n=1)'
            table.append(item)
    pd.DataFrame(table).to_csv(out/'table9_ready_to_paste.csv',index=False,float_format='%.2f')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--dataset',choices=DATASET_SLUGS)
    group.add_argument('--suite',choices=['core','paper'])
    parser.add_argument('--task',choices=['binary','multiclass'],help='Required for a single NF-v3 or CICIDS dataset; fixed for the core datasets.')
    parser.add_argument('--data-root',type=Path,default=Path('data'))
    parser.add_argument('--dataset-root',type=Path,help='Direct path for one dataset.')
    parser.add_argument('--output',type=Path,required=True,help='New or empty output folder; avoids mixing runs.')
    parser.add_argument('--seeds',nargs='+',type=int,default=[31])
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--epochs',type=int,help='Override for debugging; not the paper recipe.')
    parser.add_argument('--max-rows',type=int,default=500000,help='Uniform sample cap for NF-v3/CICIDS; 0 = full data.')
    args=parser.parse_args(argv)
    if len(set(args.seeds))!=len(args.seeds) or any(s<0 or s>=2**32 for s in args.seeds): parser.error('Seeds must be unique integers in [0, 2**32).')
    if args.epochs is not None and args.epochs<1: parser.error('--epochs must be positive')
    if args.max_rows!=0 and args.max_rows<100: parser.error('--max-rows must be 0 or >=100')
    if args.suite:
        if args.task or args.dataset_root: parser.error('--task/--dataset-root require --dataset')
        runs=CORE if args.suite=='core' else PAPER
    else:
        fixed=dict(CORE).get(args.dataset)
        if fixed and args.task and fixed!=args.task: parser.error(f'{args.dataset} uses {fixed} in this release')
        task=fixed or args.task
        if task is None: parser.error('--task is required for this dataset')
        runs=[(args.dataset,task)]
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): parser.error('CUDA is not available')
    torch.set_num_threads(2)
    out=args.output
    if out.exists() and any(out.iterdir()): parser.error('Output directory must be empty; choose a fresh path')
    out.mkdir(parents=True,exist_ok=True)
    settings=dict(seeds=args.seeds,split_seed=SPLIT_SEED,device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,runs=runs,epoch_override=args.epochs,max_rows=args.max_rows,iot_capture_cap=CAP,batch=BATCH,steps=STEPS,warmup=WARM,lr=LR,min_lr=MIN_LR,recipes=RECIPE,debug_or_nondefault=args.epochs is not None or args.max_rows!=500000)
    (out/'experiment.json').write_text(json.dumps(settings,indent=2))
    rows=[]
    for name,task in runs:
        root=args.dataset_root or resolve_root(args.data_root,name)
        folder=out/name/task; prep=folder/'data_audit'; prep.mkdir(parents=True)
        loader={'TON-IoT':load_ton,'UNSW-NB15':load_unsw,'IoT-23':load_iot}.get(name)
        d=loader(root,prep) if loader else prepare(name,root,prep,task,args.max_rows or None)
        digest=validate_and_fingerprint(d,prep)
        cfg=dict(RECIPE[name]);
        if args.epochs is not None: cfg['epochs']=args.epochs
        for seed in args.seeds:
            dest=folder/f'seed_{seed}'; dest.mkdir()
            row=fit_one(name,d,seed,dest,device,recipe=cfg)
            row.update(Task=task,Data_SHA256=digest)
            (dest/'metrics.json').write_text(json.dumps(row,indent=2))
            confusion_figure(dest/'test_predictions.npz',dest/'confusion_matrix')
            rows.append(row); export_tables(rows,out)
            print(json.dumps({k:row[k] for k in ('Dataset','Task','Seed','Accuracy','Macro_F1','ROC_AUC','Params')},indent=2))
        del d
    print(f'Completed {len(rows)} training runs. Results: {out.resolve()}')
    return 0
