"""Validation-selected training and per-run artifacts."""
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report
from .config import RECIPE, LR, MIN_LR, SPLIT_SEED
from .data import pack_sequences
from .model import DAPeer
from .evaluation import batch_iter, get_batch, predict, evaluate

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def fit_one(name,d,seed,folder,device,recipe=None,lr=LR):
    cfg = dict(RECIPE[name] if recipe is None else recipe)
    seed_all(seed); C=d['C']; model=DAPeer(num_classes=C).to(device)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params==1434+15*C
    tr,va=d['packs']['train'],d['packs']['val']
    yy=d['y'][tr[0][tr[1]]]; counts=np.bincount(yy[yy>=0],minlength=C); assert (counts>0).all()
    w=torch.tensor(counts.sum()/(C*counts),dtype=torch.float32,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'],eta_min=MIN_LR) if cfg['scheduler']=='cosine' else None
    best_values={'auc':-np.inf,'f1':-np.inf}; best_epochs={'auc':0,'f1':0}; best_state=None; hist=[]
    for epoch in range(1,cfg['epochs']+1):
        model.train(); losses=[]; nseen=0
        epoch_pack=pack_sequences([np.random.default_rng(SPLIT_SEED+10000+epoch).permutation(tr[0][tr[1]])]) if d.get('shuffle_train',False) else tr
        # Original TON training uses zero-based epoch in the minibatch seed.
        batch_seed=seed+epoch-(1 if name=='TON-IoT' else 0)
        for ids in batch_iter(epoch_pack,True,batch_seed):
            inp,take,target,_=get_batch(d,epoch_pack,ids,device)
            if not take.any(): continue
            opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(*inp)[take],target[take],weight=w)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step()
            size=int(take.sum()); nseen+=size; losses.append((float(loss.detach()),size))
        i,p=predict(model,d,va); met,_=evaluate(d['y'][i],p,C)
        values={'auc':met['ROC_AUC'],'f1':met['Macro_F1']}
        avg=float(np.mean([v for v,n in losses])) if name=='TON-IoT' else sum(v*n for v,n in losses)/max(nseen,1)
        hist.append(dict(epoch=epoch,loss=avg,val_macro_f1=values['f1'],val_auc=values['auc'],lr=opt.param_groups[0]['lr']))
        pd.DataFrame(hist).to_csv(folder/'history.csv',index=False)
        print(f'{name} | seed={seed} | {epoch:03d}/{cfg["epochs"]} | loss={avg:.5f} | val F1={values["f1"]:.5f} | val AUC={values["auc"]:.5f}',flush=True)
        for k,value in values.items():
            if value>best_values[k]+(0 if name=='TON-IoT' else 1e-8):
                best_values[k]=float(value); best_epochs[k]=epoch
                if k==cfg['checkpoint']:
                    best_state={k2:v.detach().cpu().clone() for k2,v in model.state_dict().items()}
                    torch.save(dict(model_state_dict=best_state,seed=seed,best_epoch=epoch,classes=d['classes'],selection=k),folder/'best.pt')
        if sched: sched.step()
        if cfg['early_stop']!='none':
            reference=max(best_epochs.values()) if cfg['early_stop']=='either' else best_epochs[cfg['checkpoint']]
            if epoch-reference>=cfg['patience']: break
    assert best_state is not None
    model.load_state_dict(best_state); model.eval()
    i,p=predict(model,d,d['packs']['test']); yt=d['y'][i]; met,pred=evaluate(yt,p,C)
    assert len(i)==len(np.unique(i)); assert len(i)==int((d['y'][d['packs']['test'][0][d['packs']['test'][1]]]>=0).sum())
    np.savez_compressed(folder/'test_predictions.npz',row_index=i,y_true=yt,prob=p,classes=np.array(d['classes']))
    pd.DataFrame(confusion_matrix(yt,pred,labels=np.arange(C)),index=d['classes'],columns=d['classes']).to_csv(folder/'confusion_matrix.csv')
    (folder/'classification_report.txt').write_text(classification_report(yt,pred,labels=np.arange(C),target_names=d['classes'],digits=6,zero_division=0))
    row=dict(Dataset=name,Seed=seed,Classes=C,Params=params,FP32_KiB=params*4/1024,Test_samples=len(yt),Best_epoch=best_epochs[cfg['checkpoint']],Epochs_run=epoch,Checkpoint=cfg['checkpoint'],Loss='weighted_ce',Decision='argmax' if C>2 else 'fixed_0.5',**{k:float(v) for k,v in met.items()})
    return row
