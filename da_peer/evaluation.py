"""Batching, masked prediction and classification metrics (fraction units)."""
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score)
from .config import BATCH, STEPS, WARM

def batch_iter(pack,shuffle=False,seed=0):
    b,m=pack; lens=(b>=0).sum(1); rng=np.random.default_rng(seed)
    batches=[]
    for lo,hi in [(1,1),(2,4),(5,16),(17,32),(33,STEPS+WARM)]:
        ids=np.flatnonzero((lens>=lo)&(lens<=hi))
        if shuffle: rng.shuffle(ids)
        bs=BATCH*(4 if hi<=16 else 1)
        batches.extend(ids[i:i+bs] for i in range(0,len(ids),bs))
    if shuffle: rng.shuffle(batches)
    yield from batches

def get_batch(d,pack,ids,device):
    b,m=pack; rows=b[ids]; T=int((rows>=0).sum(1).max()); rows=rows[:,:T]
    valid=rows>=0; idx=rows.clip(0); take=valid&m[ids,:T]&(d['y'][idx]>=0)
    t=lambda a:torch.as_tensor(a,device=device)
    inputs=(t(d['x'][idx]),t(d['s'][idx]),t(d['dt'][idx]),t(valid))
    return inputs,t(take),t(d['y'][idx]),idx[take]


@torch.inference_mode()
def predict(model,d,pack):
    model.eval(); ids_all=[]; probs=[]
    for ids in batch_iter(pack):
        inp,take,_,idx=get_batch(d,pack,ids,next(model.parameters()).device)
        if len(idx):
            ids_all.append(idx); probs.append(model(*inp)[take].softmax(-1).cpu().numpy())
    ids=np.concatenate(ids_all); p=np.concatenate(probs); order=np.argsort(ids)
    return ids[order],p[order]

def auc(y,p,C):
    return roc_auc_score(y,p[:,1]) if C==2 else roc_auc_score(y,p,multi_class='ovr',average='macro',labels=np.arange(C))

def evaluate(y,p,C,threshold=.5):
    pred=(p[:,1]>=threshold).astype(int) if C==2 else p.argmax(1)
    labels=np.arange(C)
    m=dict(Accuracy=accuracy_score(y,pred),Macro_Precision=precision_score(y,pred,average='macro',labels=labels,zero_division=0),Macro_Recall=recall_score(y,pred,average='macro',labels=labels,zero_division=0),Macro_F1=f1_score(y,pred,average='macro',labels=labels,zero_division=0),Weighted_F1=f1_score(y,pred,average='weighted',zero_division=0),ROC_AUC=auc(y,p,C),MCC=matthews_corrcoef(y,pred),Balanced_Accuracy=balanced_accuracy_score(y,pred))
    if C==2:
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=labels).ravel(); m.update(FPR=fp/max(1,fp+tn),FNR=fn/max(1,fn+tp),Average_Precision=average_precision_score(y,p[:,1]),Normal_F1=f1_score(y,pred,pos_label=0,zero_division=0),Attack_F1=f1_score(y,pred,zero_division=0))
    return m,pred

def choose_threshold(y,p):
    # fixed, preregistered grid; evaluate only on validation
    grid=np.linspace(.001,.999,999)
    # efficiently calculate counts using sorted probabilities
    neg=np.sort(p[y==0]); pos=np.sort(p[y==1]); tn=np.searchsorted(neg,grid); fn=np.searchsorted(pos,grid)
    fp=len(neg)-tn; tp=len(pos)-fn
    macro=.5*(2*tp/np.maximum(1,2*tp+fp+fn)+2*tn/np.maximum(1,2*tn+fp+fn))
    candidates=np.flatnonzero(np.isclose(macro,macro.max(),atol=1e-12,rtol=0))
    return float(grid[candidates[np.argmin(abs(grid[candidates]-.5))]])
