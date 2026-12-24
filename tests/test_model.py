import numpy as np
import torch
from da_peer import DAPeer
from da_peer.data import pack_sequences, validate_and_fingerprint
from da_peer.extra_data import safe_split
from da_peer.training import fit_one
from da_peer.evaluation import evaluate


def test_parameter_counts_and_shape():
    for C in (2,10,15,24):
        model=DAPeer(num_classes=C)
        assert sum(p.numel() for p in model.parameters())==1434+15*C
        out=model(torch.randn(2,4,32),torch.randn(2,4,16),torch.ones(2,4),torch.ones(2,4,dtype=torch.bool))
        assert out.shape==(2,4,C) and torch.isfinite(out).all()


def test_causality_and_padding():
    torch.manual_seed(31); model=DAPeer().eval()
    x=torch.randn(1,6,32); s=torch.randn(1,6,16); dt=torch.ones(1,6); v=torch.ones(1,6,dtype=torch.bool)
    with torch.no_grad():
        a=model(x,s,dt,v); x[:,3:]+=100; s[:,3:]-=100; dt[:,3:]+=100
        b=model(x,s,dt,v)
        torch.testing.assert_close(a[:,:3],b[:,:3]); v[:,1]=False
        a=model(x,s,dt,v); x[:,1]+=100; s[:,1]+=100; b=model(x,s,dt,v)
        torch.testing.assert_close(a[:,2:],b[:,2:])


def test_scored_once():
    b,m=pack_sequences([np.arange(130)])
    assert np.array_equal(b[m],np.arange(130)) and b.shape[1]==64
    assert (b[1,:16]==np.arange(32,48)).all()


def test_rare_split():
    y=np.repeat(np.arange(3),[3,5,120]); sp,_=safe_split(y,31)
    assert all(len(np.unique(y[i]))==3 for i in sp.values())
    assert np.array_equal(np.sort(np.concatenate(list(sp.values()))),np.arange(len(y)))


def test_training_smoke(tmp_path):
    torch.set_num_threads(2); rng=np.random.default_rng(31); n=96; y=np.arange(n)%2
    d=dict(x=rng.normal(size=(n,32)).astype('float32'),s=rng.normal(size=(n,16)).astype('float32'),dt=np.ones(n,dtype='float32'),y=y,C=2,classes=['normal','attack'],packs={k:pack_sequences([np.arange(a,b)]) for k,a,b in [('train',0,64),('val',64,80),('test',80,96)]})
    validate_and_fingerprint(d,tmp_path)
    r=fit_one('IoT-23',d,31,tmp_path,torch.device('cpu'),recipe=dict(epochs=1,patience=20,scheduler='cosine',checkpoint='auc',early_stop='either'))
    assert r['Params']==1464 and r['Test_samples']==16
    with np.load(tmp_path/'test_predictions.npz') as p:
        m,_=evaluate(p['y_true'],p['prob'],2)
    assert m['Macro_F1']==r['Macro_F1'] and (tmp_path/'best.pt').is_file()
