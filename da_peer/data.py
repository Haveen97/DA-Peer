"""Core benchmark loaders and split-local sequence construction."""
from pathlib import Path
import re, csv, hashlib, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from .config import SPLIT_SEED, CAP, STEPS, WARM, K

def display(frame):
    print(frame.to_string(index=False))

def pack_sequences(groups):
    blocks, score = [], []
    for seq in groups:
        seq = np.asarray(seq, dtype=np.int64)
        for start in range(0,len(seq),STEPS):
            left = max(0,start-WARM)
            ids = seq[left:start+STEPS]
            blocks.append(np.pad(ids,(0,STEPS+WARM-len(ids)),constant_values=-1))
            score.append((np.arange(STEPS+WARM)>=start-left)&(np.arange(STEPS+WARM)<len(ids)))
    if not blocks: raise ValueError('Empty split')
    return np.stack(blocks), np.stack(score)

def locate(root, filename):
    if not root.exists(): raise FileNotFoundError(f'Attach Kaggle dataset: {root}')
    found = list(root.rglob(filename))
    if len(found) != 1: raise FileNotFoundError(f'Expected one {filename} in {root}, found {found}')
    return found[0]

def onehot(series, vocab):
    s = series.to_numpy()
    parts = [s == v for v in vocab]
    return np.stack(parts + [~np.logical_or.reduce(parts)], axis=1).astype(np.float32)

def numeric32(df, cols):
    a = df[cols].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    ok = np.isfinite(a) & (a >= 0)
    return np.concatenate([np.log1p(np.where(ok,a,0)).clip(0,32)/8, ~ok],axis=1).astype(np.float32)

def load_ton(root, folder):
    path=locate(root,'train_test_network.csv')
    df=pd.read_csv(path).dropna(subset=['type']).reset_index(drop=True)
    le=LabelEncoder(); y=le.fit_transform(df['type'].astype(str)).astype(np.int64)
    assert len(le.classes_)==10, f'Expected 10 classes; got {len(le.classes_)}'
    tr,tmp=train_test_split(np.arange(len(df)),test_size=.30,random_state=SPLIT_SEED,stratify=y)
    va,te=train_test_split(tmp,test_size=.50,random_state=SPLIT_SEED,stratify=y[tmp])
    numeric=['duration','src_pkts','dst_pkts','src_bytes','dst_bytes','src_ip_bytes','dst_ip_bytes','missed_bytes']
    cat=lambda name,vocab:onehot(df[name].fillna('__MISSING__').astype(str).str.lower(),vocab)
    x=np.concatenate([numeric32(df,numeric),cat('proto',['tcp','udp','icmp']),
        cat('conn_state',['s0','sf','rej','rsto','rstr','s1','oth']),cat('service',['dns','http','ssl'])],axis=1)
    peers,codes=np.unique(df.dst_ip.fillna('__MISSING__').astype(str).to_numpy(),return_inverse=True)
    s=np.stack([sign_signature(p,SPLIT_SEED) for p in peers])[codes]
    splits={'train':tr,'val':va,'test':te}; packs={}
    for key,ids in splits.items():
        local=df.iloc[ids]
        packs[key]=pack_sequences([ids[np.asarray(pos)] for pos in local.groupby('src_ip',sort=False,dropna=False).indices.values()])
    manifest=pd.DataFrame({'row':np.arange(len(df)),'label':y})
    manifest['split']=np.select([np.isin(np.arange(len(y)),tr),np.isin(np.arange(len(y)),va)],['train','val'],default='test')
    manifest.to_csv(folder/'row_manifest.csv.gz',index=False,compression='gzip')
    (folder/'split_policy.json').write_text(json.dumps(dict(source=str(path),method='stratified 70/15/15',split_seed=SPLIT_SEED,time='dt=0',history='source host, original split-index order',signature='SHAKE256 fixed signs'),indent=2))
    return dict(x=x,s=s,dt=np.zeros(len(y),np.float32),y=y,C=10,classes=le.classes_.tolist(),packs=packs,shuffle_train=False)

def load_unsw(root, folder):
    train_path=locate(root,'UNSW_NB15_training-set.csv')
    test_path=locate(root,'UNSW_NB15_testing-set.csv')
    trdf=pd.read_csv(train_path); tedf=pd.read_csv(test_path)
    if (len(trdf),len(tedf))==(82332,175341):
        train_path,test_path=test_path,train_path; trdf,tedf=tedf,trdf
        print('Swapped filenames to match published UNSW partition sizes.')
    if (len(trdf),len(tedf))!=(175341,82332):
        raise ValueError(f'Unexpected partition sizes: {len(trdf)}, {len(tedf)}. Verify source; no automatic random split.')
    print('Train pool:',train_path,len(trdf),'| Test:',test_path,len(tedf))
    ntrain = len(trdf)
    df = pd.concat([trdf,tedf],ignore_index=True)
    y = pd.to_numeric(df['label'],errors='coerce').to_numpy()
    if not np.isin(y,[0,1]).all(): raise ValueError('Invalid UNSW labels')
    y=y.astype(np.int64)
    tr, va = train_test_split(np.arange(ntrain),test_size=.15,random_state=SPLIT_SEED,stratify=y[:ntrain])
    te=np.arange(ntrain,len(df))
    numcols=['dur','sbytes','dbytes','spkts','dpkts','sttl','dttl','rate']
    proto=df.proto.fillna('').astype(str).str.lower().str.strip()
    state=df.state.fillna('').astype(str).str.upper().str.strip()
    svc=df.service.fillna('').astype(str).str.lower().str.strip().replace({'https':'http'})
    x=np.concatenate([numeric32(df,numcols),onehot(proto,['tcp','udp','icmp']),
        onehot(state,['FIN','INT','CON','REQ','RST','ACC','CLO']),onehot(svc,['http','dns','ftp'])],axis=1)
    dstcols=['dbytes','dpkts','dttl','dload','dloss','dinpkt','djit','dwin','dtcpb','dmean',
             'response_body_len','ct_dst_ltm','ct_dst_sport_ltm','ct_dst_src_ltm','ct_srv_dst']
    a=df[dstcols].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    a=np.log1p(np.maximum(np.where(np.isfinite(a),a,0),0)).astype(np.float32)
    mu=a[tr].mean(0); sd=a[tr].std(0); sd[sd<1e-6]=1
    proj=np.random.default_rng(SPLIT_SEED).normal(0,1/np.sqrt(len(dstcols)),(len(dstcols),K)).astype(np.float32)
    s=np.tanh(np.clip((a-mu)/sd,-5,5)@proj).astype(np.float32)
    # No real timestamps or source hosts in the pre-partitioned files.
    # Randomize pseudo-histories independently per split; avoid label-correlated row-ID ordering.
    splits={'train':tr,'val':va,'test':te}; packs={}
    for key,ids in splits.items():
        seed={'train':SPLIT_SEED,'val':2026,'test':2027}[key]
        packs[key]=pack_sequences([np.random.default_rng(seed).permutation(ids)])
        b,m=packs[key]
        assert np.array_equal(np.sort(b[m]),np.sort(ids)) and np.isin(b[b>=0],ids).all()
    assert len(te)==82332 and len(tr)+len(va)==175341
    assert np.array_equal(np.sort(np.concatenate(list(splits.values()))),np.arange(len(y)))
    dt=np.zeros(len(df),np.float32)
    meta=pd.DataFrame({'source_file':np.where(np.arange(len(df))<ntrain,train_path.name,test_path.name),'row_id':df.id,'label':y})
    meta['split']=np.select([np.isin(np.arange(len(y)),tr),np.isin(np.arange(len(y)),va)],['train','val'],default='test')
    meta.to_csv(folder/'row_manifest.csv.gz',index=False,compression='gzip')
    summary=pd.DataFrame([dict(split=k,rows=len(ix),normal=int((y[ix]==0).sum()),attack=int((y[ix]==1).sum()),timed=0,untimed=len(ix)) for k,ix in splits.items()]); display(summary); summary.to_csv(folder/'split_counts.csv',index=False)
    policy=dict(train_file=str(train_path),test_file=str(test_path),train_pool_rows=ntrain,test_rows=len(te),validation_fraction=.15,order='train reshuffled each epoch with shared fixed schedule across training seeds; validation/test fixed random order',time_mode='zero',destination_signature='fixed projection of destination-side statistics; no peer IP',mean=mu.tolist(),std=sd.tolist(),projection=proj.tolist(),destination_columns=dstcols,official_reference='https://research.unsw.edu.au/projects/unsw-nb15-dataset',verification='published row counts, not byte-level provenance')
    (folder/'split_policy.json').write_text(json.dumps(policy,indent=2))
    assert x.shape==(len(y),32) and s.shape==(len(y),16) and np.isfinite(x).all() and np.isfinite(s).all()
    return dict(x=x,s=s,dt=dt,y=y,C=2,classes=['normal','attack'],packs=packs,shuffle_train=True,checkpoint='auc')

IOT_SPLITS = {'train':[6,7,9,12,13,14,15,17,18,20,21,22],
              'val':[5,11,16,23], 'test':[1,2,3,4,8,10,19]}

def norm(s): return re.sub(r'[^a-z0-9]+','_',s.strip().lower()).strip('_')
def sign_signature(peer, seed):
    h=hashlib.shake_256(f'{seed}|{peer}'.encode()).digest((K+7)//8)
    return 2*np.unpackbits(np.frombuffer(h,dtype=np.uint8))[:K].astype(np.float32)-1

def load_iot_file(path,cid):
    with path.open(encoding='utf-8-sig') as f: line=f.readline()
    sep=max([',','\t',';'],key=lambda v:len(next(csv.reader([line],delimiter=v))))
    cols=pd.read_csv(path,sep=sep,nrows=0).columns
    names={norm(c):c for c in cols}
    numcols=['duration','orig_pkts','resp_pkts','orig_bytes','resp_bytes','orig_ip_bytes','resp_ip_bytes','missed_bytes']
    needed=numcols+['ts','id_orig_h','id_resp_h','proto','conn_state','service']
    label=next((names[k] for k in ['label','binary_label','label_detailed_label','tunnel_parents_label_detailed_label'] if k in names),None)
    missing=set(needed)-names.keys()
    if missing or label is None: raise ValueError(f'{path}: missing {missing} or label; columns={list(cols)}')
    rename={names[k]:k for k in needed}; rename[label]='label'
    df=pd.read_csv(path,sep=sep,nrows=CAP,usecols=list(rename),dtype=str,keep_default_na=False).rename(columns=rename)
    df['row']=np.arange(len(df)); ts=pd.to_numeric(df.ts,errors='coerce'); dur=pd.to_numeric(df.duration,errors='coerce')
    good_dur=np.isfinite(dur)&dur.ge(0)
    df['end']=ts+dur.where(good_dur,0)
    lab=df.label.str.lower(); a=lab.str.contains(r'\bmalicious\b'); b=lab.str.contains(r'\bbenign\b')
    df['y']=np.where(a^b,a.astype(int),-1)
    usable=np.isfinite(df.end)&~df.id_orig_h.isin(['','-','(empty)'])&~df.id_resp_h.isin(['','-','(empty)'])
    audit=dict(capture=cid,read=len(df),excluded=int((~usable).sum()),duration_fallback=int((usable&~good_dur).sum()))
    df=df.loc[usable].sort_values(['id_orig_h','end','row']).reset_index(drop=True)
    x=np.concatenate([numeric32(df,numcols),onehot(df.proto.str.lower(),['tcp','udp','icmp']),
        onehot(df.conn_state,['S0','SF','REJ','RSTO','RSTR','S1','OTH']),onehot(df.service.str.lower(),['dns','http','ssl'])],axis=1)
    codes,peers=pd.factorize(df.id_resp_h)
    if not len(peers): raise ValueError(f'No usable rows in {path}')
    s=np.stack([sign_signature(p,SPLIT_SEED+cid) for p in peers])[codes]
    dt=df.groupby('id_orig_h',sort=False).end.diff().fillna(0).to_numpy(np.float32)
    y=df.y.to_numpy(np.int64)
    audit.update(used=len(y),normal=int((y==0).sum()),attack=int((y==1).sum()),unknown=int((y<0).sum()))
    return df,x,s,dt,y,audit

def load_iot(root, folder):
    if not root.exists(): raise FileNotFoundError(f'Attach {root}')
    files={}
    for p in root.rglob('*.csv'):
        m=re.fullmatch(r'dataset(\d+)\.csv',p.name,re.I)
        if m:
            cid=int(m[1])
            if cid in files: raise ValueError(f'Duplicate capture {cid}')
            files[cid]=p
    if set(files)!=set(range(1,24)): raise ValueError(f'Expected dataset1.csv ... dataset23.csv; found {sorted(files)}')
    split_for={cid:k for k,ids in IOT_SPLITS.items() for cid in ids}
    assert len(split_for)==23 and sum(map(len,IOT_SPLITS.values()))==23
    xs,ss,dts,ys,metas,audits=[],[],[],[],[],[]
    groups={k:[] for k in IOT_SPLITS}; offset=0
    for cid,p in sorted(files.items()):
        df,x,s,dt,y,audit=load_iot_file(p,cid); key=split_for[cid]
        xs.append(x); ss.append(s); dts.append(dt); ys.append(y)
        groups[key].extend([r+offset for r in df.groupby('id_orig_h',sort=False).indices.values()])
        metas.append(pd.DataFrame({'capture':cid,'row_id':df.row,'label':y}))
        audit['split']=key; audits.append(audit); offset+=len(y)
        print(p.name,key,audit['used'],flush=True)
    d=dict(x=np.concatenate(xs),s=np.concatenate(ss),dt=np.concatenate(dts),y=np.concatenate(ys),
           packs={k:pack_sequences(v) for k,v in groups.items()},meta=pd.concat(metas,ignore_index=True),
           audit=pd.DataFrame(audits),preprocess=dict(cap=CAP,capture_split=IOT_SPLITS,signature_seed=SPLIT_SEED))
    d['C']=2; d['classes']=['normal','attack']; d['shuffle_train']=False
    d['audit'].to_csv(folder/'capture_audit.csv',index=False)
    d['meta'].assign(split=d['meta'].capture.map(split_for)).to_csv(folder/'row_manifest.csv.gz',index=False,compression='gzip')
    (folder/'split_policy.json').write_text(json.dumps(d['preprocess'],indent=2))
    return d

def validate_and_fingerprint(d,folder):
    n=len(d['y']); C=d['C']; y=d['y']; all_ids=[]; summary=[]
    assert d['x'].shape==(n,32) and d['s'].shape==(n,16) and d['dt'].shape==(n,)
    assert np.isfinite(d['x']).all() and np.isfinite(d['s']).all() and np.isfinite(d['dt']).all() and (d['dt']>=0).all()
    h=hashlib.sha256()
    def update(a):
        a=np.ascontiguousarray(a); h.update(str((a.shape,a.dtype)).encode()); h.update(memoryview(a).cast('B'))
    for a in (d['x'],d['s'],d['dt'],y): update(a)
    h.update(json.dumps(d['classes']).encode())
    for key,(b,m) in d['packs'].items():
        scored=b[m]; assert len(scored)==len(np.unique(scored)); assert np.isin(b[b>=0],scored).all()
        valid_y=y[scored]; valid_y=valid_y[valid_y>=0]
        assert np.array_equal(np.unique(valid_y),np.arange(C)), f'{key}: missing class'
        all_ids.append(scored); h.update(key.encode()); update(b); update(m)
        summary.append(dict(split=key,rows=len(scored),labeled_rows=len(valid_y),unknown_rows=len(scored)-len(valid_y),blocks=len(b)))
    assert np.array_equal(np.sort(np.concatenate(all_ids)),np.arange(n))
    pd.DataFrame(summary).to_csv(folder/'split_summary.csv',index=False); display(pd.DataFrame(summary))
    digest=h.hexdigest(); (folder/'prepared_data_sha256.txt').write_text(digest)
    return digest
