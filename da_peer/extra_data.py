"""NetFlow v3 and CICIDS loaders; sampling and duplicate-control audits."""
import re, hashlib, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .data import pack_sequences, display
from .config import SPLIT_SEED, K
CHUNK = 100_000
CIC_FILE_VARIANT = 'plus'
CIC_MERGE_ATTEMPTED = False

def norm(x): return re.sub(r'[^a-z0-9]+','_',str(x).strip().lower()).strip('_')
# Each entry is a semantic feature with accepted header aliases (in priority order).
NF = [
 ('flow_duration_milliseconds',),('in_bytes',),('out_bytes',),('in_pkts',),('out_pkts',),
 ('protocol',),('tcp_flags',),('min_ttl',),('max_ttl',),('longest_flow_pkt',),('shortest_flow_pkt',),
 ('min_ip_pkt_len',),('max_ip_pkt_len',),('src_to_dst_second_bytes',),('dst_to_src_second_bytes',),('dst_to_src_avg_throughput',)]
CIC = [
 ('flow_duration',),('total_fwd_packet','total_fwd_packets','tot_fwd_pkts'),('total_bwd_packets','total_backward_packets','tot_bwd_pkts'),
 ('total_length_of_fwd_packet','total_length_of_fwd_packets','totlen_fwd_pkts'),('total_length_of_bwd_packet','total_length_of_bwd_packets','totlen_bwd_pkts'),
 ('fwd_packet_length_max','fwd_pkt_len_max'),('fwd_packet_length_min','fwd_pkt_len_min'),('fwd_packet_length_mean','fwd_pkt_len_mean'),
 ('bwd_packet_length_max','bwd_pkt_len_max'),('bwd_packet_length_min','bwd_pkt_len_min'),('bwd_packet_length_mean','bwd_pkt_len_mean'),
 ('flow_bytes_s','flow_byts_s'),('flow_packets_s','flow_pkts_s'),('flow_iat_mean',),('flow_iat_std',),('packet_length_mean','pkt_len_mean')]
SRC = ('ipv4_src_addr','src_ip_dec','src_ip','source_ip','id_orig_h','source_ip_address')
DST = ('ipv4_dst_addr','dst_ip_dec','dst_ip','destination_ip','id_resp_h','destination_ip_address')
def choose(cols, aliases): return next((x for x in aliases if x in cols),None)
def files_for(name, root, task):
    if not root.exists(): raise FileNotFoundError(f'Attach dataset: {root}')
    paths=sorted(p for p in root.rglob('*') if p.is_file() and p.name.lower().endswith(('.csv','.csv.gz')))
    if not paths: paths=sorted(root.rglob('*.parquet'))
    if not paths: raise FileNotFoundError(f'No CSV or parquet under {root}')
    if name == 'CICIDS-2017' and task == 'binary':
        selected = [p for p in paths if re.search(r'_plus(?=\.csv(?:\.gz)?$|\.parquet$)', p.name.lower())]
        if not selected: raise FileNotFoundError('No *_plus files')
        return selected
    if name == 'CICIDS-2017':
        if CIC_FILE_VARIANT not in ('plus','base'):
            raise ValueError('CIC_FILE_VARIANT must be plus or base')
        # Keep one variant per paired filename, not both. No assertion that
        # the files are exact duplicates; their shared provenance is uncertain.
        def key(p):
            return (str(p.parent), re.sub(r'_plus(?=\.csv(?:\.gz)?$|\.parquet$)', '', p.name.lower()))
        def is_plus(p):
            return bool(re.search(r'_plus(?=\.csv(?:\.gz)?$|\.parquet$)',p.name.lower()))
        groups={}
        for p in paths: groups.setdefault(key(p),[]).append(p)
        selected=[]
        for ps in groups.values():
            preferred=[p for p in ps if is_plus(p)==(CIC_FILE_VARIANT=='plus')]
            selected.append(sorted(preferred or ps)[0])
        skipped=sorted(set(paths)-set(selected))
        print('CIC file variant:',CIC_FILE_VARIANT,'| skipped paired variants:',[p.name for p in skipped])
        paths=sorted(selected)
    return paths

def chunks_for(path, cols):
    if path.suffix.lower()=='.parquet':
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(path).iter_batches(batch_size=CHUNK,columns=cols): yield b.to_pandas()
    else:
        yield from pd.read_csv(path,usecols=cols,chunksize=CHUNK,low_memory=False,encoding='utf-8-sig',encoding_errors='replace')

def headers(path):
    if path.suffix.lower()=='.parquet':
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).schema_arrow.names
    return list(pd.read_csv(path,nrows=0,encoding='utf-8-sig',encoding_errors='replace').columns)

def labels_of(f, name, task):
    if name.startswith('NF-'):
        binary=pd.to_numeric(f['label'],errors='coerce')
        ok=binary.isin([0,1])
        if task=='binary': return binary.map({0:'normal',1:'attack'}),ok
        a=f['attack'].astype('string').str.strip().str.lower()
        ok=ok & a.notna() & ~a.isin(['','nan','unknown','attack'])
        # Label remains the binary ground truth for normal/attack consistency.
        benign=a.isin(['benign','normal','0'])
        ok=ok & ((binary==0)==benign)
        return a.mask(benign,'normal'),ok
    a=f['label'].astype('string').str.strip().str.lower()
    ok=a.notna() & ~a.isin(['','label','nan','unknown','none','null'])
    benign=a.isin(['benign','normal','0','0.0'])
    if task=='binary': return pd.Series(np.where(benign,'normal','attack'),index=f.index),ok
    a=a.mask(benign,'normal')
    if CIC_MERGE_ATTEMPTED:
        a=a.str.replace(r' - attempted$', '',regex=True)
    return a,ok

def time_of(f,name):
    if name.startswith('NF-') and 'flow_end_milliseconds' in f:
        q=pd.to_numeric(f.flow_end_milliseconds,errors='coerce').to_numpy(float)
        return np.where(np.isfinite(q)&(q>0),q/1000,np.nan)
    if not name.startswith('NF-') and 'timestamp' in f and 'flow_duration' in f:
        a=f.timestamp.astype('string')
        # Avoid interpreting partial mm:ss timestamps as full dates.
        full=a.str.contains(r'\b(?:19|20)\d{2}\b',regex=True,na=False)
        t=pd.to_datetime(a.where(full),errors='coerce',dayfirst=True,utc=True)
        duration=pd.to_numeric(f.flow_duration,errors='coerce').to_numpy(float)
        ts=t.astype('int64').to_numpy(dtype=float)/1e9
        return np.where(t.notna().to_numpy()&np.isfinite(duration)&(duration>=0),ts+duration/1e6,np.nan)
    return np.full(len(f),np.nan)

def read_sample(name, root, task, max_rows):
    rng=np.random.default_rng(SPLIT_SEED); reservoir=None; audits=[]; mapping=[]
    for file_id,path in enumerate(files_for(name, root, task)):
        names=headers(path); lookup={norm(x):x for x in names}
        features=[choose(lookup,a) for a in (NF if name.startswith('NF-') else CIC)]
        if any(x is None for x in features):
            raise ValueError(f'{path.name}: missing expected feature aliases {[a for a,x in zip(NF if name.startswith("NF-") else CIC,features) if x is None]}. Available: {names}')
        if 'label' not in lookup or (name.startswith('NF-') and task=='multiclass' and 'attack' not in lookup): raise ValueError(f'Missing label columns: {path}')
        src,dst=choose(lookup,SRC),choose(lookup,DST)
        if dst is None: raise ValueError(f'{path.name}: destination IP absent; cannot reproduce DA-Peer destination signature. Columns: {names}')
        extra=[x for x in [src,dst,'label','attack','timestamp','flow_end_milliseconds'] if x in lookup]
        selected=list(dict.fromkeys(features+extra)); mapping.append(dict(file=str(path),features=features,source=src,destination=dst))
        read=kept=0
        for f in chunks_for(path,[lookup[x] for x in selected]):
            f=f.rename(columns=norm); n=len(f); y,ok=labels_of(f,name,task)
            dest=f[dst].astype('string').str.strip(); ok=ok & dest.notna() & ~dest.isin(['','nan','none','-'])
            vals=f[features].apply(pd.to_numeric,errors='coerce').to_numpy(np.float32)
            tm=time_of(f,name)
            host=f[src].astype('string').str.strip().fillna('') if src else pd.Series('',index=f.index)
            part=pd.DataFrame(vals,columns=[f'f{i}' for i in range(16)])
            part['y']=y.to_numpy(); part['host']=host.to_numpy(); part['dst']=dest.to_numpy(); part['time']=tm
            part['file']=file_id; part['row']=np.arange(read,read+n,dtype=np.int64); part['priority']=rng.random(n)
            good=ok.fillna(False).to_numpy(dtype=bool); part=part.loc[good]; read+=n; kept+=len(part)
            # Uniform priority reservoir: retain globally smallest independent random keys.
            if max_rows is not None and len(part)>max_rows: part=part.nsmallest(max_rows,'priority')
            reservoir=part if reservoir is None else pd.concat([reservoir,part],ignore_index=True)
            if max_rows is not None and len(reservoir)>max_rows: reservoir=reservoir.nsmallest(max_rows,'priority').reset_index(drop=True)
        audits.append(dict(file=str(path),read=read,eligible=kept,excluded=read-kept))
        print(path.name,'read:',read,'eligible:',kept,'reservoir:',len(reservoir),flush=True)
    if reservoir is None or not len(reservoir): raise ValueError('No usable rows')
    df=reservoir.sort_values(['file','row']).reset_index(drop=True).drop(columns='priority')
    return df,pd.DataFrame(audits),mapping

def signature(p):
    # Generate deterministic Rademacher destination signatures.
    raw=hashlib.shake_256(f'{SPLIT_SEED}|{p}'.encode()).digest(K//8)
    return 2*np.unpackbits(np.frombuffer(raw,dtype=np.uint8)).astype(np.float32)-1

def safe_split(y,seed):
    ids=np.arange(len(y)); expected=np.unique(y)
    try:
        tr,tmp=train_test_split(ids,test_size=.30,random_state=seed,stratify=y)
        va,te=train_test_split(tmp,test_size=.50,random_state=seed,stratify=y[tmp])
        if all(np.array_equal(np.unique(y[ix]),expected) for ix in (tr,va,te)):
            return {'train':tr,'val':va,'test':te},'standard_stratified'
    except ValueError:
        pass
    # Deterministic per-class allocation; at least one flow per split.
    # Classes with <3 rows must have been audited and excluded beforehand.
    rng=np.random.default_rng(seed); tr=[]; va=[]; te=[]
    for c in expected:
        ix=rng.permutation(np.flatnonzero(y==c)); n=len(ix)
        if n<3: raise ValueError('Cannot place a class with fewer than 3 records in all splits')
        nv=max(1,int(np.floor(.15*n+.5))); nt=max(1,int(np.floor(.15*n+.5)))
        assert nv+nt<n
        va.extend(ix[:nv]); te.extend(ix[nv:nv+nt]); tr.extend(ix[nv+nt:])
    splits={k:rng.permutation(np.asarray(v,dtype=np.int64)) for k,v in [('train',tr),('val',va),('test',te)]}
    assert np.array_equal(np.sort(np.concatenate(list(splits.values()))),ids)
    assert all(np.array_equal(np.unique(y[ix]),expected) for ix in splits.values())
    return splits,'per_class_minimum_one'

def prepare(name, root, folder, task, max_rows=500_000):
    df,audit,mapping=read_sample(name, root, task, max_rows)
    deduplicate = name == "CICIDS-2017" and task == "binary"
    if deduplicate: df = dedup_cic(df,folder)
    before=df.y.value_counts(); rare=before[before<3]
    if 'normal' in rare.index: raise ValueError('Too few normal rows')
    report=pd.DataFrame({'class':before.index,'sampled_rows':before.values,'excluded':before.index.isin(rare.index)})
    report['reason']=np.where(report.excluded,'fewer_than_3_rows_cannot_split','retained')
    report.to_csv(folder/'rare_class_audit.csv',index=False)
    if len(rare):
        print('Excluded classes (before splitting, fewer than 3 rows):',rare.to_dict())
        df=df.loc[~df.y.isin(rare.index)].reset_index(drop=True)
    else: print('No rare classes excluded')
    classes=['normal']+sorted(set(df.y)-{'normal'})
    if 'normal' not in set(df.y) or len(classes)<2: raise ValueError('Expected normal and attack rows')
    y=pd.Categorical(df.y,categories=classes).codes.astype(np.int64)
    counts=np.bincount(y,minlength=len(classes)); print(dict(zip(classes,counts.tolist())))
    ids=np.arange(len(y)); splits,split_method=safe_split(y,SPLIT_SEED)
    tr,va,te=(splits[k] for k in ('train','val','test'))
    if deduplicate:
        cross = {a+'_'+b: int(np.intersect1d(df.dup_group.to_numpy()[splits[a]],df.dup_group.to_numpy()[splits[b]]).size) for a,b in [('train','val'),('train','test'),('val','test')]}
        assert not any(cross.values())
        (folder/'duplicate_split_overlap.json').write_text(json.dumps(cross,indent=2))
    print('Split method:',split_method)
    (folder/'split_policy.json').write_text(json.dumps(dict(method=split_method,excluded_classes={str(k):int(v) for k,v in rare.items()},cic_file_variant=CIC_FILE_VARIANT if name=='CICIDS-2017' else None,cic_merge_attempted=CIC_MERGE_ATTEMPTED if name=='CICIDS-2017' else None),indent=2))
    raw=df[[f'f{i}' for i in range(16)]].to_numpy(np.float32); good=np.isfinite(raw)&(raw>=0)
    x=np.concatenate([np.log1p(np.where(good,raw,0)).clip(0,32)/8,~good],axis=1).astype(np.float32)
    dst_codes,peers=pd.factorize(df.dst); s=np.stack([signature(p) for p in peers])[dst_codes]
    dt=np.zeros(len(y),np.float32); packs={}; summaries=[]; timing=[]
    for key,ix in splits.items():
        assert np.array_equal(np.unique(y[ix]),np.arange(len(classes))), f'{key}: missing classes; increase max_rows or use binary task'
        # Source histories stay inside each partition AND input file; missing host -> singleton.
        host=df.host.iloc[ix].astype(str).to_numpy(); missing=np.isin(host,['','nan','none','-','<NA>'])
        host[missing]=[f'__singleton_{i}' for i in ix[missing]]
        fids=df.file.to_numpy()[ix]; times=df.time.to_numpy()[ix]
        frame=pd.DataFrame({'id':ix,'file':fids,'host':host,'time':times})
        groups=[]; real=0; untimed=0; rng=np.random.default_rng(SPLIT_SEED+{'train':1,'val':2,'test':3}[key])
        for _,g in frame.groupby(['file','host'],sort=False):
            a=g.id.to_numpy(); t=g.time.to_numpy(); mask=np.isfinite(t)
            if mask.any():
                ar=a[mask]; tt=t[mask]; order=np.lexsort((ar,tt)); ar=ar[order]; tt=tt[order]
                dt[ar]=np.diff(tt,prepend=tt[0]).astype(np.float32); groups.append(ar); real+=len(ar)
            if (~mask).any():
                ar=rng.permutation(a[~mask]); groups.append(ar); untimed+=len(ar)
        packs[key]=pack_sequences(groups)
        b,m=packs[key]; scored=b[m]; assert np.array_equal(np.sort(scored),np.sort(ix)) and np.isin(b[b>=0],ix).all()
        summaries.extend(dict(split=key,Class=c,Rows=int((y[ix]==j).sum())) for j,c in enumerate(classes))
        timing.append(dict(split=key,rows=len(ix),timed=real,untimed=untimed,blocks=len(b),missing_source=int(missing.sum())))
    audit.to_csv(folder/'input_audit.csv',index=False); pd.DataFrame(summaries).to_csv(folder/'split_counts.csv',index=False); pd.DataFrame(timing).to_csv(folder/'history_audit.csv',index=False)
    (folder/'feature_mapping.json').write_text(json.dumps(mapping,indent=2)); pd.DataFrame({'file':df.file,'row':df.row,'class':df.y}).assign(split=np.select([np.isin(ids,tr),np.isin(ids,va)],['train','val'],default='test')).to_csv(folder/'row_manifest.csv.gz',index=False,compression='gzip')
    if deduplicate:
        df[['file','row','dup_group']].to_csv(folder/'duplicate_groups.csv.gz',index=False,compression='gzip')
    display(pd.DataFrame(timing)); display(pd.DataFrame(summaries).pivot(index='Class',columns='split',values='Rows'))
    assert x.shape==(len(y),32) and s.shape==(len(y),16) and np.isfinite(dt).all()
    return dict(x=x,s=s,dt=dt,y=y,C=len(classes),classes=classes,packs=packs)

def cic_features(df):
    raw=df[[f'f{i}' for i in range(16)]].to_numpy(np.float32)
    good=np.isfinite(raw)&(raw>=0)
    return np.concatenate([np.log1p(np.where(good,raw,0)).clip(0,32)/8,~good],axis=1).astype(np.float32)

def dedup_cic(df,folder):
    # Conservative model-feature duplicate audit: same 32-D input + host + destination.
    # Exclude timestamps and file names from the key so matching flows across files
    # cannot cross splits. These are feature-equivalent rows, not necessarily identical packets.
    keys=pd.DataFrame(cic_features(df),columns=[f"x{i}" for i in range(32)])
    keys['host']=df.host.astype(str).to_numpy(); keys['dst']=df.dst.astype(str).to_numpy()
    # pandas exact grouping over all key columns, not a hash-only match.
    group=keys.groupby(list(keys.columns),sort=False,dropna=False).ngroup().to_numpy()
    stats=pd.DataFrame({'group':group,'y':df.y.to_numpy()}).groupby('group',sort=False).y.agg(['size','nunique'])
    conflict=np.isin(group,stats.index[stats['nunique']>1]); first=~pd.Series(group).duplicated().to_numpy()
    keep=~conflict & first
    report=dict(sampled_rows=len(df),duplicate_groups=int((stats['size']>1).sum()),
        duplicate_extra_rows=int(len(df)-len(stats)),conflicting_groups=int((stats['nunique']>1).sum()),
        conflicting_rows_excluded=int(conflict.sum()),same_label_duplicate_rows_removed=int((~conflict & ~first).sum()),
        retained_rows=int(keep.sum()),scope='sampled eligible plus rows, before split',
        key='32 transformed input features + source host + destination host; no label, time or file')
    (folder/'duplicate_audit.json').write_text(json.dumps(report,indent=2)); print('Duplicate audit:',report)
    out=df.loc[keep].reset_index(drop=True).copy(); out['dup_group']=group[keep]
    assert out.dup_group.is_unique
    return out
