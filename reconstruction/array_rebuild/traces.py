"""Verified SLATE-PTP parser and explicitly reconstructed trace adapters.

Timestamp differences are taken as integers BEFORE conversion to float. No external
notebook code is executed. HMM adapters/network estimator are new implementations:
the manuscript does not fully specify their historical implementations.
"""
from collections import deque
from pathlib import Path
import csv
import hashlib
import json
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from .hmm import fit,fit_mixture
from .run import ROOT, OUT, dump, frame
from .statistics import summary

URL='https://zenodo.org/records/21770838/files/SLATE-PTP.zip?download=1'
MD5='40109ef71fd232f2679346bacbba1f5f'


def fetch():
    data=ROOT/'data';data.mkdir(exist_ok=True)
    archive=data/'SLATE-PTP.zip'
    if not archive.exists():urllib.request.urlretrieve(URL,archive)
    content=archive.read_bytes()
    if hashlib.md5(content).hexdigest()!=MD5:raise ValueError('Depositor MD5 mismatch')
    target=(data/'slate').resolve()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not (target/item.filename).resolve().is_relative_to(target):
                raise ValueError('Unsafe archive path')
        z.extractall(target)
    dump(data/'download_manifest.json',dict(url=URL,md5=MD5,sha256=hashlib.sha256(content).hexdigest()))
    return target/'data'


def load_directions(path):
    """Message-order causal pairing with most recently available opposite direction."""
    forward,reverse=None,None
    fwin,rwin=deque(maxlen=16),deque(maxlen=16)
    rows=[]
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['msg_type']=='sync' and row['t1'] and row['t2']:
                forward=int(row['t2'])-int(row['t1']);fwin.append(forward)
            elif row['msg_type']=='delay_req' and row['t3'] and row['t4']:
                reverse=int(row['t4'])-int(row['t3']);rwin.append(reverse)
            else:continue
            if forward is not None and reverse is not None:
                lucky=(min(fwin)-min(rwin))/2 if len(fwin)==16 and len(rwin)==16 else np.nan
                rows.append((int(row['seq_id']),forward,reverse,(forward-reverse)/2,lucky,row['msg_type']))
    return pd.DataFrame(rows,columns=['seq_id','forward','reverse','raw','lucky16','msg_type'])


def one_step(model,value,weights):
    prior=weights@model.P
    ll=np.log(np.maximum(prior,1e-300))-.5*(np.log(2*np.pi*model.var)+(value-model.mu)**2/model.var)
    posterior=np.exp(ll-ll.max());posterior/=posterior.sum()
    return posterior


def directional_adapter(df,split,iid=False):
    fmodel=fit_mixture if iid else fit
    models=[]
    for direction,msgtype in [('forward','sync'),('reverse','delay_req')]:
        vals=df.iloc[:split].loc[lambda x:x.msg_type==msgtype,direction].to_numpy(float)
        models.append(fmodel(np.ones(len(vals),dtype=bool),vals))
    weights=[m.stationary() for m in models]
    corrections=np.zeros(2)
    out=np.empty(len(df))
    for t,row in enumerate(df.itertuples(index=False)):
        k=0 if row.msg_type=='sync' else 1
        value=row.forward if k==0 else row.reverse
        weights[k]=one_step(models[k],value,weights[k])
        corrections[k]=weights[k]@(models[k].mu-models[k].mu[0])
        out[t]=((row.forward-corrections[0])-(row.reverse-corrections[1]))/2
    return out


def benchmark():
    data=fetch();rows=[];sync_rows=[];derived=[]
    files=sorted(data.glob('*.csv'))
    for i,path in enumerate(files,1):
        df=load_directions(path);split=int(.3*len(df));hold=df.iloc[split:]
        causal=directional_adapter(df,split,False)
        iid=directional_adapter(df,split,True)
        median=float(df.raw.iloc[:split].median())
        outputs=dict(raw=df.raw.to_numpy(),training_median=df.raw.to_numpy()-median,
                     lucky16=df.lucky16.to_numpy(),iid_directional=iid,causal_directional=causal)
        for method,values in outputs.items():
            sync_mask=df.msg_type.iloc[split:].to_numpy()=='sync'
            values=values[split:];valid=np.isfinite(values)
            rows.append(dict(trace=path.stem,method=method,rmse_ns=float(np.sqrt(np.mean(values[valid]**2))),
                             samples=int(valid.sum()),split=split,total=len(df)))
            selected=valid&sync_mask
            sync_rows.append(dict(trace=path.stem,method=method,rmse_ns=float(np.sqrt(np.mean(values[selected]**2))),
                                  samples=int(selected.sum()),split=split,total=len(df)))
        # Compact holdout for semi-synthetic replay; retain actual derived error, no manufactured missingness.
        hold[['seq_id','raw','forward','reverse']].to_csv(OUT/'trace_cache'/f'{path.stem}.csv',index=False)
        derived.append(dict(trace=path.stem,samples=len(df),split=split,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(f'TRACE {i}/{len(files)} {path.stem}',flush=True)
    frame(OUT/'trace_seedwise.csv',rows);frame(OUT/'trace_sync_seedwise.csv',sync_rows)
    dump(OUT/'trace_manifest.json',derived)
    df=pd.DataFrame(rows);s=[]
    for method,g in df.groupby('method'):
        s.append(dict(method=method,traces=len(g),median_rmse_ns=float(g.rmse_ns.median()),mean_rmse_ns=float(g.rmse_ns.mean())))
    frame(OUT/'trace_summary.csv',s)
    sync=[]
    for method,g in pd.DataFrame(sync_rows).groupby('method'):
        sync.append(dict(method=method,traces=len(g),median_rmse_ns=float(g.rmse_ns.median()),mean_rmse_ns=float(g.rmse_ns.mean())))
    frame(OUT/'trace_sync_summary.csv',sync)
    alignment=[]
    for path in files:
        data=load_directions(path)
        for mode in ['both','sync','delay_req']:
            subset=data if mode=='both' else data[data.msg_type==mode]
            subset=subset.iloc[int(.3*len(subset)):]
            alignment.append(dict(trace=path.stem,protocol=mode,
                                  raw_rmse_ns=float(np.sqrt(np.mean(subset.raw.to_numpy()**2))),
                                  lucky_rmse_ns=float(np.sqrt(np.nanmean(subset.lucky16.to_numpy()**2)))))
    frame(OUT/'trace_alignment_audit.csv',alignment)


def edges_for(topology,n):
    if topology=='star':return [(0,j) for j in range(1,n)]
    if topology=='chain':return [(j-1,j) for j in range(1,n)]
    edges={(j-1,j) for j in range(1,n)}
    edges.update((max(0,j-3),j) for j in range(3,n))
    return sorted(edges)


def network():
    paths=sorted((OUT/'trace_cache').glob('*.csv'))
    # Models fitted only on chronological calibration rows from original traces.
    calibration=[]
    for path in sorted((ROOT/'data/slate/data').glob('*.csv')):
        df=load_directions(path);vals=df.raw.iloc[:int(.3*len(df))].to_numpy(float)
        m=fit(np.ones(len(vals),bool),vals)
        calibration.append((m,float(vals.mean()),float(max(vals.var(),1.))))
    rows=[]
    for topology in ['star','chain','mesh']:
        for n in [4,8,16,32,64]:
            edges=edges_for(topology,n);d=n-1
            Hs=[]
            for a,b in edges:
                h=np.zeros(d)
                if a:h[a-1]=-1
                if b:h[b-1]=1
                Hs.append(h)
            # Deterministic edge-to-trace assignment (unspecified by the manuscript).
            traces=[pd.read_csv(paths[e%len(paths)]).raw.to_numpy(float) for e in range(len(edges))]
            for seed in range(9000,9008):
                rng=np.random.default_rng(seed)
                offsets=rng.normal(0,100,d);drift=rng.normal(0,.1,d)
                paths_truth=np.empty((600,d))
                for t in range(600):
                    paths_truth[t]=offsets;offsets=offsets+drift+rng.normal(0,.05,d)
                    drift+=rng.normal(0,.002,d)
                for method in ['global_recursive_wls','state_aware_recursive_wls']:
                    estimate=np.zeros(d);cov=np.eye(d)*10000
                    weights=[calibration[e%len(calibration)][0].stationary() for e in range(len(edges))]
                    errors=[]
                    import time
                    start=time.perf_counter()
                    for t in range(600):
                        cov+=np.eye(d)*.5**2 # random-walk estimator; oscillator truth includes drift.
                        for e,h in enumerate(Hs):
                            disturbance=traces[e][(t+seed-9000)%len(traces[e])]
                            y=h@paths_truth[t]+disturbance
                            model,mean,var=calibration[e%len(calibration)]
                            if method.startswith('state'):
                                residual=y-h@estimate
                                weights[e]=one_step(model,residual,weights[e])
                                mean=float(weights[e]@model.mu)
                                var=float(weights[e]@(model.var+(model.mu-mean)**2))
                            projected=cov@h;S=h@projected+max(var,1.)
                            gain=projected/S
                            estimate+=gain*(y-mean-h@estimate)
                            cov-=np.outer(projected,projected)/S
                        errors.extend(estimate-paths_truth[t])
                    elapsed=time.perf_counter()-start
                    rows.append(dict(topology=topology,nodes=n,seed=seed,method=method,updates=600,
                                     edges=len(edges),rmse_ns=float(np.sqrt(np.mean(np.asarray(errors)**2))),
                                     total_seconds=elapsed,us_per_update=elapsed/600*1e6))
            print(f'NETWORK {topology} {n} nodes',flush=True)
    frame(OUT/'network_seedwise.csv',rows)
    output=[]
    for (topology,n,method),g in pd.DataFrame(rows).groupby(['topology','nodes','method']):
        output.append(dict(topology=topology,nodes=n,method=method,**summary(g.rmse_ns)))
    frame(OUT/'network_summary.csv',output)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['fetch','benchmark','network','all']);args=parser.parse_args()
    (OUT/'trace_cache').mkdir(parents=True,exist_ok=True)
    if args.stage=='fetch':fetch()
    if args.stage in ['benchmark','all']:benchmark()
    if args.stage in ['network','all']:network()
