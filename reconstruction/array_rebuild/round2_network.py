"""Prespecified network mechanism diagnostic; never replaces the v1 methods.

Adds an assumed-density mixture clock update with innovation covariance included
in mode evidence. HMM/clock dependence is moment-matched: not an exact joint HMM.
All Q values, traces and graph assignments are fixed; no test-based selection.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import itertools
import json
import time
import numpy as np
import pandas as pd
from .traces import load_directions,edges_for,one_step
from .hmm import fit
from .run import ROOT,OUT,frame,dump,parallel
from .round2 import R2
from .statistics import summary,paired,holm

METHODS=['global_recursive_wls','state_aware_recursive_wls','mixture_moment_kf']


def mixture_update(mean,cov,h,y,mode_prior,mu,var):
    """Mixture observation likelihood integrated over uncertain Gaussian clock."""
    projected=cov@h
    S=h@projected+np.maximum(var,1.)
    residual=y-h@mean-mu
    logs=np.log(np.maximum(mode_prior,1e-300))-.5*(np.log(2*np.pi*S)+residual**2/S)
    posterior=np.exp(logs-logs.max());posterior/=posterior.sum()
    component_means=mean[None,:]+residual[:,None]/S[:,None]*projected[None,:]
    result=posterior@component_means
    result_cov=np.zeros_like(cov)
    for k in range(2):
        component_cov=cov-np.outer(projected,projected)/S[k]
        delta=component_means[k]-result
        result_cov+=posterior[k]*(component_cov+np.outer(delta,delta))
    return result,(result_cov+result_cov.T)/2,posterior


def prepare():
    folder=R2/'network_calibration';folder.mkdir(exist_ok=True)
    meta=[]
    for path in sorted((ROOT/'data/slate/data').glob('*.csv')):
        target=folder/(path.stem+'.json')
        if target.exists():continue
        d=load_directions(path);split=int(.3*len(d));values=d.raw.iloc[:split].to_numpy(float)
        model=fit(np.ones(len(values),bool),values)
        dump(target,dict(model=model.to_dict(),mean=float(values.mean()),var=float(max(values.var(),1.)),
                         calibration_count=len(values),holdout_count=len(d)-split))
        meta.append(path.stem)
    dump(R2/'network_protocol.json',dict(methods=METHODS,nodes=[4,8,16],topologies=['star','chain','mesh'],
        bridge_seeds=list(range(9000,9008)),fresh_seeds=list(range(14000,14020)),updates=600,
        process_sd_ns=.5,initial_covariance_ns2=10000.,component_variance_floor_ns2=1.,
        fixed_hyperparameters=True,no_test_selection=True,calibration_fraction=.3,
        uncertainty='Seed intervals conditional on fixed measured traces/edge assignments; not field validation.',
        new_method='Moment-matched Gaussian mixture observation update including clock prediction covariance in mode likelihood.'))


def task(spec):
    from .round2 import unpack
    topology,n,seed=spec;edges=edges_for(topology,n);d=n-1
    paths=sorted((OUT/'trace_cache').glob('*.csv'));cal=sorted((R2/'network_calibration').glob('*.json'))
    if len(paths)!=45 or len(cal)!=45:raise ValueError('Need 45 holdout traces and matching calibration files')
    models=[];traces=[];Hs=[]
    for e,(a,b) in enumerate(edges):
        entry=json.loads(cal[e%45].read_text());models.append((unpack(entry['model']),entry['mean'],entry['var']))
        traces.append(pd.read_csv(paths[e%45]).raw.to_numpy(float))
        h=np.zeros(d)
        if a:h[a-1]=-1.
        if b:h[b-1]=1.
        Hs.append(h)
    rng=np.random.default_rng(seed);offset=rng.normal(0,100,d);drift=rng.normal(0,.1,d)
    truth=np.empty((600,d))
    for t in range(600):
        truth[t]=offset;offset=offset+drift+rng.normal(0,.05,d);drift+=rng.normal(0,.002,d)
    start_index=seed-(9000 if seed<10000 else 14000)
    rows=[]
    for method in METHODS:
        estimate=np.zeros(d);C=np.eye(d)*10000.
        weights=[m[0].stationary() for m in models];errors=[];minimum_eigenvalue=np.inf
        for t in range(600):
            C+=np.eye(d)*.5**2
            for e,h in enumerate(Hs):
                noise=traces[e][(t+start_index)%len(traces[e])]
                y=h@truth[t]+noise;model,mean,var=models[e]
                if method=='mixture_moment_kf':
                    estimate,C,weights[e]=mixture_update(estimate,C,h,y,weights[e]@model.P,model.mu,model.var)
                    continue
                if method=='state_aware_recursive_wls':
                    weights[e]=one_step(model,y-h@estimate,weights[e])
                    mean=float(weights[e]@model.mu)
                    var=float(weights[e]@(model.var+(model.mu-mean)**2))
                projected=C@h;S=h@projected+max(var,1.)
                estimate+=projected/S*(y-mean-h@estimate)
                C-=np.outer(projected,projected)/S
            if t%100==0:minimum_eigenvalue=min(minimum_eigenvalue,float(np.linalg.eigvalsh(C).min()))
            errors.extend(estimate-truth[t])
        error=np.asarray(errors)
        rows.append(dict(topology=topology,nodes=n,seed=seed,cohort='bridge' if seed<10000 else 'fresh',
            method=method,rmse_ns=float(np.sqrt(np.mean(error**2))),mae_ns=float(np.mean(abs(error))),
            tail_rmse_ns=float(np.sqrt(np.mean(error[len(error)//2:]**2))),
            minimum_checked_eigenvalue=minimum_eigenvalue,finite=bool(np.isfinite(error).all())))
    return rows


def summarize():
    d=pd.read_csv(R2/'network_seedwise.csv');s=[];p=[]
    for keys,g in d.groupby(['cohort','topology','nodes','method']):
        s.append(dict(zip(['cohort','topology','nodes','method'],keys),**summary(g.rmse_ns,True)))
    frame(R2/'network_summary.csv',s)
    for keys,g in d.groupby(['cohort','topology','nodes']):
        wide=g.pivot(index='seed',columns='method',values='rmse_ns')
        for method in METHODS[1:]:
            p.append(dict(zip(['cohort','topology','nodes'],keys),method=method,
                          **paired(wide[method],wide.global_recursive_wls)))
    for cohort in ['bridge','fresh']:
        group=[r for r in p if r['cohort']==cohort]
        for row,value in zip(group,holm([r['wilcoxon_p'] for r in group])):row['holm_wilcoxon_p']=value
    frame(R2/'network_paired.csv',p)
    # V1 methods must replay on original bridge seeds before comparing the added rule.
    previous=pd.read_csv(OUT/'network_seedwise.csv');previous=previous[previous.nodes<=16]
    both=d[d.cohort=='bridge'].merge(previous,on=['topology','nodes','seed','method'],suffixes=('_new','_v1'))
    maximum=float(abs(both.rmse_ns_new-both.rmse_ns_v1).max())
    if len(both)!=144 or maximum>1e-9:raise AssertionError(f'Bridge mismatch: {len(both)} rows, {maximum}')
    dump(R2/'network_bridge_verification.json',dict(matched_rows=len(both),max_rmse_absolute_difference_ns=maximum,
         baseline_replayed=True,old_method_not_replaced=True))


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    prepare()
    tasks=list(itertools.product(['star','chain','mesh'],[4,8,16],list(range(9000,9008))+list(range(14000,14020))))
    rows=parallel(tasks,task,args.workers,'R2 network mechanism')
    frame(R2/'network_seedwise.csv',rows);summarize()


if __name__=='__main__':main()
