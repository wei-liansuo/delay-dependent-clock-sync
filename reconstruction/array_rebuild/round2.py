"""Prespecified revision experiments, with nested calibration and paired inference.

All new outputs are under results/round2; v1 numeric outputs are read-only.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from dataclasses import asdict
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .model import Generator,generate,records,population
from .hmm import Fit,fit,forward_backward
from .control import evaluate
from .run import ROOT,OUT,dump,frame,parallel,profile_cfg
from .statistics import summary

R2=OUT/'round2'
PROFILES=['stationary_c1','stationary_c3','persistent_c3']
METHODS=['joint_imm','value_only_imm','huber_kf']
LENGTHS=[250,500,1000,2000,5000,10000,20000]
DELTAS=[-.2,-.1,0.,.1,.2]
CONFIG=dict(version='round2_v1',date='2026-11-25',timezone='Asia/Shanghai',
    sample_seeds=list(range(11000,11040)),interaction_seeds=list(range(13000,13020)),
    calibration_stream=20,test_stream=21,max_calibration=20000,test_attempts=20000,
    profiles=PROFILES,lengths=LENGTHS,budgets=[60,300],methods=METHODS,deltas=DELTAS,
    practical_rmse_threshold_us=1.,contrast_collapse_fraction=.5,
    bootstrap_replicates=5000,bootstrap_seed=202611252,
    interpretation='New experiments; no test-based tuning; v1 settings frozen; all seeds retained.')


def lock():
    path=R2/'protocol.json'
    protocol=dict(CONFIG,frozen_settings=json.loads((OUT/'core_settings.json').read_text()))
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=protocol:
            raise ValueError('Prespecified protocol differs; use a separate version directory')
    else:dump(path,protocol)
    files=[Path(__file__),ROOT/'array_rebuild/model.py',ROOT/'array_rebuild/hmm.py',
           ROOT/'array_rebuild/control.py',ROOT/'array_rebuild/statistics.py']
    snapshot={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    dump(R2/'source_lock.json',snapshot)


def unpack(d):
    return Fit(*(np.array(d[k]) for k in ['P','q','mu','var','initial']),d['starts'],d['selected'])


def nested_prefix(full,n):
    """Do not regenerate at a shorter length: use exactly the same stream prefix."""
    return {k:v[:n].copy() for k,v in full.items()}


def fits_for(seed,profile,n):
    path=R2/'fits'/f'{seed}_{profile}_{n}.json'
    if path.exists():
        d=json.loads(path.read_text(encoding='utf-8'))
        return unpack(d['fit60']),unpack(d['fit300']),d
    cfg=profile_cfg(profile)
    full=generate(seed,20000,cfg,stream=20)
    cal=nested_prefix(full,n);rec,y=records(cal)
    start=time.perf_counter();a=fit(rec,y,max_iter=60);seconds60=time.perf_counter()-start
    # Reusing an already-stopped result is exactly equivalent to a larger cap.
    reuse=all(s['converged'] for s in a.starts)
    start=time.perf_counter();b=a if reuse else fit(rec,y,max_iter=300);seconds300=time.perf_counter()-start
    d=dict(seed=seed,profile=profile,length=n,cfg=asdict(cfg),fit60=a.to_dict(),fit300=b.to_dict(),
           longer_reused_all_starts_converged=reuse,seconds60=seconds60,seconds300_incremental=seconds300,
           received=int(rec.sum()),bad_received=int(np.sum(rec&(cal['z']==1))))
    dump(path,d)
    return a,b,d


def sample_task(task):
    seed,profile=task;cfg=profile_cfg(profile)
    test=generate(seed,20000,cfg,stream=21)
    settings=json.loads((OUT/'core_settings.json').read_text())
    target=population(cfg)['contrast'];rows=[]
    for n in LENGTHS:
        a,b,diag=fits_for(seed,profile,n)
        cal=nested_prefix(generate(seed,20000,cfg,stream=20),n);rec,y=records(cal)
        for budget,model in [(60,a),(300,b)]:
            _,_,_,w=forward_backward(rec,y,model.P,model.q,model.mu,model.var,model.stationary())
            mass=w[rec].sum(axis=0)
            ess=mass**2/np.maximum((w[rec]**2).sum(axis=0),1e-300)
            contrast=float(model.mu[1]-model.mu[0])
            for method in METHODS:
                kp,sd=settings[method]
                metrics,x=evaluate(test,model,method,kp,sd,profile,keep=True)
                rows.append(dict(seed=seed,profile=profile,length=n,budget=budget,method=method,
                     received=diag['received'],bad_received=diag['bad_received'],
                     effective_bad_mass=float(mass[1]),bad_weight_ess=float(ess[1]),
                     converged=model.starts[model.selected]['converged'],
                     selected_iterations=model.starts[model.selected]['iterations'],
                     contrast=contrast,contrast_abs_error=abs(contrast-target),
                     collapsed=contrast<.5*target,rmse_over_1us=metrics['rmse']>1.,
                     startup_rmse=float(np.sqrt(np.mean(x[:2000]**2))),**metrics))
    return rows


def bootstrap_grid(matrix,reps=5000):
    """Paired seed bootstrap, with an unstudentized simultaneous max-deviation band.

    Columns are a prespecified grid; rows are independent seeds. No packet resampling.
    """
    a=np.asarray(matrix,float)
    if a.ndim!=2 or len(a)<2 or not np.isfinite(a).all():
        raise ValueError('Finite paired seed matrix with at least two rows required')
    mean=a.mean(axis=0)
    rng=np.random.default_rng(CONFIG['bootstrap_seed'])
    boots=a[rng.integers(len(a),size=(reps,len(a)))].mean(axis=1)
    low,high=np.quantile(boots,[.025,.975],axis=0)
    radius=float(np.quantile(np.max(abs(boots-mean),axis=1),.95))
    return mean,low,high,mean-radius,mean+radius


def summarize_samples():
    d=pd.read_csv(R2/'nested_sample_seedwise.csv');rows=[]
    for keys,g in d.groupby(['profile','length','budget','method'],sort=True):
        s=summary(g.rmse,True)
        rows.append(dict(zip(['profile','length','budget','method'],keys),**s,
            no_bad_fraction=float(np.mean(g.bad_received==0)),
            not_converged_fraction=float(np.mean(~g.converged)),
            collapsed_fraction=float(g.collapsed.mean()),
            over_1us_fraction=float(g.rmse_over_1us.mean()),
            median_bad_received=float(g.bad_received.median()),
            median_contrast_abs_error=float(g.contrast_abs_error.median())))
    frame(R2/'nested_sample_summary.csv',rows)
    primary=d[(d.method=='joint_imm')&(d.budget==60)].copy()
    primary['support_bin']=pd.cut(primary.bad_received,[-1,0,4,19,np.inf],labels=['0','1-4','5-19','20+'])
    support=[]
    # Summaries stratified by length/profile are descriptive, not causal thresholds.
    for (profile,n,bin_),g in primary.groupby(['profile','length','support_bin'],observed=True):
        support.append(dict(profile=profile,length=n,support_bin=str(bin_),n_seeds=len(g),
                            mean_rmse=float(g.rmse.mean()),median_rmse=float(g.rmse.median()),
                            not_converged_fraction=float(np.mean(~g.converged)),
                            collapsed_fraction=float(g.collapsed.mean())))
    frame(R2/'support_stratified.csv',support)
    budget=[]
    for (profile,n,method),g in d.groupby(['profile','length','method']):
        p=g.pivot(index='seed',columns='budget',values='rmse')
        budget.append(dict(profile=profile,length=n,method=method,**summary(p[300]-p[60],True)))
    frame(R2/'budget_paired.csv',budget)
    curve=[]
    for (profile,method,budget),g in d.groupby(['profile','method','budget']):
        p=g.pivot(index='seed',columns='length',values='rmse').reindex(columns=LENGTHS)
        diffs=p.to_numpy()-p[500].to_numpy()[:,None]
        stats=bootstrap_grid(diffs)
        for j,n in enumerate(LENGTHS):
            curve.append(dict(profile=profile,method=method,budget=budget,length=n,
                              mean_difference_vs_500=stats[0][j],pointwise_low=stats[1][j],
                              pointwise_high=stats[2][j],simultaneous_low=stats[3][j],simultaneous_high=stats[4][j]))
    frame(R2/'nested_curve_paired_bands.csv',curve)


def interaction_task(task):
    seed,profile=task;cfg=profile_cfg(profile);model,_,_=fits_for(seed,profile,20000)
    tr=generate(seed,20000,cfg,stream=21)
    settings=json.loads((OUT/'core_settings.json').read_text());rows=[]
    for kd,sd_delta in itertools.product(DELTAS,DELTAS):
        for method in METHODS:
            kp,sd=settings[method]
            metrics=evaluate(tr,model,method,kp*(1+kd),sd*(1+sd_delta),profile)
            rows.append(dict(seed=seed,profile=profile,method=method,kp_delta=kd,sd_delta=sd_delta,**metrics))
    return rows


def summarize_interaction():
    d=pd.read_csv(R2/'interaction_seedwise.csv');rows=[]
    for (profile,method),g in d.groupby(['profile','method']):
        p=g.pivot(index='seed',columns=['kp_delta','sd_delta'],values='rmse')
        diff=p.to_numpy()-p[(0.,0.)].to_numpy()[:,None]
        stats=bootstrap_grid(diff)
        for j,(kd,sd) in enumerate(p.columns):
            rows.append(dict(profile=profile,method=method,kp_delta=kd,sd_delta=sd,
                mean_rmse=float(p.iloc[:,j].mean()),mean_delta=stats[0][j],pointwise_low=stats[1][j],
                pointwise_high=stats[2][j],simultaneous_low=stats[3][j],simultaneous_high=stats[4][j]))
    frame(R2/'interaction_summary.csv',rows)


def previous_uncertainty():
    """Exploratory reanalysis of v1 samples, explicitly not independent confirmation."""
    d=pd.read_csv(OUT/'sensitivity_ood_seedwise.csv');d=d[~d.parameter.str.startswith('ood_')]
    p=d.pivot(index='seed',columns=['parameter','delta'],values='rmse')
    base=d[d.delta==0].groupby('seed').rmse.mean().reindex(p.index)
    stats=bootstrap_grid(p.to_numpy()-base.to_numpy()[:,None]);rows=[]
    for j,(param,delta) in enumerate(p.columns):
        rows.append(dict(parameter=param,delta=delta,n=len(p),mean_rmse=float(p.iloc[:,j].mean()),
             mean_delta=stats[0][j],pointwise_low=stats[1][j],pointwise_high=stats[2][j],
             simultaneous_low=stats[3][j],simultaneous_high=stats[4][j]))
    frame(R2/'v1_local_uncertainty.csv',rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['sample','interaction','summarize','all'])
    parser.add_argument('--workers',type=int,default=6);args=parser.parse_args()
    R2.mkdir(parents=True,exist_ok=True);lock()
    if args.stage in ['sample','all']:
        rows=parallel(list(itertools.product(CONFIG['sample_seeds'],PROFILES)),sample_task,args.workers,'R2 nested sample')
        frame(R2/'nested_sample_seedwise.csv',rows);summarize_samples()
    if args.stage in ['interaction','all']:
        rows=parallel(list(itertools.product(CONFIG['interaction_seeds'],PROFILES)),interaction_task,args.workers,'R2 interaction')
        frame(R2/'interaction_seedwise.csv',rows);summarize_interaction()
    if args.stage=='summarize':summarize_samples();summarize_interaction()
    previous_uncertainty()


if __name__=='__main__':main()
