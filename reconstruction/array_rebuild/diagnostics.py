"""Supporting theory/assumption and online-tracking reconstructions."""
import itertools
from dataclasses import replace
import numpy as np
import pandas as pd
from numba import njit
from scipy.integrate import quad
from .model import Generator,generate,records,population,exact_weights,moment_track
from .hmm import forward_backward
from .run import OUT,parallel,frame,dump,model_cached
from .statistics import summary


def diagnostic_task(seed):
    rows=[]
    cfg=Generator();tr=generate(seed,100000,cfg);rec,y=records(tr,0.)
    for factor in [1.,2.,4.,8.,16.]:
        w=exact_weights(rec,y,cfg.transition(),np.array([0.,24.]),np.array([.0618,.3618]),.5,2*factor,.04,.95)
        p=w[rec,1];truth=tr['z'][rec];m=w[rec].sum(axis=0)
        mu=(w[rec]*y[rec,None]).sum(axis=0)/m
        rows.append(dict(family='posterior_noise',seed=seed,setting=factor,
                         contrast=mu[1]-mu[0],accuracy=float(np.mean((p>=.5)==truth)),
                         bad_recall=float(np.mean(p[truth==1]>=.5)),brier=float(np.mean((p-truth)**2))))
    for family,cfg in [('clip_080',Generator(eta=.8)),('clip_095',Generator()),('clip_100',Generator(eta=1.)),
                       ('logistic_005',Generator(scenario='logistic')),('three_state',Generator(scenario='three_state')),
                       ('ar_080',Generator(scenario='ar_noise')),('persistent_095',Generator(pbb=.95))]:
        tr=generate(seed,100000,cfg);rec,y=records(tr,0.);bad=2 if family=='three_state' else 1
        groups=[y[rec&(tr['z']==k)] for k in [0,bad]]
        contrast=groups[1].mean()-groups[0].mean() if all(len(g) for g in groups) else np.nan
        rows.append(dict(family=family,seed=seed,contrast=contrast,bad_count=len(groups[1]),
                         bad_share=float(np.mean(tr['z'][rec]==bad))))
    tr=generate(seed,100000,Generator());rec,y=records(tr,0.)
    for shift in [-8.,-4.,0.,4.,8.]:
        shifted=y+shift*(tr['z']==1)
        contrast=shifted[rec&(tr['z']==1)].mean()-shifted[rec&(tr['z']==0)].mean()
        rows.append(dict(family='received_clock_shift',seed=seed,setting=shift,contrast=contrast,
                         target=population(Generator())['contrast']+shift))
    return rows


@njit(cache=True)
def raw_warm(rec,y,w,step,initial):
    m=initial.copy();out=np.empty(len(y))
    for t in range(len(y)):
        if rec[t]:m+=step*w[t]*(y[t]-m)
        out[t]=m[1]-m[0]
    return out


def all_trackers(rec,y,w,initial):
    trackers={}
    for step in [.0001,.001,.005,.01,.05,.1]:
        a=moment_track(rec,y,w,step)
        trackers[('raw_zero',step)]=a[:,0]
        trackers[('normalized',step)]=np.nan_to_num(a[:,1],nan=0.)
        trackers[('raw_warm',step)]=raw_warm(rec,y,w,step,initial)
    trackers[('cumulative',0.)]=np.nan_to_num(a[:,2],nan=0.)
    mass=np.vstack([np.zeros(2),np.cumsum(w*rec[:,None],axis=0)])
    numer=np.vstack([np.zeros(2),np.cumsum(w*np.where(rec,y,0.)[:,None],axis=0)])
    end=np.arange(1,len(y)+1)
    for window in [100,200,500,1000,2000,5000]:
        begin=np.maximum(0,end-window)
        den=mass[end]-mass[begin];num=numer[end]-numer[begin]
        means=num/np.maximum(den,1e-300)
        contrast=means[:,1]-means[:,0]
        contrast[np.min(den,axis=1)<=1e-12]=0.
        # Losses hold the previous reported estimate, as manuscript 6.8.
        for t in range(1,len(y)):
            if not rec[t]:contrast[t]=contrast[t-1]
        trackers[('rolling',float(window))]=contrast
    return trackers


def tracker_task(task):
    seed,stage,settings=task;cfg=Generator();model,_=model_cached(seed,cfg,20000)
    rows=[]
    for profile in ['stationary','delay_step','sinusoid']:
        tr=generate(seed,20000,cfg,stream=1,profile=profile);rec,y=records(tr)
        _,_,_,weights=forward_backward(rec,y,model.P,model.q,model.mu,model.var,model.stationary())
        targets={c:population(replace(cfg,c=float(c)))['contrast'] for c in np.unique(tr['c'])}
        target=np.array([targets[c] for c in tr['c']])
        for (method,setting),est in all_trackers(rec,y,weights,model.mu).items():
            if settings is not None and setting!=settings[method]:continue
            rows.append(dict(seed=seed,stage=stage,profile=profile,method=method,setting=setting,
                             rmse=float(np.sqrt(np.mean((est-target)**2))),
                             startup_rmse=float(np.sqrt(np.mean((est[:2000]-target[:2000])**2))),
                             tail_rmse=float(np.sqrt(np.mean((est[2000:]-target[2000:])**2)))))
    return rows


def main(workers=6):
    rows=parallel(range(100,140),diagnostic_task,workers,'assumption-diagnostics')
    frame(OUT/'diagnostics_seedwise.csv',rows)
    validation=parallel([(s,'validation',None) for s in range(1000,1008)],tracker_task,workers,'tracker-validation')
    frame(OUT/'tracker_validation.csv',validation)
    df=pd.DataFrame(validation);settings={}
    for method,g in df.groupby('method'):
        settings[method]=float(g.groupby('setting').rmse.mean().idxmin())
    dump(OUT/'tracker_settings.json',settings)
    rows=parallel([(s,'test',settings) for s in range(3000,3040)],tracker_task,workers,'tracker-test')
    frame(OUT/'tracker_seedwise.csv',rows)
    result=[]
    for (profile,method),g in pd.DataFrame(rows).groupby(['profile','method']):
        result.append(dict(profile=profile,method=method,setting=settings[method],**summary(g.rmse)))
    frame(OUT/'tracker_summary.csv',result)


if __name__=='__main__':main()
