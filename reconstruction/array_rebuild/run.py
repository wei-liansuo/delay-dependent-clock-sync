"""Rebuild benchmark runner; validation selection is frozen before test scoring."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import itertools
import json
import platform
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from .model import Generator, generate, records, population, exact_weights, moment_track
from .hmm import fit, fit_mixture, predictive_loglik
from .control import METHODS, evaluate
from .statistics import summary, paired, holm

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
CANDIDATES=list(itertools.product([.1,.3,.6],[.0005,.002,.01,.05]))
PROFILES=['stationary_c1','stationary_c3','persistent_c3','delay_step','skew_step']
SCENARIOS=['nominal','ar_noise','heavy_tail','three_state','logistic','parameter_drift','near_zero_floor','floor_shift']


def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=True),encoding='utf-8')
    os.replace(temporary,path)


def frame(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False)


def profile_cfg(profile,scenario='nominal'):
    return Generator(c=1. if profile=='stationary_c1' else 3.,
                     pbb=.95 if profile=='persistent_c3' else .5568,scenario=scenario)


def model_cached(seed,cfg,n):
    key=json.dumps(dict(seed=seed,cfg=asdict(cfg),n=n,implementation='v1'),sort_keys=True)
    cache=OUT/'fits'/f'{hashlib.sha256(key.encode()).hexdigest()[:20]}.json'
    if cache.exists():
        from .hmm import Fit
        a=json.loads(cache.read_text(encoding='utf-8'))
        def load(d):
            return Fit(*(np.array(d[x]) for x in ['P','q','mu','var','initial']),d['starts'],d['selected'])
        return load(a['hmm']),load(a['mixture'])
    trace=generate(seed,n,cfg,stream=0)
    rec,y=records(trace)
    start=time.perf_counter();h=fit(rec,y);h_time=time.perf_counter()-start
    start=time.perf_counter();g=fit_mixture(rec,y);g_time=time.perf_counter()-start
    dump(cache,dict(spec=json.loads(key),hmm=h.to_dict(),mixture=g.to_dict(),
                    hmm_fit_seconds=h_time,mixture_fit_seconds=g_time,
                    received=int(rec.sum()),bad_received=int(np.sum(rec&(trace['z']==(2 if cfg.scenario=='three_state' else 1))))))
    return h,g


def parallel(tasks,function,workers,label):
    results=[];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(function,t):t for t in tasks}
        for i,future in enumerate(as_completed(futures),1):
            result=future.result();results.extend(result if isinstance(result,list) else [result])
            if i==1 or i%5==0 or i==len(tasks):
                print(f'{label}: {i}/{len(tasks)} tasks, {time.perf_counter()-start:.1f}s',flush=True)
    return results


def theory_task(seed):
    rows=[]
    for c in [0.,1.,2.,3.,5.,10.]:
        cfg=Generator(c=c);pop=population(cfg)
        # Include burn-in observations in posterior history; reset moments afterwards.
        tr=generate(seed,102000,cfg,burn=0);rec,y=records(tr,0.)
        weights=exact_weights(rec,y,cfg.transition(),np.array([0.,8*c]),
                              np.array([cfg.alpha_good,cfg.alpha_bad]),.5,2.,cfg.beta,cfg.eta)
        rec,y,z,d,w=rec[2000:],y[2000:],tr['z'][2000:],tr['delay'][2000:],weights[2000:]
        mass=w[rec].sum(axis=0);mu=(w[rec]*y[rec,None]).sum(axis=0)/mass
        true_mean=[y[rec&(z==k)].mean() if np.any(rec&(z==k)) else np.nan for k in range(2)]
        rows.append(dict(seed=seed,c=c,received_bad=int(np.sum(rec&(z==1))),
                         bad_share=float(np.mean(z[rec]==1)),analytic_share=pop['received_share'],
                         selection_bias=float(d[rec].mean()-d.mean()),analytic_bias=pop['selection_bias'],
                         exact_contrast=float(mu[1]-mu[0]),true_label_contrast=true_mean[1]-true_mean[0],
                         target=pop['contrast']))
        if c==3:
            tracking=[]
            for step in [.0001,.001,.01,.05]:
                out=moment_track(rec,y,w,step)
                for n in [20000,50000,100000]:
                    for k,name in enumerate(['raw','normalized','cumulative']):
                        tracking.append(dict(seed=seed,step=step,n=n,method=name,contrast=out[n-1,k],target=pop['contrast']))
            frame(OUT/'theory_tracking'/f'{seed}.csv',tracking)
    return rows


def theory(workers):
    rows=parallel(list(range(100,140)),theory_task,workers,'theory')
    frame(OUT/'theory_seedwise.csv',rows)
    df=pd.DataFrame(rows);summ=[]
    for c,g in df.groupby('c'):
        for metric in ['bad_share','selection_bias','exact_contrast','true_label_contrast','received_bad']:
            summ.append(dict(c=c,metric=metric,**summary(g[metric])))
    frame(OUT/'theory_summary.csv',summ)


def unknown_task(task):
    seed,c,pbb=task;cfg=Generator(c=c,pbb=pbb);h,g=model_cached(seed,cfg,20000)
    rec,y=records(generate(seed,20000,cfg,stream=1))
    target=population(cfg)['contrast']
    result=dict(seed=seed,c=c,pbb=pbb,target=target,hmm_contrast=float(h.mu[1]-h.mu[0]),
                mixture_contrast=float(g.mu[1]-g.mu[0]),hmm_mae=abs(h.mu[1]-h.mu[0]-target),
                mixture_mae=abs(g.mu[1]-g.mu[0]-target),
                hmm_loglik=predictive_loglik(h,rec,y),mixture_loglik=predictive_loglik(g,rec,y),
                selected_converged=h.starts[h.selected]['converged'],
                capped_starts=sum(not x['converged'] for x in h.starts))
    return result


def unknown(workers):
    tasks=list(itertools.product(range(2000,2040),[.5,1.,3.,5.],[.5568,.95]))
    rows=parallel(tasks,unknown_task,workers,'unknown-fit')
    frame(OUT/'unknown_seedwise.csv',rows)
    out=[]
    for (c,pbb),g in pd.DataFrame(rows).groupby(['c','pbb']):
        for metric in ['hmm_mae','mixture_mae','hmm_loglik','mixture_loglik']:
            out.append(dict(c=c,pbb=pbb,metric=metric,**summary(g[metric])))
    frame(OUT/'unknown_summary.csv',out)


def comparison_task(task):
    seed,profile,n,stage,settings,scenario=task
    cfg=profile_cfg(profile,scenario);h,g=model_cached(seed,cfg,n)
    tr=generate(seed,n,cfg,stream=1,profile=profile)
    rows=[]
    for method in METHODS:
        candidates=CANDIDATES if settings is None else [tuple(settings[method])]
        for kp,sd in candidates:
            values=evaluate(tr,g if method=='learned_pdf_gmm_kf' else h,method,kp,sd,profile)
            rows.append(dict(seed=seed,profile=profile,scenario=scenario,stage=stage,
                             method=method,kp=kp,drift_sd=sd,**values))
    return rows


def choose(rows):
    df=pd.DataFrame(rows);settings={}
    for method,g in df.groupby('method'):
        scores=g.groupby(['kp','drift_sd']).rmse.mean().sort_values()
        settings[method]=list(map(float,scores.index[0]))
    return settings


def comparison(workers):
    validation=parallel([(s,p,20000,'validation',None,'nominal') for s in range(1000,1008) for p in PROFILES],
                        comparison_task,workers,'core-validation')
    frame(OUT/'core_validation.csv',validation)
    settings=choose(validation);dump(OUT/'core_settings.json',settings)
    print('Frozen validation settings: '+json.dumps(settings),flush=True)
    rows=parallel([(s,p,20000,'test',settings,'nominal') for s in range(3000,3040) for p in PROFILES],
                  comparison_task,workers,'core-test')
    frame(OUT/'core_seedwise.csv',rows)
    df=pd.DataFrame(rows);seedwise=df.groupby(['seed','method']).rmse.mean().unstack()
    result=[]
    for method in METHODS:
        result.append(dict(method=method,**summary(seedwise[method],True)))
    frame(OUT/'core_summary.csv',result)
    paired_rows=[]
    for method in METHODS[:-1]:
        paired_rows.append(dict(baseline=method,**paired(seedwise[method],seedwise.joint_imm)))
    adj=holm([r['wilcoxon_p'] for r in paired_rows])
    for r,p in zip(paired_rows,adj):r['holm_wilcoxon_p']=p
    frame(OUT/'core_paired.csv',paired_rows)


def misspecification(workers):
    for scenario in SCENARIOS:
        validation=parallel([(s,'stationary_c3',20000,'validation',None,scenario) for s in range(4000,4006)],
                            comparison_task,workers,'misspec-validation-'+scenario)
        frame(OUT/'misspec'/f'{scenario}_validation.csv',validation)
        settings=choose(validation);dump(OUT/'misspec'/f'{scenario}_settings.json',settings)
        test=parallel([(s,'stationary_c3',20000,'test',settings,scenario) for s in range(5000,5030)],
                      comparison_task,workers,'misspec-test-'+scenario)
        frame(OUT/'misspec'/f'{scenario}_test.csv',test)
    rows=[]
    for scenario in SCENARIOS:
        df=pd.read_csv(OUT/'misspec'/f'{scenario}_test.csv')
        pivot=df.pivot(index='seed',columns='method',values='rmse')
        for method in METHODS:
            rows.append(dict(scenario=scenario,method=method,**summary(pivot[method],True)))
    frame(OUT/'misspec_summary.csv',rows)
    pairs=[]
    for scenario in SCENARIOS:
        df=pd.read_csv(OUT/'misspec'/f'{scenario}_test.csv').pivot(index='seed',columns='method',values='rmse')
        pairs.append(dict(scenario=scenario,**paired(df.joint_imm,df.huber_kf)))
    for r,p in zip(pairs,holm([r['sign_p'] for r in pairs])):r['holm_sign_p']=p
    frame(OUT/'misspec_paired.csv',pairs)


def supplementary_task(task):
    seed,length,profile,settings=task
    cfg=profile_cfg(profile);h,g=model_cached(seed,cfg,length)
    tr=generate(seed,20000,cfg,stream=1,profile=profile)
    rows=[]
    for method in ['joint_imm','value_only_imm','huber_kf']:
        kp,sd=settings[method]
        metrics=evaluate(tr,h,method,kp,sd,profile)
        rows.append(dict(seed=seed,length=length,profile=profile,method=method,
                         converged=h.starts[h.selected]['converged'],**metrics))
    return rows


def robustness_task(task):
    seed,settings=task
    cfg=Generator();h,_=model_cached(seed,cfg,20000)
    baseline=generate(seed,20000,cfg,stream=1)
    rows=[]
    for parameter in ['kp','drift_sd','measurement_variance','pbb','beta','sigma_measure']:
        for delta in [-.2,-.1,-.05,0.,.05,.1,.2]:
            kp,sd=settings['joint_imm'];model=h;tr=baseline
            if parameter=='kp':kp*=1+delta
            elif parameter=='drift_sd':sd*=1+delta
            elif parameter=='measurement_variance':model=replace(h,var=h.var*(1+delta))
            else:
                test_cfg=replace(cfg,**{parameter:getattr(cfg,parameter)*(1+delta)})
                tr=generate(seed,20000,test_cfg,stream=1)
            rows.append(dict(seed=seed,parameter=parameter,delta=delta,
                             **evaluate(tr,model,'joint_imm',kp,sd)))
    # Source calibrated model kept frozen; no target calibration/retraining.
    for parameter,values in [('c',[.5,1.,2.,3.,4.,5.]),('pbb',[.5568,.75,.9,.95]),('eta',[.8,.95,.98,.9999])]:
        for value in values:
            tr=generate(seed,20000,replace(cfg,**{parameter:value}),stream=1)
            for method in ['joint_imm','value_only_imm','huber_kf']:
                kp,sd=settings[method]
                rows.append(dict(seed=seed,parameter='ood_'+parameter,delta=value,method=method,
                                 **evaluate(tr,h,method,kp,sd)))
    return rows


def supplementary(workers):
    settings=json.loads((OUT/'core_settings.json').read_text())
    tasks=[(s,n,p,settings) for s in range(6000,6020)
           for n in [500,1000,2000,5000,10000,20000]
           for p in ['stationary_c1','stationary_c3','persistent_c3']]
    rows=parallel(tasks,supplementary_task,workers,'sample-size')
    frame(OUT/'sample_size_seedwise.csv',rows)
    rows=parallel([(s,settings) for s in range(7000,7020)],robustness_task,workers,'sensitivity-OOD')
    frame(OUT/'sensitivity_ood_seedwise.csv',rows)


def runtime():
    settings=json.loads((OUT/'core_settings.json').read_text())
    tr=generate(8000,20000,Generator(),stream=1);rec,y=records(generate(8000,20000))
    h=fit(rec,y);g=fit_mixture(rec,y)
    rows=[]
    for method in METHODS:
        model=g if method=='learned_pdf_gmm_kf' else h
        kp,sd=settings[method]
        evaluate(tr,model,method,kp,sd) # exclude JIT compilation
        times=[]
        for repeat in range(9):
            start=time.perf_counter();evaluate(tr,model,method,kp,sd);times.append(time.perf_counter()-start)
        rows.append(dict(method=method,attempts=len(rec),repeats=len(times),
                         median_us_per_attempt=np.median(times)*1e6/len(rec),
                         p95_batch_average_us=np.quantile(times,.95)*1e6/len(rec),
                         times_seconds=times))
    dump(OUT/'runtime.json',rows)


def manifest():
    import importlib.metadata
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in ROOT.rglob('*.py') if '__pycache__' not in str(p)}
    paper_path=os.environ.get('ARRAY_SOURCE_PDF')
    paper=Path(paper_path) if paper_path else None
    old=json.loads((OUT/'manifest.json').read_text()) if (OUT/'manifest.json').exists() else {}
    pdf_hash=hashlib.sha256(paper.read_bytes()).hexdigest() if paper is not None and paper.is_file() else old.get('source_pdf_sha256')
    dump(OUT/'manifest.json',dict(implementation='independent reconstruction v0.1.0',
         source_pdf_sha256=pdf_hash,
         python=sys.version,platform=platform.platform(),processor=platform.processor(),
         packages={x:importlib.metadata.version(x) for x in ['numpy','scipy','pandas','matplotlib','numba']},
         sources=sources,configuration=asdict(Generator()),candidates=CANDIDATES,
         seed_protocol=dict(theory=[100,139],unknown=[2000,2039],validation=[1000,1007],test=[3000,3039],
                            misspec_validation=[4000,4005],misspec_test=[5000,5029],
                            sample_size=[6000,6019],sensitivity=[7000,7019]),
         reconstruction_not_original=True))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['theory','unknown','core','misspec','supplementary','runtime','all'])
    parser.add_argument('--workers',type=int,default=6);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);manifest()
    stages={'theory':theory,'unknown':unknown,'core':comparison,'misspec':misspecification,'supplementary':supplementary}
    selected=list(stages) if args.stage=='all' else [args.stage]
    for name in selected:
        start=time.perf_counter();print('START '+name,flush=True)
        if name=='runtime':runtime()
        else:stages[name](args.workers)
        print(f'FINISHED {name}: {time.perf_counter()-start:.1f}s',flush=True)
    if args.stage=='all':runtime()


if __name__=='__main__':main()
