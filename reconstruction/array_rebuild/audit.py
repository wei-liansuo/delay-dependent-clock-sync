"""Verify run completeness, failed fits, source and result hashes; no result tuning."""
import hashlib
import json
import importlib.metadata
import numpy as np
import pandas as pd
from .run import ROOT,OUT,dump,frame,manifest
from .model import Generator,generate


EXPECTED={'theory_seedwise.csv':240,'unknown_seedwise.csv':320,'core_validation.csv':2880,
          'core_seedwise.csv':1200,'sample_size_seedwise.csv':1080,'sensitivity_ood_seedwise.csv':1680,
          'tracker_seedwise.csv':600,'trace_seedwise.csv':225,'trace_sync_seedwise.csv':225,
          'network_seedwise.csv':240}


def main():
    checks=[]
    for name,n in EXPECTED.items():
        path=OUT/name
        if not path.exists():checks.append(dict(file=name,expected_rows=n,actual_rows=0,complete=False));continue
        d=pd.read_csv(path)
        checks.append(dict(file=name,expected_rows=n,actual_rows=len(d),complete=bool(len(d)==n),
                           nonfinite_rmse=int((~np.isfinite(d.rmse)).sum()) if 'rmse' in d else None))
    for scenario in ['nominal','ar_noise','heavy_tail','three_state','logistic','parameter_drift','near_zero_floor','floor_shift']:
        for stage,n in [('validation',432),('test',180)]:
            path=OUT/'misspec'/f'{scenario}_{stage}.csv'
            count=len(pd.read_csv(path)) if path.exists() else 0
            checks.append(dict(file=str(path.relative_to(OUT)),expected_rows=n,actual_rows=count,complete=count==n))
    frame(OUT/'completeness_audit.csv',checks)
    core_v=pd.read_csv(OUT/'core_validation.csv');core_t=pd.read_csv(OUT/'core_seedwise.csv')
    assert set(core_v.seed).isdisjoint(core_t.seed)
    assert core_t.groupby('method').seed.nunique().eq(40).all()
    assert core_t.groupby(['method','seed']).profile.nunique().eq(5).all()
    fit_diagnostics=[];sample_support=[]
    for path in (OUT/'fits').glob('*.json'):
        d=json.loads(path.read_text())
        if 6000<=d['spec']['seed']<6020:
            cfg=Generator(**d['spec']['cfg'])
            truth=generate(d['spec']['seed'],d['spec']['n'],cfg)
            bad_count=int(np.sum(truth['received']&(truth['z']==1)))
            if d['bad_received']!=bad_count:
                d['bad_received']=bad_count;dump(path,d)
            profile='persistent_c3' if cfg.pbb==.95 else ('stationary_c1' if cfg.c==1 else 'stationary_c3')
            sample_support.append(dict(seed=d['spec']['seed'],profile=profile,length=d['spec']['n'],
                                       bad_received=bad_count,received=d['received'],
                                       hmm_converged=d['hmm']['starts'][d['hmm']['selected']]['converged']))
        for typ in ['hmm','mixture']:
            selected=d[typ]['selected']
            for i,start in enumerate(d[typ]['starts']):
                fit_diagnostics.append(dict(file=path.name,seed=d['spec']['seed'],n=d['spec']['n'],
                    c=d['spec']['cfg']['c'],pbb=d['spec']['cfg']['pbb'],scenario=d['spec']['cfg']['scenario'],
                    model=typ,start=i,selected=i==selected,converged=start['converged'],
                    iterations=start['iterations'],min_ll_increment=start['min_increment']))
    frame(OUT/'fit_diagnostics.csv',fit_diagnostics)
    frame(OUT/'sample_size_support.csv',sample_support)
    f=pd.DataFrame(fit_diagnostics)
    fitting=dict(total_starts=len(f),selected_fits=int(f.selected.sum()),
                 capped_starts=int((~f.converged).sum()),
                 selected_not_converged=int((f.selected&~f.converged).sum()),
                 ll_decrease_below_minus_1e_6=int((f.min_ll_increment < -1e-6).sum()))
    failures={}
    for name in ['core_seedwise.csv','sample_size_seedwise.csv','sensitivity_ood_seedwise.csv']:
        d=pd.read_csv(OUT/name)
        failures[name]=int((~d.finite.astype(bool)).sum())
    sample=pd.read_csv(OUT/'sample_size_seedwise.csv')
    short_fit=sample.groupby(['profile','length']).converged.agg(['mean','count']).reset_index()
    frame(OUT/'sample_size_convergence.csv',short_fit)
    sources=[ROOT/'array_rebuild',ROOT/'tests']
    files=[p for folder in sources for p in folder.rglob('*.py')]
    results=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.csv','.json','.html','.png'] and p.name!='integrity_audit.json']
    checksums={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files+results}
    dump(OUT/'integrity_audit.json',dict(completeness_pass=all(c['complete'] for c in checks),
         independent_core_seed_split=True,fit_diagnostics=fitting,nonfinite_runs=failures,
         historical_identity_verified=False,checksums=checksums))
    packages=['numpy','scipy','pandas','matplotlib','numba','llvmlite','pytest','requests','python-dateutil','tzdata','packaging','pillow','cycler','fonttools','kiwisolver','pyparsing','contourpy','six','certifi','charset-normalizer','idna','urllib3']
    locked=[]
    for package in packages:
        try:locked.append(f'{package}=={importlib.metadata.version(package)}')
        except importlib.metadata.PackageNotFoundError:pass
    (ROOT/'requirements-lock.txt').write_text('\n'.join(locked)+'\n',encoding='utf-8')
    manifest()
    print(json.dumps(dict(complete=all(c['complete'] for c in checks),fit=fitting,nonfinite=failures),indent=2))


if __name__=='__main__':main()
