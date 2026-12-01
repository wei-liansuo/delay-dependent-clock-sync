"""Read-only v1 verification plus round-two completeness, replay and checksums."""
import hashlib
import json
import platform
import sys
import importlib.metadata
import numpy as np
import pandas as pd
from .round2 import R2,PROFILES,METHODS,LENGTHS,nested_prefix,unpack
from .model import generate,records,Generator
from .hmm import fit
from .control import evaluate
from .run import ROOT,OUT,dump,frame,profile_cfg


def main():
    old=json.loads((OUT/'integrity_audit.json').read_text(encoding='utf-8'))
    changed=[p for p,h in old['checksums'].items() if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed:raise AssertionError('v1 files changed: '+str(changed))
    expected={'nested_sample_seedwise.csv':5040,'nested_sample_summary.csv':126,
              'interaction_seedwise.csv':4500,'interaction_summary.csv':225,
              'network_seedwise.csv':756,'frame_latency_raw.csv':120000,'frame_latency_summary.csv':12}
    counts=[]
    for name,number in expected.items():
        data=pd.read_csv(R2/name)
        if len(data)!=number:raise AssertionError((name,len(data),number))
        counts.append(dict(file=name,expected=number,actual=len(data),complete=True))
        for col in ['rmse','rmse_ns','latency_ns']:
            if col in data and not np.isfinite(data[col]).all():raise AssertionError((name,'nonfinite '+col))
        if 'finite' in data and not data.finite.all():raise AssertionError((name,'nonfinite flag'))
    frame(R2/'completeness.csv',counts)
    sample=pd.read_csv(R2/'nested_sample_seedwise.csv')
    keys=['seed','profile','length','budget','method']
    if sample.duplicated(keys).any():raise AssertionError('Duplicate sample rows')
    if not sample.groupby(['profile','length','budget','method']).seed.nunique().eq(40).all():raise AssertionError('Sample seed count')
    support=sample.drop_duplicates(['seed','profile','length']).sort_values(['seed','profile','length'])
    if (support.groupby(['seed','profile']).bad_received.diff().dropna()<0).any():raise AssertionError('Not nested support')
    selected=sample[sample.method=='joint_imm']
    convergence={str(budget):int((~g.converged).sum()) for budget,g in selected.groupby('budget')}
    negative=0;actual_fit_calls=0;gain_min=np.inf
    for path in (R2/'fits').glob('11*.json'):
        d=json.loads(path.read_text())
        if not 11000<=d['seed']<11040:continue
        actual_fit_calls+=1+int(not d['longer_reused_all_starts_converged'])
        for name in ['fit60','fit300']:
            negative+=sum(start['min_increment'] < -1e-6 for start in d[name]['starts'])
        a=d['fit60'];b=d['fit300']
        gain_min=min(gain_min,b['starts'][b['selected']]['loglikelihood'][-1]-a['starts'][a['selected']]['loglikelihood'][-1])
    if negative or gain_min < -1e-6:raise AssertionError(('Likelihood monotonicity',negative,gain_min))
    # Full new calibration recomputation, not merely loading a cached model.
    path=R2/'fits'/'11000_persistent_c3_500.json';d=json.loads(path.read_text());stored=unpack(d['fit60'])
    cfg=profile_cfg('persistent_c3');cal=nested_prefix(generate(11000,20000,cfg,stream=20),500)
    replay=fit(*records(cal),max_iter=60)
    fit_diff=max(float(np.max(abs(getattr(replay,k)-getattr(stored,k)))) for k in ['P','q','mu','var','initial'])
    metrics=evaluate(generate(11000,20000,cfg,stream=21),replay,'joint_imm',
        *json.loads((OUT/'core_settings.json').read_text())['joint_imm'])
    row=sample[(sample.seed==11000)&(sample.profile=='persistent_c3')&(sample.length==500)&(sample.budget==60)&(sample.method=='joint_imm')].iloc[0]
    score_diff=abs(row.rmse-metrics['rmse'])
    if fit_diff>1e-10 or score_diff>1e-12:raise AssertionError(('Replay error',fit_diff,score_diff))
    interaction=pd.read_csv(R2/'interaction_seedwise.csv')
    if not interaction.groupby(['profile','method','kp_delta','sd_delta']).seed.nunique().eq(20).all():raise AssertionError('Interaction seed count')
    if set(sample.seed)&set(interaction.seed):raise AssertionError('Cohort overlap')
    network=pd.read_csv(R2/'network_seedwise.csv')
    if network.minimum_checked_eigenvalue.min() < -1e-8:raise AssertionError('Covariance lost PSD')
    bridge=json.loads((R2/'network_bridge_verification.json').read_text())
    protocol=json.loads((R2/'protocol.json').read_text())
    if protocol['frozen_settings']!=json.loads((OUT/'core_settings.json').read_text()):raise AssertionError('Frozen settings changed')
    lock=json.loads((R2/'source_lock.json').read_text())
    if any(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h for p,h in lock.items()):raise AssertionError('Source lock changed')
    packages={x:importlib.metadata.version(x) for x in ['numpy','scipy','pandas','numba','matplotlib','pytest']}
    # The audit excludes itself, whose own digest would be recursive.
    files=[p for p in R2.rglob('*') if p.is_file() and p.suffix in ['.csv','.json','.html','.png'] and p.name!='audit.json']
    files+=list((ROOT/'array_rebuild').glob('round2*.py'))+[ROOT/'array_rebuild/streaming.py',ROOT/'tests/test_round2.py']
    checksums={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result=dict(origin_skill='academic-research-suite/experiment-agent',origin_mode='run',origin_date='2026-11-25',
        version_label='round2_v1',verification_status='VERIFIED_FOR_NEW_IMPLEMENTATION',
        historical_identity_verified=False,completeness_pass=True,v1_checksums_unchanged=len(old['checksums']),
        n_sample_seeds=40,n_interaction_seeds=20,selected_nonconverged_fit_budget_records=convergence,
        calibration_conditions=840,actual_fit_calls=actual_fit_calls,negative_likelihood_increments=negative,
        replay_fit_max_absolute_error=fit_diff,replay_clock_rmse_absolute_error=score_diff,
        network_bridge=bridge,network_covariance_min_checked_eigenvalue=float(network.minimum_checked_eigenvalue.min()),
        python=sys.version,platform=platform.platform(),packages=packages,checksums=checksums)
    dump(R2/'audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['checksums','python','packages']},indent=2))


if __name__=='__main__':main()
