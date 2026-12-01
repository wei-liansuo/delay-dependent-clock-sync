"""Build manuscript tables and figures directly from the archived experiment outputs."""
from pathlib import Path
import re
import csv
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / 'revision_support'
BASE = ROOT / 'reconstruction' / 'results'
R2 = BASE / 'round2'
V = SUPPORT / 'validation'
BUILD = SUPPORT / 'build'

METHODS = {
    'joint_imm': 'Joint IMM-KF',
    'value_only_imm': 'Value-only IMM-KF',
    'learned_pdf_gmm_kf': 'Learned-PDF GMM-KF',
    'huber_kf': 'Huber KF',
    'reception_only_imm': 'Reception-only IMM-KF',
    'pooled_kf': 'Pooled KF',
}
PROFILES = {
    'stationary_c1': 'Stationary, c = 1',
    'stationary_c3': 'Stationary, c = 3',
    'persistent_c3': 'Persistent, c = 3',
    'delay_step': 'Delay step',
    'skew_step': 'Skew step',
}
TARGETS = {
    'matched': 'Matched source',
    'delay_contraction': 'Delay contraction (c = 1)',
    'persistent_state': 'Persistent state ($p_{bb}=0.95$)',
    'near_zero_floor': 'Near-zero floor (η = 0.9999)',
    'logistic_reception': 'Logistic reception law',
    'combined_shift': 'Compound shift ($c=4$, $p_{bb}=0.95$, $\\eta=0.9999$)',
}
MISSPEC = {
    'nominal': 'Nominal',
    'ar_noise': 'Serial delay noise',
    'heavy_tail': 'Heavy tails and gross errors',
    'three_state': 'Three-state regime',
    'logistic': 'Logistic reception',
    'parameter_drift': 'Delay-separation drift',
    'near_zero_floor': 'Near-zero floor',
    'floor_shift': 'Calibration-to-test floor shift',
}
TRACE_METHODS = {
    'raw': 'Raw PTP',
    'training_median': 'Training-median correction',
    'lucky16': 'Minimum delay (16 arrivals)',
    'iid_directional': 'Independent directional mixture',
    'causal_directional': 'Directional HMM',
}
NETWORK_METHODS = {
    'global_recursive_wls': 'Global recursive WLS',
    'state_aware_recursive_wls': 'State-aware recursive WLS',
    'mixture_moment_kf': 'Mixture moment filter',
}


def n(value, places=3):
    if pd.isna(value):
        return '—'
    return f'{value:.{places}f}'.replace('-', '−')


def interval(low, high, places=3):
    return f'[{n(low, places)}, {n(high, places)}]'


def estimate(central, low, high, places=3):
    return f'{n(central, places)} {interval(low, high, places)}'


def table(caption, columns, rows, note=''):
    def row(values):
        return '| ' + ' | '.join(str(value).replace('|', '\\|') for value in values) + ' |'
    lines = [caption, '', row(columns), row(['---'] * len(columns))]
    lines.extend(row(r) for r in rows)
    if note:
        lines.extend(['', note])
    return '\n'.join(lines)


def figures(theory, samples, interaction):
    folder = BUILD / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.8,
        'axes.labelsize': 8.8, 'axes.titlesize': 9.5,
        'axes.spines.right': False, 'axes.spines.top': False,
        'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })
    colors = ['#0072B2', '#C35016', '#188765']
    means = theory.groupby('c').mean(numeric_only=True)
    theo_ci = pd.read_csv(BASE / 'theory_summary.csv')
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.22), layout='constrained')
    for ax, field, target, scale, ylabel in zip(
        axes[:2], ['bad_share', 'selection_bias'], ['analytic_share', 'analytic_bias'],
        [100, 1], ['Bad regime among arrivals (%)', 'Marginal selection bias (μs)']
    ):
        stat = theo_ci.loc[theo_ci.metric == field].sort_values('c')
        ax.plot(means.index, means[target]*scale, '--', lw=1.6, color='#252525', label='Population')
        # At display resolution, the seed intervals may be narrower than the marker.
        ax.errorbar(stat.c, scale*stat['mean'],
                    yerr=scale*np.vstack([stat['mean']-stat.low, stat.high-stat['mean']]),
                    fmt='o', ms=4.5, capsize=2.5, color=colors[0], label='Simulation')
        ax.set(xlabel='Delay separation c', ylabel=ylabel, xticks=[0, 1, 2, 3, 5, 10])
        ax.grid(axis='y', color='#e7e7e7', lw=.7)
    axes[0].axhline(14.85, color='#999999', ls=':', lw=1.4, label='Among attempts')
    axes[0].legend(frameon=False, fontsize=7, loc='upper right')
    ax = axes[2]
    for (profile, label), color, marker in zip(list(PROFILES.items())[:3], colors, ['o','s','^']):
        s = samples[(samples.profile==profile)&(samples.method=='joint_imm')&(samples.budget==60)].sort_values('length')
        ax.plot(s.length,s['mean'], marker=marker, ms=4, color=color, label=label)
        ax.fill_between(s.length, s.low, s.high, alpha=.12, color=color, linewidth=0)
    ax.set(xscale='log', xlabel='Calibration attempts', ylabel='Physical-clock RMSE (μs)')
    ax.set_xticks([250, 1000, 5000, 20000], ['250','1,000','5,000','20,000'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y', color='#e7e7e7', lw=.7)
    ax.legend(frameon=False, fontsize=7, loc='upper right')
    for label, panel in zip('abc', axes):
        panel.set_title(label, loc='left', fontweight='bold', pad=5)
    fig.savefig(folder/'figure1.png', dpi=360)
    fig.savefig(folder/'figure1.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(9.3, 7.5), sharex=True, sharey=True, layout='constrained')
    limit = .12
    keys = ['joint_imm','value_only_imm','huber_kf']
    labels = ['Joint IMM', 'Value-only IMM', 'Huber KF']
    for row, (profile, label) in enumerate(list(PROFILES.items())[:3]):
        for col, method in enumerate(keys):
            ax = axes[row, col]
            data = interaction[(interaction.profile==profile)&(interaction.method==method)]
            values = data.pivot(index='sd_delta',columns='kp_delta',values='mean_delta').to_numpy()
            im = ax.imshow(1000*values, origin='lower', cmap='RdBu_r', vmin=-1000*limit, vmax=1000*limit, aspect='auto')
            for i in range(5):
                for j in range(5):
                    number = values[i,j]
                    ax.text(j,i,f'{1000*number:+.0f}'.replace('-','−') if abs(number)>=.0005 else '0',
                            ha='center',va='center',fontsize=8,color='white' if abs(number)>.079 else '#222222')
            ax.set_xticks(range(5),['−20','−10','0','+10','+20'])
            ax.set_yticks(range(5),['−20','−10','0','+10','+20'])
            if row==0:
                ax.set_title(labels[col], fontsize=10, fontweight='bold')
            if col==0:
                ax.set_ylabel(label)
    fig.supxlabel('Proportional gain perturbation (%)', fontsize=10)
    fig.supylabel('Skew process-noise SD perturbation (%)', fontsize=10)
    cb=fig.colorbar(im, ax=axes, shrink=.87, pad=.025, label='Mean RMSE change (ns)')
    cb.set_ticks([-120,-60,0,60,120])
    fig.savefig(folder/'figure_s1.png', dpi=360)
    fig.savefig(folder/'figure_s1.pdf')
    plt.close(fig)


def main():
    BUILD.mkdir(exist_ok=True)
    core = pd.read_csv(BASE/'core_summary.csv').set_index('method')
    cores = pd.read_csv(BASE/'core_seedwise.csv')
    runtime = pd.read_csv(BASE/'runtime_summary.csv').set_index('method')
    latency = pd.read_csv(R2/'frame_latency_summary.csv').set_index(['method','received'])
    training = pd.read_csv(BASE/'calibration_runtime.csv').groupby('model').seconds.median()
    theory = pd.read_csv(BASE/'theory_seedwise.csv')
    c3 = theory[theory.c==3].mean(numeric_only=True)
    unknown = pd.read_csv(BASE/'unknown_seedwise.csv').query('c == .5 and pbb == .5568').mean(numeric_only=True)
    samples = pd.read_csv(R2/'nested_sample_summary.csv')
    interaction = pd.read_csv(R2/'interaction_summary.csv')
    local = interaction[interaction.method=='joint_imm'].mean_delta
    old_local = pd.read_csv(R2/'v1_local_uncertainty.csv').set_index(['parameter','delta'])
    diagnostic = pd.read_csv(BASE/'diagnostics_seedwise.csv').query('family == "posterior_noise" and setting == 8').mean(numeric_only=True)
    transfer = pd.read_csv(V/'transfer_summary.csv').set_index(['case','method'])
    transfer_seed = pd.read_csv(V/'transfer_seedwise.csv')
    blackout = pd.read_csv(V/'blackout_summary.csv').set_index(['length','method'])
    trace = pd.read_csv(BASE/'trace_summary.csv').set_index('method')
    trace_sync = pd.read_csv(BASE/'trace_sync_summary.csv').set_index('method')
    trace_seed = pd.read_csv(BASE/'trace_seedwise.csv').pivot(index='trace',columns='method',values='rmse_ns')
    net = pd.read_csv(R2/'network_seedwise.csv').query('cohort == "fresh"').groupby(['seed','method']).rmse_ns.mean().unstack()
    net_effect = pd.read_csv(R2/'network_overall_paired.csv').set_index('method')
    transfer_methods = list(METHODS)[:4]
    params = {
        'THEORY_SHARE': n(c3.bad_share*100,4), 'THEORY_POP_SHARE': n(c3.analytic_share*100,4),
        'THEORY_C': n(c3.exact_contrast), 'THEORY_TARGET': n(c3.target),
        'UNK_HMM': n(unknown.hmm_mae), 'UNK_GMM': n(unknown.mixture_mae),
        'LAT_R': n(latency.loc[('joint_imm',True),'p95_us'],2),
        'LAT_M': n(latency.loc[('joint_imm',False),'p95_us'],2),
        'LAT_HR': n(latency.loc[('huber_kf',True),'p95_us'],2),
        'LAT_HM': n(latency.loc[('huber_kf',False),'p95_us'],2),
        'LAT_GR': n(latency.loc[('learned_pdf_gmm_kf',True),'p95_us'],2),
        'CAL_HMM': n(training.hmm,2), 'CAL_GMM': n(training.received_gmm,2),
        'LOCAL_MIN': n(local.min()), 'LOCAL_MAX': n(local.max()),
        'LOCAL_HUBER': n(interaction[interaction.method=='huber_kf'].mean_delta.max()),
        'LOCAL_NOISE': n(old_local.loc[('sigma_measure',.2),'mean_delta']),
        'TRANSFER_CONTRACT': n(transfer.loc[('delay_contraction','joint_imm'),'mean']),
        'TRANSFER_CONTRACT_H': n(transfer.loc[('delay_contraction','huber_kf'),'mean']),
        'TRANSFER_LOGISTIC': n(transfer.loc[('logistic_reception','joint_imm'),'mean']),
        'TRANSFER_LOGISTIC_MED': n(transfer.loc[('logistic_reception','joint_imm'),'median']),
        'TRANSFER_LOGISTIC_MAX': n(transfer_seed.query('case == "logistic_reception" and method == "joint_imm"').rmse.max(),2),
        'BLACK_PEAK50': n(blackout.loc[(50,'joint_imm'),'mean_outage_peak_us'],2),
        'BLACK_PEAK500': n(blackout.loc[(500,'joint_imm'),'mean_outage_peak_us'],2),
        'BLACK_REC': str(int(blackout.loc[(500,'joint_imm'),'recovered_count'])),
        'BLACK_MED': n(blackout.loc[(500,'joint_imm'),'median_recovery_among_recovered'],0),
        'TRACE_RAW': n(trace.loc['raw','median_rmse_ns'],2),
        'TRACE_HMM': n(trace.loc['causal_directional','median_rmse_ns'],2),
        'TRACE_LUCKY': n(trace.loc['lucky16','median_rmse_ns'],2),
        'TRACE_WINS': str(int((trace_seed.causal_directional<trace_seed.raw).sum())),
        'DIAG_FACTOR': '8', 'DIAG_RECALL': n(diagnostic.bad_recall*100,2),
        'DIAG_ACCURACY': n(diagnostic.accuracy*100,2),
    }
    wide = cores.query('profile != "persistent_c3"').groupby(['seed','method']).rmse.mean().unstack()
    params['CORE_FOUR'] = n((wide.value_only_imm-wide.joint_imm).mean(),4)
    order = core.sort_values('mean').index
    params['CORE_TABLE'] = table(
        '**Table 1. Matched simulation accuracy and measured processing time.**',
        ['Method','RMSE, μs (95% CI)','Batch, μs/attempt','P95 receive / loss, μs'],
        [(METHODS[k],estimate(core.loc[k,'mean'],core.loc[k,'low'],core.loc[k,'high']),
          n(runtime.loc[k,'median_us_per_attempt'],2),
          f'{n(latency.loc[(k,True),"p95_us"],2)} / {n(latency.loc[(k,False),"p95_us"],2)}') for k in order],
        'RMSE is the mean across 40 independent seed-level averages over five simulated profiles. Batch cost is the median of nine 20,000-attempt batch means. Frame P95s come from a separate single-call run. Lower values indicate lower error or cost.')
    params['TRANSFER_TABLE'] = table(
        '**Table 2. Physical-clock RMSE after transferring a frozen source fit.**',
        ['Target','Joint IMM','Value-only IMM','Learned-PDF','Huber KF'],
        [(label,*[n(transfer.loc[(key,m),'mean']) for m in transfer_methods]) for key,label in TARGETS.items()],
        'Values are mean RMSEs in μs across 40 fresh seeds. The source is stationary $c=3$ with $p_{bb}=0.5568$ and $\\eta=0.95$. The fit and controller are frozen on the target. Table S5 reports paired uncertainty.')
    profiles = cores.pivot_table(index='profile',columns='method',values='rmse')
    params['PROFILE_TABLE'] = table(
        '**Table S1. Mean physical-clock RMSE by matched profile.**',
        ['Profile','Joint IMM','Value-only IMM','Learned-PDF','Huber','Reception-only','Pooled'],
        [(label,*[n(profiles.loc[k,m]) for m in METHODS]) for k,label in PROFILES.items()],
        'Each cell is a mean of 40 per-seed physical-clock RMSEs in μs.')
    params['LATENCY_TABLE'] = table(
        '**Table S2. Individual call latency by reception status.**',
        ['Method','Received P50 / P95 / P99','Missing P50 / P95 / P99'],
        [(METHODS[k],*[' / '.join(n(latency.loc[(k,r),f'p{i}_us'],2) for i in (50,95,99)) for r in [True,False]])
         for k in order], 'All values are in μs. Per method, 16,131 received and 3,869 missing calls were timed across 10 blocks.')
    a = samples.query('profile == "persistent_c3" and method == "joint_imm"').set_index(['length','budget'])
    params['SAMPLE_TABLE'] = table(
        '**Table S3. Calibration length in the persistent large-gap profile.**',
        ['Attempts','Zero bad arrivals / 40','RMSE, 60 updates (95% CI)','RMSE, 300 updates (95% CI)'],
        [(f'{i:,}',int(round(a.loc[(i,60),'no_bad_fraction']*40)),
          *[estimate(*a.loc[(i,b),['mean','low','high']]) for b in (60,300)])
         for i in sorted(a.index.get_level_values('length').unique())],
        'Entries are averages of held-out per-seed joint-filter RMSE in μs. The bad-regime count uses simulated truth only.')
    misspec = pd.read_csv(BASE/'misspec_summary.csv').set_index(['scenario','method'])
    misspec_pair = pd.read_csv(BASE/'misspec_paired.csv').set_index('scenario')
    params['MISSPEC_TABLE'] = table(
        '**Table S4. Stress tests with scenario-specific refitting.**',
        ['Generator','Joint IMM','Huber KF','Joint − Huber (95% CI)'],
        [(lab,n(misspec.loc[(k,'joint_imm'),'mean'],4),n(misspec.loc[(k,'huber_kf'),'mean'],4),
          estimate(*misspec_pair.loc[k,['mean','low','high']],places=4)) for k,lab in MISSPEC.items()],
        'All values are μs. Intervals are paired and pointwise. The source files include all six methods and the adjusted sign-test results.')
    pair = pd.read_csv(V/'transfer_paired.csv')
    short = {'value_only_imm':'Value-only IMM', 'learned_pdf_gmm_kf':'Learned-PDF', 'huber_kf':'Huber KF'}
    params['TRANSFER_PAIRED_TABLE'] = table(
        '**Table S5. Paired frozen-source comparisons across targets.**',
        ['Target','Baseline','Mean Δ (μs)','Pointwise 95% CI','Simultaneous 95% CI'],
        [(TARGETS[r.case].split(' (')[0],short[r.baseline],n(r.mean_delta,4),interval(r.low,r.high,4),
          interval(r.simultaneous_low,r.simultaneous_high,4)) for r in pair.itertuples()],
        'Δ is joint RMSE minus baseline RMSE. The common-radius simultaneous band spans all 18 comparisons across 40 independent seeds. The large-error logistic run contributes to its width.')
    params['BLACKOUT_TABLE'] = table(
        '**Table S6. Physical-clock error and recovery after forced outages.**',
        ['Attempts lost','Method','Mean peak, μs','Post-1,000 RMSE, μs','Recovered / 40','Median attempts'],
        [(i,METHODS[k],n(r.mean_outage_peak_us,2),n(r.mean_post1000_rmse_us),
          int(r.recovered_count),n(r.median_recovery_among_recovered,1))
         for (i,k),r in blackout.iterrows()],
        'The median recovery time is conditional on crossing the window criterion. The count discloses censoring.')
    params['TRACE_TABLE'] = table(
        '**Table S7. Wired hardware timestamp benchmark.**',
        ['Method','Primary median, ns','Sync-only median, ns','Primary traces improved / 45'],
        [(label,n(trace.loc[k,'median_rmse_ns'],2),n(trace_sync.loc[k,'median_rmse_ns'],2),
          '—' if k=='raw' else int((trace_seed[k]<trace_seed.raw).sum())) for k,label in TRACE_METHODS.items()],
        'One RMSE is evaluated for each trace holdout. Medians are across traces. Sync-only scoring reuses the original chronology and split.')
    params['NETWORK_TABLE'] = table(
        '**Table S8. Exploratory semi-synthetic network replay.**',
        ['Estimator','Mean RMSE, ns','Estimator − global, ns (95% CI)'],
        [(label,n(net[k].mean(),2),
          estimate(*net_effect.loc[k,['mean','low','high']],places=2) if k in net_effect.index else 'Reference')
         for k,label in NETWORK_METHODS.items()],
        'The nine topology–size cells are averaged within seed first. The intervals use 20 paired oscillator seeds and condition on a fixed set of measured inputs.')
    mapping = [
        ('Figure 1a–b and §4.2','reconstruction/results/theory_seedwise.csv; theory_summary.csv'),
        ('Figure 1c and Table S3','reconstruction/results/round2/nested_sample_seedwise.csv; nested_sample_summary.csv; nested_curve_paired_bands.csv; budget_paired.csv'),
        ('Table 1 and Table S1','reconstruction/results/core_summary.csv; core_seedwise.csv; core_paired.csv; runtime_summary.csv; calibration_runtime.csv'),
        ('Table S2','reconstruction/results/round2/frame_latency_summary.csv; frame_latency_raw.csv; frame_latency_blocks.csv'),
        ('Table 2 and Table S5','revision_support/validation/transfer_seedwise.csv; transfer_summary.csv; transfer_paired.csv'),
        ('Figure S1','reconstruction/results/round2/interaction_seedwise.csv; interaction_summary.csv'),
        ('Table S4','reconstruction/results/misspec_summary.csv; misspec_paired.csv'),
        ('Table S6','revision_support/validation/blackout_seedwise.csv; blackout_summary.csv'),
        ('Table S7','reconstruction/results/trace_seedwise.csv; trace_sync_seedwise.csv; trace_manifest.json'),
        ('Table S8','reconstruction/results/round2/network_seedwise.csv; network_overall_paired.csv'),
    ]
    params['DATA_MAP'] = table('**Table S9. Numerical evidence files in the archive.**',
        ['Location','Directory and evidence files'], mapping,
        'When multiple filenames are listed together, later names are relative to the directory of the first file.')
    for name in ['manuscript','supplement','response']:
        source=SUPPORT/f'{name}.md'
        if not source.is_file():
            continue
        draft=source.read_text(encoding='utf-8')
        revised=re.sub(r'@@([A-Z0-9_]+)@@',lambda match:params[match[1]],draft)
        (BUILD/f'{name}.md').write_text(revised,encoding='utf-8')
    scalars={k:v for k,v in params.items() if '\n' not in v}
    (BUILD/'reported_values.json').write_text(json.dumps(scalars,ensure_ascii=False,indent=2),encoding='utf-8')
    tables=[v for k,v in params.items() if k.endswith('_TABLE') or k=='DATA_MAP']
    (BUILD/'numerical_tables.md').write_text('\n\n'.join(tables)+'\n',encoding='utf-8')
    figures(theory,samples,interaction)
    print(f'Built tables, figures and {len(scalars)} source-derived values.')


if __name__ == '__main__':
    main()
