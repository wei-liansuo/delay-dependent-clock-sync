"""Generate a local HTML audit report and diagnostic PNGs from real run outputs."""
from pathlib import Path
import html
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import ROOT,OUT,manifest,frame,dump

FIG=OUT/'figures'
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9']


def save(name):
    plt.tight_layout();plt.savefig(FIG/(name+'.png'),dpi=160);plt.close()


def plots():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.prop_cycle':plt.cycler(color=COLORS)})
    d=pd.read_csv(OUT/'theory_summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,metric,label in zip(axes,['bad_share','selection_bias','exact_contrast'],['Received bad-regime share','Selection bias (us)','Received contrast (us)']):
        g=d[d.metric==metric]
        ax.errorbar(g.c,g['mean'],yerr=[g['mean']-g.low,g.high-g['mean']],marker='o',capsize=3)
        ax.set(xlabel='Delay separation c',ylabel=label)
    save('theory')
    d=pd.read_csv(OUT/'core_summary.csv').sort_values('mean')
    plt.figure(figsize=(8,4));plt.errorbar(d['mean'],d.method,xerr=[d['mean']-d.low,d.high-d['mean']],fmt='o',capsize=4)
    plt.xlabel('Physical-clock RMSE (us); seed-bootstrap 95% CI');save('core')
    if (OUT/'misspec_summary.csv').exists():
        d=pd.read_csv(OUT/'misspec_summary.csv');plt.figure(figsize=(11,4))
        for method in ['joint_imm','value_only_imm','huber_kf']:
            g=d[d.method==method];plt.errorbar(g.scenario,g['mean'],yerr=[g['mean']-g.low,g.high-g['mean']],marker='o',capsize=2,label=method)
        plt.xticks(rotation=25,ha='right');plt.ylabel('Physical-clock RMSE (us)');plt.legend();save('misspec')
    if (OUT/'sample_size_seedwise.csv').exists():
        d=pd.read_csv(OUT/'sample_size_seedwise.csv');fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,(profile,g) in zip(axes,d.groupby('profile')):
            for method,h in g.groupby('method'):
                means=h.groupby('length').rmse.mean();ax.plot(means.index,means.values,'o-',label=method)
            ax.set(xscale='log',yscale='log',xlabel='Calibration attempts',ylabel='Clock RMSE (us)',title=profile)
            ax.set_xticks([500,2000,10000,20000],labels=['500','2k','10k','20k'])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        axes[-1].legend(fontsize=8);save('sample_size')
    if (OUT/'sensitivity_ood_seedwise.csv').exists():
        d=pd.read_csv(OUT/'sensitivity_ood_seedwise.csv');local=d[~d.parameter.str.startswith('ood_')]
        fig,axes=plt.subplots(2,3,figsize=(12,6))
        for ax,(parameter,g) in zip(axes.flat,local.groupby('parameter')):
            stats=g.groupby('delta').rmse.agg(['mean','std']);ax.plot(stats.index*100,stats['mean'],'o-')
            ax.set(title=parameter,xlabel='Perturbation (%)',ylabel='Clock RMSE (us)')
        save('sensitivity')
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,(parameter,g) in zip(axes,d[d.parameter.str.startswith('ood_')].groupby('parameter')):
            for method,h in g.groupby('method'):
                stats=h.groupby('delta').rmse.mean();ax.plot(stats.index,stats.values,'o-',label=method)
            ax.set(title=parameter,xlabel='Target parameter',ylabel='Clock RMSE (us)')
        axes[-1].legend(fontsize=8);save('ood')
    if (OUT/'runtime.json').exists():
        costs=pd.DataFrame(json.loads((OUT/'runtime.json').read_text()))
        accuracy=pd.read_csv(OUT/'core_summary.csv')
        merged=costs.merge(accuracy,on='method')
        plt.figure(figsize=(9,4.5))
        for row in merged.itertuples():
            plt.scatter(row.median_us_per_attempt,row.mean,s=35)
            offset=(5,-16) if row.method=='joint_imm' else ((5,16) if row.method=='learned_pdf_gmm_kf' else (5,5))
            plt.annotate(row.method,(row.median_us_per_attempt,row.mean),xytext=offset,textcoords='offset points',fontsize=8)
        plt.xlabel('Median batch-average processing cost (us / attempt)')
        plt.ylabel('Physical-clock RMSE (us)');plt.margins(x=.35,y=.2);save('cost_accuracy')
    samples=[]
    for path in sorted((OUT/'fits').glob('*.json')):
        d=json.loads(path.read_text())
        if d['spec']['seed'] in range(2000,2040):samples.append(d)
    plt.figure(figsize=(8,4))
    for d in samples[:20]:
        for start in d['hmm']['starts']:
            ll=np.array(start['loglikelihood']);gap=np.maximum(ll.max()-ll,1e-10)/d['spec']['n']
            plt.semilogy(np.arange(len(ll)),gap,alpha=.35)
    plt.xlabel('EM update');plt.ylabel('Gap to best attained LL / attempt');save('convergence')
    if (OUT/'trace_seedwise.csv').exists():
        d=pd.read_csv(OUT/'trace_seedwise.csv');names=list(d.method.unique())
        plt.figure(figsize=(9,4));plt.boxplot([d[d.method==m].rmse_ns for m in names],tick_labels=names)
        plt.yscale('log');plt.xticks(rotation=15);plt.ylabel('Trace timestamp-error RMSE (ns)');save('traces')
    if (OUT/'network_summary.csv').exists():
        d=pd.read_csv(OUT/'network_summary.csv');fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,(topology,g) in zip(axes,d.groupby('topology')):
            for method,h in g.groupby('method'):
                ax.plot(h.nodes,h['mean'],'o-',label=method)
            ax.set(title=topology,xlabel='Nodes',ylabel='Network RMSE (ns)',xscale='log',yscale='log')
            ax.set_xticks([4,8,16,32,64],labels=['4','8','16','32','64'])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        axes[-1].legend(fontsize=7);save('network')


def table(name):
    p=OUT/name
    if not p.exists():return '<p>此项尚未生成，不能视为已完成。</p>'
    return pd.read_csv(p).to_html(index=False,float_format=lambda x:f'{x:.6g}',border=0,classes='data')


def main():
    plots();parts=[]
    def section(title,text='',csv=None,figure=None):
        parts.append('<section><h2>'+html.escape(title)+'</h2><p>'+text+'</p>')
        if csv:parts.append(table(csv))
        if figure:parts.append(f'<img src="figures/{figure}.png" alt="{figure}">')
        parts.append('</section>')
    section('实验来源与运行方式','本报告由重建代码生成。运行说明见 <a href="../../README.md">README.md</a>。逐种子结果和模型诊断保存在本目录。')
    section('核心六方法比较：40个独立测试seed','先在8个验证seed及5个profile上选择每种方法的一组参数，再冻结到40个测试seed。先在seed内平均5个profile，置信区间以seed为单位bootstrap。',csv='core_summary.csv',figure='core')
    section('配对效果量与检验','差值=基线RMSE−joint RMSE；正值支持joint。区间、符号检验和Wilcoxon检验的统计目标不同；五项Wilcoxon比较进行Holm校正。',csv='core_paired.csv')
    section('理论选样和后验加权矩','40个seed，各2000次burn-in后100000次尝试。图中误差线为seed级t区间；数值吻合不构成数学证明。',figure='theory')
    section('未知参数拟合','8个条件×40个seed，HMM和独立GMM分别三次初始化；独立预测轨迹不重新拟合。低延迟间隔条件的误差可能与历史值不同。',csv='unknown_summary.csv')
    section('EM收敛诊断','显示部分拟合的每次初始化似然轨迹。达到迭代上限、负似然增量和被选中的未收敛拟合均保留；迭代停止不等于全局最优或物理参数可识别。',figure='convergence')
    if (OUT/'convergence_budget.csv').exists():
        section('未满足停止条件的拟合：迭代预算诊断','仅对60次上限内未停止的被选中拟合，追加300次预算的事后诊断。主实验的模型、数字、验证设置和排名均未替换。诊断性RMSE不能用于重新选择测试集参数；短样本的独立GMM并非样本量主图中的比较方法。',csv='convergence_budget.csv')
    if (OUT/'misspec_summary.csv').exists():
        section('端到端模型失配','8类生成机制分别进行可观测校准和独立验证，再在30个测试seed评估。原稿未给出的重尾幅度、漂移幅度和接收下限使用预先记录的新设定。',figure='misspec')
        section('失配下joint与Huber的配对比较','差值=joint−Huber；负值支持joint。八项符号检验统一Holm校正；不以均值排序代替统计证据。',csv='misspec_paired.csv')
    if (OUT/'sample_size_seedwise.csv').exists():
        section('校准样本量学习曲线：新增修回实验','20个seed×6个校准长度×3个条件；独立测试长度固定20000。控制参数沿用核心验证集设置。曲线均值会受失败拟合影响，须同时检查原始CSV的converged和finite字段。',figure='sample_size')
    if (OUT/'sensitivity_ood_seedwise.csv').exists():
        section('小幅参数扰动：新增修回实验','20个独立seed；保持源校准模型冻结。算法参数与环境参数分别改变。',figure='sensitivity')
        section('冻结模型的分布迁移：新增修回实验','源分布c=3校准，不使用目标数据重新拟合或挑选超参数。改变目标c、pbb和接收上限。',figure='ood')
    if (OUT/'runtime.json').exists():
        times=pd.DataFrame(json.loads((OUT/'runtime.json').read_text())).drop(columns='times_seconds')
        frame(OUT/'runtime_summary.csv',times)
        section('速度与精度成本','同一主机、Numba编译后、9个完整20000帧批次。median_us_per_attempt是批次平均耗时的中位数；p95_batch_average_us不是单帧P95。训练时间保存在fits JSON中，受并行负载影响，不适合当作公平训练计时。',csv='runtime_summary.csv',figure='cost_accuracy')
    if (OUT/'calibration_runtime.csv').exists():section('单独运行的校准计时','批量实验完成后，在同一主机串行重复5次，保留三初始化的完整拟合成本。',csv='calibration_runtime.csv')
    if (OUT/'tracker_summary.csv').exists():section('独立验证后的在线矩跟踪','5种跟踪器使用相同拟合HMM后验、相同校准信息；设置在验证集选择，40个测试seed保留。',csv='tracker_summary.csv')
    if (OUT/'trace_summary.csv').exists():
        section('45条真实硬件时间戳轨迹','发布者MD5已核验。时间戳先进行整数相减。时间留出30%/70%；主协议为每条方向消息更新后采用最近的另一方向值。原稿未明确配对时点，另有trace_alignment_audit.csv保留sync/完整反向更新点的协议审计。',csv='trace_summary.csv',figure='traces')
    if (OUT/'trace_sync_summary.csv').exists():
        section('真实轨迹的 Sync 评估时点审计','模型、全部消息更新与按消息数计算的校准边界保持不变，仅在 Sync 消息上评估。trace_alignment_audit.csv 另列按 Sync 消息数切分时的基线结果。',csv='trace_sync_summary.csv')
    if (OUT/'network_summary.csv').exists():
        section('真实扰动驱动的半合成网络','参考节点固定，真实时间戳扰动叠加到模拟时钟。图、振荡器、边分配和状态感知递归估计器为明确记录的新实现。不能表述为真实多节点或水下部署。',figure='network')
        nd=pd.read_csv(OUT/'network_summary.csv')
        npivot=nd[nd.nodes<=16].pivot(index=['topology','nodes'],columns='method',values='mean')
        ratio=npivot.state_aware_recursive_wls/npivot.global_recursive_wls
        section('网络回放的相对误差',f'在 4、8、16 节点的九种图规模组合中，状态感知方法与全局方法平均 RMSE 之比的中位数为 {ratio.median():.3f}。比值小于 1 表示状态感知方法误差较低。')
    if (OUT/'replay_verification.json').exists():
        section('新实现的独立重算核验','已重新生成输入并重新拟合一个HMM条件，重跑一个闭环条件和一个完整理论seed，与已保存的新结果核对。具体误差见 replay_verification.json。该核验验证新工程自身可重复，不代表丢失的历史代码已被验证。')
    if (OUT/'integrity_audit.json').exists():
        audit=json.loads((OUT/'integrity_audit.json').read_text())
        section('完整性与未收敛记录',html.escape(json.dumps(audit['fit_diagnostics'],ensure_ascii=False))+'。完整行数核验见下表；所有到达上限的拟合均保留。',csv='completeness_audit.csv')
    css='body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#172b3a;background:#f3f6f8;margin:0}main{max-width:1140px;margin:auto;padding:36px}section{background:white;padding:26px;margin:20px 0;border-radius:12px;overflow:auto}h1{font-size:30px}h2{font-size:21px}table{border-collapse:collapse;font-size:13px;width:100%}th,td{padding:8px;text-align:left;border-bottom:1px solid #dbe3e8}th{background:#eef3f7}img{width:100%;height:auto}a{color:#0069a8}'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ARRAY 实验重建报告</title><style>'+css+'</style><main><h1>ARRAY 实验重建报告</h1><p>Independent reconstruction · v0.1.0 · 2026-11-25 · 数值单位以各表说明为准</p>'+''.join(parts)+'</main></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    manifest();print(OUT/'report.html')


if __name__=='__main__':main()
