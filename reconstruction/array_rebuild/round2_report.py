"""Round-two diagnostic report. Does not modify any v1 output."""
import html
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from .run import OUT,frame
from .round2 import R2,PROFILES,METHODS,LENGTHS
from .statistics import paired,summary,holm

FIG=R2/'figures'
PALETTE={'joint_imm':'#0072B2','value_only_imm':'#009E73','huber_kf':'#D55E00'}


def save(name):
    plt.tight_layout();plt.savefig(FIG/(name+'.png'),dpi=170);plt.close()


def plots():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    s=pd.read_csv(R2/'nested_sample_summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(14,4.3))
    for ax,profile in zip(axes,PROFILES):
        for method in METHODS:
            g=s[(s.profile==profile)&(s.method==method)&(s.budget==60)].sort_values('length')
            ax.plot(g.length,g['mean'],'o-',color=PALETTE[method],label=method+' (60)')
            ax.fill_between(g.length,g.low,g.high,alpha=.1,color=PALETTE[method])
        g=s[(s.profile==profile)&(s.method=='joint_imm')&(s.budget==300)].sort_values('length')
        ax.plot(g.length,g['mean'],'--',color='#CC79A7',label='joint_imm (300)')
        ax.set(title=profile,xscale='log',yscale='log',xlabel='Nested calibration attempts',ylabel='Mean clock RMSE (us)')
        ax.set_xticks([250,1000,5000,20000],labels=['250','1k','5k','20k']);ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[-1].legend(fontsize=7);save('nested_samples')
    d=pd.read_csv(R2/'nested_sample_seedwise.csv');d=d[(d.method=='joint_imm')&(d.budget==60)]
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,profile in zip(axes,PROFILES):
        g=d[d.profile==profile]
        ax.scatter(g.bad_received,g.contrast_abs_error,s=12,alpha=.35)
        ax.set(title=profile,xscale='symlog',yscale='symlog',xlabel='Received bad-regime frames (truth diagnostic)',ylabel='Contrast absolute error (us)')
    save('effective_support')
    b=pd.read_csv(R2/'budget_paired.csv');fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,profile in zip(axes,PROFILES):
        for method in METHODS:
            g=b[(b.profile==profile)&(b.method==method)].sort_values('length')
            ax.plot(g.length,g['mean'],'o-',label=method,color=PALETTE[method])
            ax.fill_between(g.length,g.low,g.high,alpha=.12,color=PALETTE[method])
        ax.axhline(0,color='black',lw=.7);ax.set(title=profile,xscale='log',xlabel='Calibration attempts',ylabel='RMSE(300) - RMSE(60), us')
        ax.set_xticks([250,1000,5000,20000],labels=['250','1k','5k','20k']);ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[-1].legend(fontsize=7);save('iteration_budget')
    d=pd.read_csv(R2/'interaction_summary.csv');fig,axes=plt.subplots(3,3,figsize=(12,10))
    limit=max(abs(d.mean_delta).max(),1e-6)
    for i,profile in enumerate(PROFILES):
        for j,method in enumerate(METHODS):
            ax=axes[i,j];g=d[(d.profile==profile)&(d.method==method)]
            matrix=g.pivot(index='sd_delta',columns='kp_delta',values='mean_delta').sort_index().sort_index(axis=1)
            image=ax.imshow(matrix.to_numpy(),origin='lower',cmap='coolwarm',vmin=-limit,vmax=limit)
            ax.set(title=profile+' / '+method,xlabel='Gain perturbation (%)',ylabel='Drift-noise SD perturbation (%)')
            ax.set_xticks(range(5),labels=['-20','-10','0','10','20']);ax.set_yticks(range(5),labels=['-20','-10','0','10','20'])
            for r in range(5):
                for c in range(5):ax.text(c,r,f'{matrix.iloc[r,c]:+.3f}',ha='center',va='center',fontsize=5.8)
    fig.subplots_adjust(hspace=.6,wspace=.5,right=.88)
    cax=fig.add_axes([.91,.2,.018,.6]);fig.colorbar(image,cax=cax,label='Paired RMSE change from nominal (us)')
    fig.savefig(FIG/'interaction.png',dpi=170,bbox_inches='tight');plt.close(fig)
    d=pd.read_csv(R2/'v1_local_uncertainty.csv');fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,(parameter,g) in zip(axes.flat,d.groupby('parameter')):
        g=g.sort_values('delta');x=g.delta*100
        ax.fill_between(x,g.simultaneous_low,g.simultaneous_high,color='#999999',alpha=.25,label='42-cell simultaneous band')
        ax.fill_between(x,g.pointwise_low,g.pointwise_high,color='#0072B2',alpha=.3,label='Pointwise 95% CI')
        ax.plot(x,g.mean_delta,'o-',color='#0072B2');ax.axhline(0,lw=.7,color='black')
        ax.set(title=parameter,xlabel='Perturbation (%)',ylabel='Paired RMSE change (us)')
    axes[-1,-1].legend(fontsize=7);save('local_uncertainty')
    if (R2/'network_summary.csv').exists():
        d=pd.read_csv(R2/'network_summary.csv');d=d[d.cohort=='fresh'];fig,axes=plt.subplots(1,3,figsize=(14,4.3))
        for ax,(topology,g) in zip(axes,d.groupby('topology')):
            for method,h in g.groupby('method'):
                h=h.sort_values('nodes');ax.errorbar(h.nodes,h['mean'],yerr=[h['mean']-h.low,h.high-h['mean']],fmt='o-',capsize=3,label=method)
            ax.set(title=topology,xlabel='Nodes',ylabel='Mean clock RMSE (ns)');ax.set_xticks([4,8,16])
        axes[-1].legend(fontsize=7);save('network')
    if (R2/'frame_latency_summary.csv').exists():
        d=pd.read_csv(R2/'frame_latency_summary.csv');names=d.method.unique();fig,axes=plt.subplots(1,2,figsize=(13,5))
        for ax,received in zip(axes,[True,False]):
            g=d[d.received==received].set_index('method').reindex(names)
            for metric,style in [('p50_us','o'),('p95_us','s'),('p99_us','^')]:ax.plot(g[metric],range(len(names)),style,label=metric)
            ax.set_yticks(range(len(names)),labels=names);ax.set(xlabel='Host single-frame API latency (us)',title='Received' if received else 'Missing',xscale='log')
        axes[-1].legend(fontsize=8);save('latency')


def network_overall():
    if not (R2/'network_seedwise.csv').exists():return
    d=pd.read_csv(R2/'network_seedwise.csv');d=d[d.cohort=='fresh']
    p=d.groupby(['seed','method']).rmse_ns.mean().unstack();rows=[]
    for method in ['state_aware_recursive_wls','mixture_moment_kf']:
        rows.append(dict(method=method,**paired(p[method],p.global_recursive_wls)))
    for row,adjusted in zip(rows,holm([r['wilcoxon_p'] for r in rows])):row['holm_wilcoxon_p']=adjusted
    frame(R2/'network_overall_paired.csv',rows)


def reliability():
    d=pd.read_csv(R2/'nested_sample_seedwise.csv');rows=[]
    for keys,g in d.groupby(['profile','length','budget','method']):
        for event in ['rmse_over_1us','collapsed','converged']:
            flags=~g[event] if event=='converged' else g[event]
            count=int(flags.sum());ci=binomtest(count,len(g)).proportion_ci(.95,method='exact')
            rows.append(dict(zip(['profile','length','budget','method'],keys),
                 event='not_converged' if event=='converged' else event,count=count,n=len(g),
                 fraction=count/len(g),pointwise_exact_low=ci.low,pointwise_exact_high=ci.high))
    frame(R2/'reliability_rates.csv',rows)


def main():
    network_overall();reliability();plots();sections=[]
    def add(title,text='',csv=None,figure=None):
        sections.append('<section><h2>'+html.escape(title)+'</h2><p>'+text+'</p>')
        if csv:
            data=pd.read_csv(R2/csv);table=data.to_html(index=False,float_format=lambda v:f'{v:.6g}',border=0)
            sections.append(f'<p><a href="{csv}">下载CSV</a></p>')
            sections.append(f'<details><summary>展开完整数据表（{len(data)}行）</summary>'+table+'</details>' if len(data)>25 else table)
        if figure:sections.append(f'<img src="figures/{figure}.png" alt="{figure}">')
        sections.append('</section>')
    add('本轮范围与证据来源','所有新结果单独保存，上一轮 <a href="../report.html">报告</a> 与数据保持不变。实验协议见 protocol.json：冻结既有验证集设置，40个新样本量种子、20个新交互扰动种子。真值标签仅用于支持量和误差诊断，不进入拟合或在线估计。')
    s=pd.read_csv(R2/'nested_sample_summary.csv')
    primary=s[(s.profile=='persistent_c3')&(s.method=='joint_imm')&(s.budget==60)].set_index('length')
    findings=f'强持续性条件下，250次校准的平均RMSE为{primary.loc[250,"mean"]:.3f}us，2000次为{primary.loc[2000,"mean"]:.3f}us，20000次为{primary.loc[20000,"mean"]:.3f}us。250次时有{primary.loc[250,"no_bad_fraction"]:.1%}的校准轨迹没有收到任何坏状态帧；相应结果条件于本套生成器，不能把2000次当作通用最低样本量。'
    if (R2/'network_seedwise.csv').exists():
        net=pd.read_csv(R2/'network_seedwise.csv');net=net[net.cohort=='fresh'].groupby(['seed','method']).rmse_ns.mean().unstack().mean()
        findings+=f' 新网络诊断方法在20个新种子上的平均RMSE为{net.mixture_moment_kf:.2f}ns，global为{net.global_recursive_wls:.2f}ns，旧state-aware为{net.state_aware_recursive_wls:.2f}ns。改善属于新增方法，旧方法的不足仍保留。'
        effect=pd.read_csv(R2/'network_overall_paired.csv').set_index('method').loc['mixture_moment_kf']
        findings+=f' 但新方法相对global的平均配对差为{effect["mean"]:.2f}ns，bootstrap 95%区间[{effect.low:.2f}, {effect.high:.2f}]ns跨0，尚不能据此确立均值优势。'
    add('本轮主要发现',findings)
    add('嵌套校准样本：40个独立种子','每个seed/profile只生成一条20000次校准轨迹；7个长度取其前缀，共享另一独立20000次测试轨迹。图中60次预算为主分析，300次为预先定义的预算对照；均保留。浅色为逐点seed-bootstrap 95%区间，不是整条曲线的同时区间。','nested_sample_summary.csv','nested_samples')
    add('学习曲线的配对与多重比较','各长度与500次校准进行seed内配对；对每个profile×method×budget的7个长度构造bootstrap最大偏差的近似同时带。不能把单个点的区间当成对全部参数范围的保证。','nested_curve_paired_bands.csv')
    add('有效接收支持量','横轴是真值诊断中的坏状态接收帧数；高均值拟合分量不一定等于真实坏状态。按profile、校准长度分层的描述统计见support_stratified.csv，避免把不同长度/持续性的混合相关解释为因果阈值。',figure='effective_support')
    add('失败比例的不确定性','误差超过1us、对比量塌缩、EM未满足停止条件三类事件均按独立seed计算逐点二项精确95%区间。1us为协议预设的描述性阈值，非部署规范。即使40个seed中没有事件，也不能宣称真实失败率为零；这些区间未做跨全部条件的同时校正。','reliability_rates.csv')
    add('更长迭代预算是否改善物理误差','差值=RMSE(300)−RMSE(60)，负值才表示更长预算改善；区间以40个独立seed配对计算。若60次内全部初始化都已满足停止条件，则300次上限会在同处停止，直接复用其结果，并在拟合档案中标记。','budget_paired.csv','iteration_budget')
    add('控制增益×过程噪声二维扰动','20个新seed×3个profile×25个参数组合×3种方法。以各方法原验证集设置为中心，两维分别±10%/±20%；所有格点都报告，没有用测试集再选最优格点。热图数字为与同seed默认设置的RMSE差（us）。每个profile×method的25格近似同时带见interaction_summary.csv。',figure='interaction')
    add('上一轮单参数结果：补充不确定性','这是对原20个seed的探索性重分析，不是独立确认。以每个seed的默认设置为基准，灰带是跨6参数×7扰动共42格的bootstrap近似同时带，蓝带为逐点95%区间。','v1_local_uncertainty.csv','local_uncertainty')
    if (R2/'network_overall_paired.csv').exists():
        add('多节点机制诊断与独立种子','保留global与旧state-aware；新增mixture_moment_kf，在模式似然中纳入时钟预测方差，并对分量时钟后验做矩匹配。它是一个明确的新近似方法，不是找回的原始算法。Q、边/轨迹分配、节点/图、全部超参数冻结。先用8个旧seed回放两基线，再用20个新振荡器seed评估。','network_overall_paired.csv','network')
        add('网络统计的解释','上表先在每个seed内平均9个图规模条件，再对20个独立振荡器seed作配对推断；差值=待比较方法−global，负值支持待比较方法。两项整体Wilcoxon比较作Holm校正。区间条件于固定实测扰动与边分配，不代表独立水下部署；逐条件36项比较在network_paired.csv中另列并分cohort校正。')
        add('网络结果仍有不确定性','新方法的平均配对差区间跨0，而Wilcoxon结果针对配对差的秩/分布，不能用它替代均值改善的证据。少数种子的大误差影响均值，故保留全部种子、均值区间、秩检验与逐条件结果；不能仅凭平均排名宣布普遍优越。')
    if (R2/'frame_latency_summary.csv').exists():
        add('实际单帧延迟与存储','10个2000帧块；每块随机方法顺序。计时包括Python→Numba调用及帧内分配，排除JIT、数据生成、物理时钟推进与评分。接收/丢包分开报告实际帧延迟P50/P95/P99；不是批次均值的P95。分块分位数保留，未把相关帧当作独立统计重复。persistent_array_bytes仅为持久数组载荷，不是进程峰值内存或嵌入式能耗。','frame_latency_summary.csv','latency')
    if (R2/'audit.json').exists():
        a=json.loads((R2/'audit.json').read_text())
        add('可复现核验',html.escape(json.dumps({k:v for k,v in a.items() if k!='checksums'},ensure_ascii=False)))
    add('当前限制','本轮仍基于从稿件重建的生成器与算法设定。有限参数网格不证明普遍鲁棒；EM满足停止条件不证明分量物理身份或全局最优。网络新增方法与旧方法分开报告，不据结果改名或替换。所有拟合、上限未停止记录、逐seed结果、协议与源哈希保留。')
    css='body{font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;background:#f2f5f8;color:#152b3a;margin:0}main{max-width:1200px;margin:auto;padding:30px}section{background:white;border-radius:12px;padding:24px;margin:18px 0;overflow:auto}h2{font-size:21px}table{border-collapse:collapse;font-size:12px;width:100%}td,th{padding:7px;border-bottom:1px solid #dce4eb;text-align:left}th{background:#edf3f7}img{width:100%;height:auto}a{color:#0072b2}'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ARRAY 第二轮补充实验</title><style>'+css+'</style><main><h1>ARRAY 第二轮补充实验</h1><p>2026-11-25 · 新实验与上一轮分开保存 · 探索性图表</p>'+''.join(sections)+'</main></html>'
    (R2/'report.html').write_text(page,encoding='utf-8');print(R2/'report.html')


if __name__=='__main__':main()
