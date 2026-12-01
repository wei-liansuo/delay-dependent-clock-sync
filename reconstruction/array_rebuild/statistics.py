import numpy as np
from scipy import stats


def summary(values,bootstrap=False):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return dict(n=0,mean=None,low=None,high=None)
    if bootstrap:
        rng=np.random.default_rng(20261125)
        means=a[rng.integers(len(a),size=(5000,len(a)))].mean(axis=1)
        low,high=np.quantile(means,[.025,.975])
    elif len(a)>1:
        radius=stats.t.ppf(.975,len(a)-1)*stats.sem(a);low,high=a.mean()-radius,a.mean()+radius
    else:low=high=np.nan
    return dict(n=int(len(a)),mean=float(a.mean()),low=float(low),high=float(high),
                median=float(np.median(a)),q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75)))


def holm(pvalues):
    p=np.asarray(pvalues,float);order=np.argsort(p)
    adjusted=np.maximum.accumulate(p[order]*np.arange(len(p),0,-1))
    out=np.empty_like(p);out[order]=np.minimum(1,adjusted)
    return out


def paired(a,b):
    d=np.asarray(a)-np.asarray(b)
    result=summary(d,True)
    nonzero=d[d!=0]
    result['sign_p']=float(stats.binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue) if len(nonzero) else 1.
    result['wilcoxon_p']=float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.
    return result
