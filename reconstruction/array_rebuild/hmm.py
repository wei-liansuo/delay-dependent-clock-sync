"""Two-state hurdle Gaussian HMM, scaled Baum--Welch, observable-only API."""
from dataclasses import dataclass
import math
import numpy as np
from numba import njit


@njit(cache=True)
def forward_backward(rec, y, P, q, mu, var, initial):
    n = len(y)
    emission = np.empty((n, 2))
    logshift = 0.
    for t in range(n):
        if rec[t]:
            a = np.empty(2)
            for k in range(2):
                a[k] = math.log(q[k])-.5*(math.log(2*math.pi*var[k])+(y[t]-mu[k])**2/var[k])
            shift = max(a)
            logshift += shift
            emission[t] = np.exp(a-shift)
        else:
            emission[t] = 1-q
    fw = np.empty((n,2))
    scales = np.empty(n)
    fw[0] = initial*emission[0]
    scales[0] = max(fw[0].sum(), 1e-300)
    fw[0] /= scales[0]
    for t in range(1,n):
        fw[t] = (fw[t-1] @ P)*emission[t]
        scales[t] = max(fw[t].sum(), 1e-300)
        fw[t] /= scales[t]
    bw = np.ones((n,2))
    trans = np.zeros((2,2))
    for t in range(n-2,-1,-1):
        for j in range(2):
            bw[t,j] = np.sum(P[j]*emission[t+1]*bw[t+1])/scales[t+1]
        denom = 0.
        temp = np.empty((2,2))
        for j in range(2):
            for k in range(2):
                temp[j,k] = fw[t,j]*P[j,k]*emission[t+1,k]*bw[t+1,k]
                denom += temp[j,k]
        trans += temp/max(denom,1e-300)
    gamma = fw*bw
    for t in range(n):
        gamma[t] /= max(gamma[t].sum(),1e-300)
    return logshift+np.log(scales).sum(), gamma, trans, fw


@njit(cache=True)
def em_start(rec,y,P,q,mu,var,initial,max_iter,tol,floor):
    hist = np.empty(max_iter+1)
    ll, gamma, trans, fw = forward_backward(rec,y,P,q,mu,var,initial)
    hist[0] = ll
    converged = False
    used = 0
    for iteration in range(max_iter):
        for k in range(2):
            total = 0.
            recv = 0.
            value = 0.
            for t in range(len(y)):
                total += gamma[t,k]
                if rec[t]:
                    recv += gamma[t,k]
                    value += gamma[t,k]*y[t]
            q[k] = min(1-1e-4,max(1e-4,recv/max(total,1e-300)))
            mu[k] = value/max(recv,1e-300)
            ss = 0.
            for t in range(len(y)):
                if rec[t]:
                    ss += gamma[t,k]*(y[t]-mu[k])**2
            var[k] = max(floor,ss/max(recv,1e-300))
            for j in range(2):
                P[k,j] = max(trans[k,j],1e-12)
            P[k] /= P[k].sum()
        initial = np.maximum(gamma[0],1e-12)
        initial /= initial.sum()
        newll,gamma,trans,fw = forward_backward(rec,y,P,q,mu,var,initial)
        used = iteration+1
        hist[used] = newll
        change = newll-ll
        if abs(change) <= tol*(1+abs(ll)):
            converged = True
            ll = newll
            break
        ll = newll
    return P,q,mu,var,initial,hist[:used+1],converged


@dataclass
class Fit:
    P: np.ndarray
    q: np.ndarray
    mu: np.ndarray
    var: np.ndarray
    initial: np.ndarray
    starts: list
    selected: int

    def to_dict(self):
        return dict(P=self.P.tolist(),q=self.q.tolist(),mu=self.mu.tolist(),
                    var=self.var.tolist(),initial=self.initial.tolist(),
                    selected=self.selected,starts=self.starts)

    def stationary(self):
        b = self.P[0,1]/(self.P[0,1]+self.P[1,0])
        return np.array([1-b,b])


def fit(rec,y,max_iter=60,tol=1e-6):
    rec = np.asarray(rec,dtype=np.bool_)
    y = np.asarray(y,dtype=np.float64)
    if len(y) != len(rec) or len(y) < 2 or rec.sum() < 4:
        raise ValueError("Insufficient received data")
    if not np.all(np.isfinite(y[rec])):
        raise ValueError("Received y must be finite")
    values = y[rec]
    floor = max(1e-6,1e-6*np.var(values))
    candidates,diagnostics = [],[]
    for pct in [85,95,99]:
        threshold = np.percentile(values,pct)
        low,high = values[values<=threshold],values[values>threshold]
        if not len(high): high=values[-1:]
        mu = np.array([low.mean(),high.mean()])
        var = np.maximum(floor,np.array([low.var(),high.var()]))
        pi = np.array([pct/100,1-pct/100])
        P = .6*np.eye(2)+.4*np.tile(pi,(2,1))
        q = np.full(2,rec.mean())
        result = em_start(rec,y,P,q,mu,var,pi.copy(),max_iter,tol,floor)
        pp,qq,mm,vv,ii,hist,conv = result
        order = np.argsort(mm)
        candidates.append((pp[np.ix_(order,order)],qq[order],mm[order],vv[order],ii[order]))
        diagnostics.append(dict(percentile=pct,loglikelihood=hist.tolist(),
                                iterations=len(hist)-1,converged=bool(conv),
                                min_increment=float(np.diff(hist).min()) if len(hist)>1 else 0.))
    selected = int(np.argmax([x['loglikelihood'][-1] for x in diagnostics]))
    return Fit(*candidates[selected],diagnostics,selected)


def predictive_loglik(model,rec,y):
    return forward_backward(rec,y,model.P,model.q,model.mu,model.var,model.stationary())[0]/len(y)


def fit_mixture(rec,y,max_iter=60,tol=1e-6):
    """Independent received Gaussian mixture; q shared, no physical occupancy claim."""
    values = np.asarray(y)[rec]
    floor = max(1e-6,1e-6*values.var())
    all_fits, diagnostics = [],[]
    for pct in [85,95,99]:
        split=np.percentile(values,pct)
        groups=[values[values<=split],values[values>split]]
        mu=np.array([g.mean() if len(g) else values.mean() for g in groups])
        var=np.array([max(floor,g.var()) if len(g) else max(floor,values.var()) for g in groups])
        pi=np.array([pct/100,1-pct/100])
        hist=[]
        converged=False
        for iteration in range(max_iter+1):
            logs=np.log(pi)[None,:]-.5*(np.log(2*np.pi*var)[None,:]+(values[:,None]-mu)**2/var)
            shift=logs.max(axis=1)
            prob=np.exp(logs-shift[:,None]);norm=prob.sum(axis=1)
            ll=float((shift+np.log(norm)).sum())
            hist.append(ll)
            if len(hist)>1 and abs(hist[-1]-hist[-2])<=tol*(1+abs(hist[-2])):
                converged=True
                break
            if iteration==max_iter:break
            weights=prob/norm[:,None]
            mass=weights.sum(axis=0)
            pi=np.maximum(mass/mass.sum(),1e-12);pi/=pi.sum()
            mu=(weights*values[:,None]).sum(axis=0)/np.maximum(mass,1e-300)
            var=np.maximum(floor,(weights*(values[:,None]-mu)**2).sum(axis=0)/np.maximum(mass,1e-300))
        order=np.argsort(mu)
        all_fits.append((np.tile(pi[order],(2,1)),np.full(2,np.mean(rec)),mu[order],var[order],pi[order]))
        diagnostics.append(dict(percentile=pct,loglikelihood=hist,iterations=len(hist)-1,
                                converged=converged,min_increment=float(np.diff(hist).min())))
    selected=int(np.argmax([d['loglikelihood'][-1] for d in diagnostics]))
    return Fit(*all_fits[selected],diagnostics,selected)
