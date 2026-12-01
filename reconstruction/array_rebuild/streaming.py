"""Single-frame interface equivalent to v1's batch clock filters.

Separate module preserves the previous experiment implementation and its hashes.
Timing includes Python->Numba dispatch and per-frame allocations, excludes plant,
data generation, scoring and JIT compilation. This is host API latency.
"""
import math
import numpy as np
from numba import njit
from .control import METHODS,gaussian_update


@njit(cache=True)
def filter_step(m,C,weights,previous_control,received,y,P,q,d,var,recv_pi,total_var,F,Q,method,kp):
    if method<2:
        pred=F@m[0];pred[0]+=previous_control
        cov=F@C[0]@F.T+Q
        if received:
            R=total_var if method==0 else var[0]
            pred,cov,_=gaussian_update(pred,cov,y,0.,R,method==1)
        m[0],C[0]=pred,cov
        estimate=pred
    else:
        predicted_weights=weights@P
        mixed_m=np.empty((2,2));mixed_C=np.empty((2,2,2))
        if method==2:
            common_m=weights@m;common_C=np.zeros((2,2))
            for k in range(2):
                delta=m[k]-common_m
                common_C+=weights[k]*(C[k]+np.outer(delta,delta))
            for k in range(2):mixed_m[k],mixed_C[k]=common_m,common_C
            predicted_weights=recv_pi.copy()
        else:
            for k in range(2):
                mix=weights*P[:,k]/max(predicted_weights[k],1e-300)
                mixed_m[k]=mix@m;mixed_C[k]=np.zeros((2,2))
                for j in range(2):
                    delta=m[j]-mixed_m[k]
                    mixed_C[k]+=mix[j]*(C[j]+np.outer(delta,delta))
        logweight=np.empty(2)
        for k in range(2):
            pred=F@mixed_m[k];pred[0]+=previous_control
            cov=F@mixed_C[k]@F.T+Q;ll=0.
            if received:pred,cov,ll=gaussian_update(pred,cov,y,d[k],var[k],False)
            m[k],C[k]=pred,cov
            if method==4:ll=0.
            logweight[k]=math.log(max(predicted_weights[k],1e-300))+ll
            if method>=4:logweight[k]+=math.log(q[k] if received else 1-q[k])
        weights=np.exp(logweight-max(logweight));weights/=weights.sum()
        estimate=weights@m
    control=-estimate[1]-(kp*estimate[0] if received else 0.)
    return m,C,weights,control,estimate


class StreamFilter:
    def __init__(self,model,method,kp=.6,drift_sd=.002):
        pi=model.stationary();recv_pi=pi*model.q/np.sum(pi*model.q)
        d=model.mu-model.mu[0];avg=np.sum(recv_pi*d)
        total=float(np.sum(recv_pi*(model.var+(d-avg)**2)))
        self.prepared=(model.P,model.q,d,model.var,recv_pi,total,
            np.array([[1.,1.],[0.,1.]]),np.array([[.05**2,0.],[0.,drift_sd**2]]),METHODS.index(method),kp)
        self.m=np.zeros((2,2));self.C=np.zeros((2,2,2))
        self.C[:,0,0]=10000.;self.C[:,1,1]=25.
        self.weights=pi.copy();self.previous_control=0.

    def update(self,received,y):
        self.m,self.C,self.weights,control,estimate=filter_step(self.m,self.C,self.weights,
            self.previous_control,bool(received),float(y),*self.prepared)
        self.previous_control=control
        return control,estimate

    def array_storage_bytes(self):
        """Persistent array payload; not peak RSS or transient allocations."""
        arrays=[self.m,self.C,self.weights]+[a for a in self.prepared if isinstance(a,np.ndarray)]
        return sum(a.nbytes for a in arrays)


def stream_trajectory(trace,model,method,kp=.6,drift_sd=.002):
    state=StreamFilter(model,method,kp,drift_sd)
    x,b=25.,.2;physical=[]
    for t,received in enumerate(trace['received']):
        physical.append(x)
        y=x+trace['delay'][t]+trace['noise'][t] if received else 0.
        control,_=state.update(received,y)
        x=x+b+control+trace['w'][t];b+=trace['nu'][t]
    return np.asarray(physical)
