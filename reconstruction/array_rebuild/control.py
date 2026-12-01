"""Switching clock filters and gated feedback, paper Eqs. (24)--(25).

Each controller sees its own timestamps, generated with shared external innovations.
Truth is used in the plant/scorer, never supplied to a state estimator.
"""
import math
import numpy as np
from numba import njit

METHODS = ['pooled_kf','huber_kf','learned_pdf_gmm_kf',
           'value_only_imm','reception_only_imm','joint_imm']


@njit(cache=True)
def gaussian_update(m,C,y,d,R,robust):
    h = np.array([1.,0.])
    innovation = y-m[0]-d
    S = C[0,0]+R
    if robust:
        R *= max(1.,abs(innovation)/(3*math.sqrt(S)))**2
        S = C[0,0]+R
    gain = C[:,0]/S
    out = m+gain*innovation
    # Joseph form preserves symmetry/positive semidefiniteness.
    A = np.eye(2)-np.outer(gain,h)
    cov = A@C@A.T+R*np.outer(gain,gain)
    ll = -.5*(math.log(2*math.pi*S)+innovation**2/S)
    return out,cov,ll


@njit(cache=True)
def closed_loop(received,delay,noise,w,nu,P,q,means,variances,method,kp,
                drift_sd,skew_step=False):
    n = len(delay)
    F = np.array([[1.,1.],[0.,1.]])
    Q = np.array([[.05**2,0.],[0.,drift_sd**2]])
    pib = P[0,1]/(P[0,1]+P[1,0])
    pi = np.array([1-pib,pib])
    recv_pi = pi*q/np.sum(pi*q)
    d = means-means[0]
    avg_delay = np.sum(recv_pi*d)
    total_var = np.sum(recv_pi*(variances+(d-avg_delay)**2))
    weights = pi.copy()
    m = np.zeros((2,2))
    C = np.zeros((2,2,2))
    for k in range(2):
        C[k,0,0],C[k,1,1] = 10000.,25.
    physical = np.empty(n)
    drift_error = np.empty(n)
    offset,b = 25.,.2
    previous_control = 0.
    for t in range(n):
        if skew_step and t == n//2:
            b += .3
        physical[t] = offset
        y = offset+delay[t]+noise[t] if received[t] else 0.
        # Infer current clock using previous applied control.
        if method < 2:
            pred = F@m[0]
            pred[0] += previous_control
            cov = F@C[0]@F.T+Q
            if received[t]:
                obs_d = 0. # pooled raw baseline has no delay correction, as paper 5.5.
                obs_R = total_var if method == 0 else variances[0]
                pred,cov,_ = gaussian_update(pred,cov,y,obs_d,obs_R,method==1)
            m[0],C[0] = pred,cov
            estimate = pred
        else:
            predicted_weights = weights@P
            mixed_m = np.empty((2,2))
            mixed_C = np.empty((2,2,2))
            if method == 2:
                # IID Gaussian mixture, conditioned on reception.
                common_m = weights@m
                common_C = np.zeros((2,2))
                for k in range(2):
                    delta = m[k]-common_m
                    common_C += weights[k]*(C[k]+np.outer(delta,delta))
                for k in range(2):
                    mixed_m[k] = common_m
                    mixed_C[k] = common_C
                predicted_weights = recv_pi.copy()
            else:
                for k in range(2):
                    mix = weights*P[:,k]/max(predicted_weights[k],1e-300)
                    mixed_m[k] = mix@m
                    mixed_C[k] = np.zeros((2,2))
                    for j in range(2):
                        delta = m[j]-mixed_m[k]
                        mixed_C[k] += mix[j]*(C[j]+np.outer(delta,delta))
            logweight = np.empty(2)
            for k in range(2):
                pred = F@mixed_m[k]
                pred[0] += previous_control
                cov = F@mixed_C[k]@F.T+Q
                ll = 0.
                if received[t]:
                    pred,cov,ll = gaussian_update(pred,cov,y,d[k],variances[k],False)
                m[k],C[k] = pred,cov
                if method == 4: # mode probabilities use reception only.
                    ll = 0.
                logweight[k] = math.log(max(predicted_weights[k],1e-300))+ll
                if method >= 4:
                    logweight[k] += math.log(q[k] if received[t] else 1-q[k])
            weights = np.exp(logweight-max(logweight))
            weights /= weights.sum()
            estimate = weights@m
        drift_error[t] = estimate[1]-b
        control = -estimate[1]-(kp*estimate[0] if received[t] else 0.)
        offset = offset+b+control+w[t]
        b += nu[t]
        previous_control = control
    return physical,drift_error


def evaluate(trace,model,method,kp=.6,drift_sd=.002,profile='stationary',keep=False):
    index = METHODS.index(method) if isinstance(method,str) else method
    x,de = closed_loop(trace['received'],trace['delay'],trace['noise'],trace['w'],trace['nu'],
                       model.P,model.q,model.mu,model.var,index,kp,drift_sd,profile=='skew_step')
    finite = bool(np.isfinite(x).all())
    metrics = dict(rmse=float(np.sqrt(np.mean(x*x))),bias=float(np.mean(x)),
                   mae=float(np.mean(abs(x))),p95=float(np.quantile(abs(x),.95)),
                   tail_rmse=float(np.sqrt(np.mean(x[len(x)//2:]**2))),
                   drift_rmse=float(np.sqrt(np.mean(de*de))),finite=finite)
    if keep: return metrics,x
    return metrics
