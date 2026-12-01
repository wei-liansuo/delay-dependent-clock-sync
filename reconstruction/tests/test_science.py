import itertools
import numpy as np
from numpy.testing import assert_allclose
from array_rebuild.model import Generator, generate, records, population, exact_weights, moment_track
from array_rebuild.hmm import fit, forward_backward
from array_rebuild.control import METHODS, evaluate, gaussian_update


def test_stationarity():
    for pbb in [.5568,.95]:
        cfg=Generator(pbb=pbb);pi=np.array([1-cfg.pi_bad,cfg.pi_bad])
        assert_allclose(pi@cfg.transition(),pi,atol=1e-14)


def test_gaussian_selection_matches_large_monte_carlo():
    cfg=Generator(c=1.)
    truth=population(cfg)
    rng=np.random.default_rng(31)
    for k,m in enumerate([0.,8.]):
        delta=m+rng.normal(0,.5,400000)
        a=[cfg.alpha_good,cfg.alpha_bad][k]
        q=1-np.clip(a+cfg.beta*delta,0,cfg.eta)
        assert abs(q.mean()-truth['q'][k])<.0002
        assert abs(np.dot(q,delta)/q.sum()-truth['selected_means'][k])<.004


def test_forward_backward_matches_enumeration():
    rec=np.array([True,False,True]);y=np.array([.2,np.nan,2.])
    P=np.array([[.8,.2],[.3,.7]]);q=np.array([.9,.3]);mu=np.array([0.,2.]);v=np.array([1.,2.]);pi=np.array([.6,.4])
    ll,g,_,_=forward_backward(rec,y,P,q,mu,v,pi)
    total=0.;marg=np.zeros((3,2))
    for path in itertools.product(range(2),repeat=3):
        mass=pi[path[0]]
        for t,k in enumerate(path):
            if t:mass*=P[path[t-1],k]
            mass*=q[k]*np.exp(-.5*(y[t]-mu[k])**2/v[k])/np.sqrt(2*np.pi*v[k]) if rec[t] else 1-q[k]
        total+=mass
        for t,k in enumerate(path):marg[t,k]+=mass
    assert_allclose(ll,np.log(total),atol=1e-12)
    assert_allclose(g,marg/total,atol=1e-12)


def test_em_monotone_and_shift_invariant_and_missing_values_ignored():
    trace=generate(12,2500,Generator(c=1.))
    rec,y=records(trace)
    a=fit(rec,y);b=fit(rec,y+123.)
    polluted=y.copy();polluted[~rec]=1e100
    c=fit(rec,polluted)
    assert_allclose(a.mu,b.mu-123,atol=1e-6)
    assert_allclose(a.mu,c.mu,atol=1e-10)
    for start in a.starts:assert start['min_increment']>-1e-6


def test_exact_posterior_and_moment_normalization():
    cfg=Generator();tr=generate(20,1000,cfg);rec,y=records(tr,0.)
    w=exact_weights(rec,y,cfg.transition(),np.array([0.,24.]),np.array([.0618,.3618]),.5,2.,.04,.95)
    assert_allclose(w.sum(axis=1),1.)
    out=moment_track(rec,y,w,.001)
    mass=w[rec].sum(axis=0);mu=(w[rec]*y[rec,None]).sum(axis=0)/mass
    assert_allclose(out[-1,2],mu[1]-mu[0])


def test_all_controllers_finite_with_long_loss_run():
    tr=generate(10,500,Generator(c=1.));model=fit(*records(tr))
    tr['received'][100:300]=False
    for method in METHODS:
        assert evaluate(tr,model,method)['finite']


def test_deterministic_stream_and_joseph_covariance():
    a=generate(4,20);b=generate(4,20)
    for k in a:assert_allclose(a[k],b[k])
    _,C,_=gaussian_update(np.zeros(2),np.array([[3.,.1],[.1,1.]]),2.,0.,1.,False)
    assert_allclose(C,C.T,atol=1e-14)
    assert np.linalg.eigvalsh(C).min()>0


def test_noiseless_unbiased_control_reaches_zero():
    from array_rebuild.hmm import Fit
    n=400
    tr=dict(received=np.ones(n,dtype=bool),delay=np.zeros(n),noise=np.zeros(n),w=np.zeros(n),nu=np.zeros(n))
    model=Fit(np.array([[.9,.1],[.1,.9]]),np.array([.9,.9]),np.array([7.,7.]),np.ones(2)*1e-6,np.array([.5,.5]),[],0)
    for method in METHODS:
        _,x=evaluate(tr,model,method,keep=True)
        assert np.max(abs(x[-50:]))<1e-5
