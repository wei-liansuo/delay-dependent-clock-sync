import numpy as np
from numpy.testing import assert_allclose
from array_rebuild.model import generate,records,Generator
from array_rebuild.hmm import fit
from array_rebuild.control import evaluate,METHODS
from array_rebuild.streaming import stream_trajectory,StreamFilter
from array_rebuild.round2 import nested_prefix,bootstrap_grid


def test_nested_calibration_prefix_does_not_change_any_observation():
    full=generate(11111,2000,Generator(),stream=20)
    a=nested_prefix(full,500);b=nested_prefix(full,1000)
    for key in full:assert_allclose(a[key],b[key][:500])
    ar,ay=records(a);br,by=records(b)
    assert_allclose(ar,br[:500]);assert_allclose(ay,by[:500],equal_nan=True)


def test_streaming_matches_batch_for_all_six_filters_with_loss_burst():
    model=fit(*records(generate(12345,2000,Generator(c=1.),stream=20)))
    tr=generate(12345,300,Generator(c=1.),stream=21)
    tr['received'][100:200]=False
    for method in METHODS:
        _,expected=evaluate(tr,model,method,kp=.3,drift_sd=.01,keep=True)
        actual=stream_trajectory(tr,model,method,kp=.3,drift_sd=.01)
        assert_allclose(actual,expected,rtol=1e-12,atol=1e-10)


def test_simultaneous_band_encloses_grid_means_and_zero_control_difference():
    rng=np.random.default_rng(10);data=rng.normal(size=(40,8));data[:,0]=0.
    mean,lo,hi,slo,shi=bootstrap_grid(data,1000)
    assert_allclose(mean,data.mean(axis=0))
    assert lo[0]==hi[0]==0
    assert np.all(slo<=mean) and np.all(shi>=mean)
    assert_allclose(shi-mean,mean-slo)


def test_streaming_state_has_bounded_array_storage():
    model=fit(*records(generate(43,1000,Generator(c=1.),stream=20)))
    state=StreamFilter(model,'joint_imm');before=state.array_storage_bytes()
    for t in range(300):state.update(t%4!=0,5.)
    assert state.array_storage_bytes()==before


def test_mixture_network_update_reduces_to_single_gaussian_and_is_label_invariant():
    from array_rebuild.round2_network import mixture_update
    mean=np.array([2.,-1.]);C=np.array([[4.,1.],[1.,3.]]);h=np.array([1.,-1.])
    prior=np.array([.3,.7]);mu=np.array([2.,2.]);var=np.array([3.,3.]);y=4.
    updated,cov,w=mixture_update(mean,C,h,y,prior,mu,var)
    projected=C@h;S=h@projected+3.
    assert_allclose(updated,mean+projected/S*(y-h@mean-2.))
    assert_allclose(cov,C-np.outer(projected,projected)/S)
    a=mixture_update(mean,C,h,y,prior,np.array([1.,10.]),np.array([2.,5.]))
    b=mixture_update(mean,C,h,y,prior[::-1],np.array([10.,1.]),np.array([5.,2.]))
    assert_allclose(a[0],b[0]);assert_allclose(a[1],b[1]);assert_allclose(a[2],b[2][::-1])
    assert np.linalg.eigvalsh(a[1]).min()>0
