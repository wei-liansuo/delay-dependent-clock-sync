"""Paper Eqs. (3)--(5), in microseconds and attempts; truth isolated from fitting."""
from dataclasses import dataclass, asdict, replace
import math
import numpy as np
from numba import njit
from scipy.special import ndtr


@dataclass(frozen=True)
class Generator:
    c: float = 3.0
    pi_bad: float = .1485
    pbb: float = .5568
    alpha_good: float = .0618
    alpha_bad: float = .3618
    beta: float = .04
    eta: float = .95
    sigma_delay: float = .5
    sigma_measure: float = 2.
    scenario: str = "nominal"

    def transition(self):
        pgb = self.pi_bad * (1-self.pbb)/(1-self.pi_bad)
        if not 0 < pgb < 1:
            raise ValueError("Invalid transition matrix")
        return np.array([[1-pgb, pgb], [1-self.pbb, self.pbb]])


@njit(cache=True)
def states_from_uniform(uniform, transition, initial):
    z = np.empty(len(uniform), np.int64)
    state = 0
    for k in range(len(initial)):
        if uniform[0] <= np.sum(initial[:k+1]):
            state = k
            break
    z[0] = state
    for t in range(1, len(z)):
        total = 0.
        for k in range(len(initial)):
            total += transition[state, k]
            if uniform[t] <= total:
                state = k
                break
        z[t] = state
    return z


@njit(cache=True)
def ar_noise(eps, rho):
    out = eps.copy()
    for t in range(1, len(out)):
        out[t] = rho*out[t-1] + math.sqrt(1-rho*rho)*eps[t]
    return out


def generate(seed, n, cfg=Generator(), stream=0, profile="stationary", burn=2000):
    """Return truth arrays for simulator/scoring. No clock truth enters fit().

    RNG stream construction and array draw ordering are reconstruction choices.
    Heavy-tail magnitudes/drift amplitudes not specified in paper are in PROVENANCE.
    """
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))
    size = n + burn
    u_state = rng.random(size)
    eps = rng.standard_normal(size)*cfg.sigma_delay
    noise = rng.standard_normal(size)*cfg.sigma_measure
    u_receive = rng.random(size)
    w = rng.standard_normal(size)*.05
    nu = rng.standard_normal(size)*.002
    pi = np.array([1-cfg.pi_bad, cfg.pi_bad])
    P = cfg.transition()
    three = cfg.scenario == "three_state"
    if three:
        pi = np.array([.70, .1515, .1485])
        P = .6*np.eye(3) + .4*np.tile(pi, (3, 1))
    z = states_from_uniform(u_state, P, pi)
    if cfg.scenario == "ar_noise":
        eps = ar_noise(eps, .8)
    elif cfg.scenario == "heavy_tail":
        eps = rng.standard_t(3, size)*cfg.sigma_delay/math.sqrt(3)
        outlier = rng.random(size) < .015
        noise[outlier] += rng.standard_normal(outlier.sum())*20.
    c = np.full(size, cfg.c)
    if profile == "delay_step":
        c[burn+n//2:] = 2.
    elif profile == "sinusoid":
        j = np.maximum(0, np.arange(size)-burn)//1000
        c = cfg.c + np.sin(2*np.pi*j/10)
    if cfg.scenario == "parameter_drift" and stream != 0:
        c += np.linspace(0., 1., size)
    levels = 8*c*(z == (2 if three else 1))
    if three:
        levels += 4*(z == 1)
    delay = levels + eps
    alpha = np.where(z == (2 if three else 1), cfg.alpha_bad, cfg.alpha_good)
    if three:
        alpha[z == 1] = (cfg.alpha_good+cfg.alpha_bad)/2
    eta = cfg.eta
    if cfg.scenario == "near_zero_floor" or (cfg.scenario == "floor_shift" and stream != 0):
        eta = .9999
    if cfg.scenario == "logistic":
        q = .05 + .95/(1+np.exp(np.clip(alpha+cfg.beta*delay, -700, 700)))
    else:
        q = 1-np.clip(alpha+cfg.beta*delay, 0, eta)
    rec = u_receive < q
    idx = slice(burn, None)
    return {"z": z[idx], "delay": delay[idx], "noise": noise[idx],
            "received": rec[idx], "w": w[idx], "nu": nu[idx], "c": c[idx]}


def records(trace, offset=7.):
    """Only these arrays may enter HMM calibration."""
    rec = trace["received"].copy()
    y = np.where(rec, offset+trace["delay"]+trace["noise"], np.nan)
    return rec, y


@njit(cache=True)
def normal_cdf(x):
    return .5*(1+math.erf(x/math.sqrt(2)))


@njit(cache=True)
def gaussian_reception(mean, sd, alpha, beta, eta):
    """E[1-clip(alpha+beta*D,0,eta)] for Gaussian D."""
    m = alpha+beta*mean
    s = abs(beta)*sd
    if s < 1e-15:
        return 1-min(max(m, 0.), eta)
    a, b = -m/s, (eta-m)/s
    pa, pb = normal_cdf(a), normal_cdf(b)
    phia = math.exp(-a*a/2)/math.sqrt(2*math.pi)
    phib = math.exp(-b*b/2)/math.sqrt(2*math.pi)
    loss = m*(pb-pa)+s*(phia-phib)+eta*(1-pb)
    return max(0., min(1., 1-loss))


def population(cfg):
    """Analytic Gaussian reception mass and first selected-delay moment."""
    means = np.array([0., 8*cfg.c])
    alpha = np.array([cfg.alpha_good, cfg.alpha_bad])
    q, selected = [], []
    for m, a in zip(means, alpha):
        qu = gaussian_reception(m, cfg.sigma_delay, a, cfg.beta, cfg.eta)
        lo = (0-a-cfg.beta*m)/(cfg.beta*cfg.sigma_delay)
        hi = (cfg.eta-a-cfg.beta*m)/(cfg.beta*cfg.sigma_delay)
        # Stein identity: E[eps*q(D)] = -beta*sigma^2 P(0<loss<eta).
        first = -cfg.beta*cfg.sigma_delay**2*(ndtr(hi)-ndtr(lo))
        q.append(qu)
        selected.append(m+first/qu if qu > 0 else np.nan)
    q, selected = np.array(q), np.array(selected)
    pi = np.array([1-cfg.pi_bad, cfg.pi_bad])
    mass = pi*q
    return dict(q=q, selected_means=selected, received_share=mass[1]/mass.sum(),
                contrast=selected[1]-selected[0],
                selection_bias=np.dot(mass, selected)/mass.sum()-np.dot(pi, means))


@njit(cache=True)
def exact_weights(rec, y, P, means, alpha, sd, sv, beta, eta):
    n = len(y)
    weights = np.zeros((n, 2))
    pi_bad = P[0, 1]/(P[0, 1]+P[1, 0])
    prior = np.array([1-pi_bad, pi_bad])
    q = np.empty(2)
    for k in range(2):
        q[k] = gaussian_reception(means[k], sd, alpha[k], beta, eta)
    variance = sd*sd+sv*sv
    for t in range(n):
        if t:
            prior = weights[t-1] @ P
        like = np.empty(2)
        for k in range(2):
            if rec[t]:
                dmean = means[k]+sd*sd/variance*(y[t]-means[k])
                dsd = math.sqrt(sd*sd*sv*sv/variance)
                qr = gaussian_reception(dmean, dsd, alpha[k], beta, eta)
                like[k] = math.exp(-.5*(y[t]-means[k])**2/variance)/math.sqrt(2*math.pi*variance)*qr
            else:
                like[k] = 1-q[k]
        post = prior*like
        weights[t] = post/max(post.sum(), 1e-300)
    return weights


@njit(cache=True)
def moment_track(rec, y, weights, step):
    raw = np.zeros(2)
    mass = np.zeros(2)
    sums = np.zeros(2)
    counts = np.zeros(2)
    out = np.full((len(y), 3), np.nan)
    for t in range(len(y)):
        if rec[t]:
            for k in range(2):
                a = step*weights[t,k]
                raw[k] = (1-a)*raw[k]+a*y[t]
                mass[k] = (1-a)*mass[k]+a
                sums[k] += weights[t,k]*y[t]
                counts[k] += weights[t,k]
        out[t,0] = raw[1]-raw[0]
        if min(mass) > 1e-12:
            out[t,1] = raw[1]/mass[1]-raw[0]/mass[0]
        if min(counts) > 1e-12:
            out[t,2] = sums[1]/counts[1]-sums[0]/counts[0]
    return out
