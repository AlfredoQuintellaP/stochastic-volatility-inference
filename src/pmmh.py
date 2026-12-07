"""
Particle marginal Metropolis-Hastings (PMMH) for the TGA-SV model, plus MCMC diagnostics

The sampler works on the unconstrained parameters u = (c, a, alpha, gamma1, gamma2, s) of src/bootstrap_pf.py
(c = mu (1 - phi), phi = tanh(a), sigma2_eta = exp(s)); the priors are written for theta and a Jacobian is added.
"""
import numpy as np

from src.bootstrap_pf import bootstrap_pf, from_unconstrained, to_unconstrained, PARAM_NAMES

# ------------------------------------------------------------------ prior
PRIOR = {
    "mu": "N(0, 3^2)",
    "phi": "Uniform(-1, 1)",
    "alpha": "N(0, 0.5^2)",
    "gamma1": "N(0, 0.5^2)",
    "gamma2": "N(0, 0.5^2)",
    "sigma2_eta": "Inverse-Gamma(shape 2, scale 0.1)",
}


def log_prior_theta(theta):
    """
    Log prior density of theta = (mu, phi, alpha, gamma1, gamma2, sigma2_eta), up to a constant.
    """
    mu, phi, alpha, gamma1, gamma2, s2 = theta
    if not (-1.0 < phi < 1.0) or s2 <= 0.0:
        return -np.inf
    lp = -0.5 * (mu / 3.0) ** 2
    lp += sum(-0.5 * (x / 0.5) ** 2 for x in (alpha, gamma1, gamma2))
    lp += -(2.0 + 1.0) * np.log(s2) - 0.1 / s2            # Inverse-Gamma(2, 0.1)
    return lp


def log_prior_u(u):
    """
    Log prior density of u. The Jacobian of (mu, phi, sigma2) -> (c, a, s) is (1 + phi) sigma2.
    """
    theta = from_unconstrained(u)
    lp = log_prior_theta(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + np.log((1.0 + theta[1]) * theta[5])


# ------------------------------------------------------------------ the sampler
def pmmh(y, u0, n_iter, n_particles, proposal_cov, seed=0, nu=2.0, resampling="systematic"):
    """
    PMMH with a Gaussian random-walk proposal in u. Each iteration:
      1. propose u' = u + L z, with L L' = proposal_cov;
      2. estimate the likelihood at u' with a bootstrap particle filter with FRESH random numbers;
      3. accept with probability min(1, [p_hat(y | u') prior(u')] / [p_hat(y | u) prior(u)]), where the estimate
         at the current state u is the one stored when u was accepted (it is NOT recomputed).
    Returns a dictionary with the chain in u and in theta, the log-likelihood estimates and the acceptance record.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    d = len(u0)
    L = np.linalg.cholesky(proposal_cov)

    u = np.array(u0, dtype=float)
    ll = bootstrap_pf(y, from_unconstrained(u), n_particles, nu=nu, seed=int(rng.integers(2 ** 31)), resampling=resampling)
    lp = log_prior_u(u)
    chain_u = np.empty((n_iter, d))
    chain_ll = np.empty(n_iter)
    accepted = np.zeros(n_iter, dtype=bool)

    for i in range(n_iter):
        u_new = u + L @ rng.standard_normal(d)
        lp_new = log_prior_u(u_new)
        if np.isfinite(lp_new):
            ll_new = bootstrap_pf(y, from_unconstrained(u_new), n_particles, nu=nu,
                                  seed=int(rng.integers(2 ** 31)), resampling=resampling)
            if np.isfinite(ll_new) and np.log(rng.random()) < (ll_new + lp_new) - (ll + lp):
                u, ll, lp = u_new, ll_new, lp_new
                accepted[i] = True
        chain_u[i] = u
        chain_ll[i] = ll

    theta = np.array([from_unconstrained(row) for row in chain_u])
    return {"u": chain_u, "theta": theta, "loglik": chain_ll, "accepted": accepted}


# ------------------------------------------------------------------ diagnostics
def effective_sample_size(x):
    """
    Effective sample size of one chain: n / (1 + 2 sum of autocorrelations), summing the autocorrelations in
    consecutive pairs until a pair becomes negative (Geyer's initial positive sequence).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * n)
    acov = np.fft.irfft(f * np.conj(f))[:n] / n
    if acov[0] == 0:
        return float(n)
    rho = acov / acov[0]
    tau = 1.0
    for k in range(1, n - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        tau += 2.0 * pair
    return float(n / tau)


def split_rhat(chains):
    """
    Split R-hat of Gelman et al. for an array of shape (n_chains, n_draws): each chain is cut in two halves
    and the between/within variance ratio is computed on the 2 * n_chains pieces. Values close to 1 are good.
    """
    chains = np.asarray(chains, dtype=float)
    n = chains.shape[1] // 2
    parts = np.concatenate([chains[:, :n], chains[:, n:2 * n]], axis=0)
    w = parts.var(axis=1, ddof=1).mean()
    b = n * parts.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / w))
