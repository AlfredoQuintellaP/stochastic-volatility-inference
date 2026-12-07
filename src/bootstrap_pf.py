"""
Bootstrap particle filter for the TGA-SV model with the one-dimensional state h_t

The key idea is: given (h_t, y_t) the shock eps_t = y_t * exp(-h_t / 2) is known, so
    - the observation density p(y_t | h_t) is available in closed form;
    - the transition h_{t+1} | h_t, y_t is Gaussian.
The usual bootstrap particle filter therefore applies with the state h_t alone.

This file contains: the GED helpers, the simulator, the bootstrap particle filter (with three resampling
schemes and common random numbers), a grid filter used as an (almost) exact reference
"""
import numpy as np
import pandas as pd
from scipy.special import gammaln

PARAM_NAMES = ["mu", "phi", "alpha", "gamma1", "gamma2", "sigma2_eta"]


# ------------------------------------------------------------------ standardized GED(nu)
def ged_scale(nu):
    """
    lambda of the standardized GED(nu): lambda = (2^(-2/nu) Gamma(1/nu) / Gamma(3/nu))^(1/2). For nu = 2 it equals 1.
    """
    return np.exp(0.5 * (gammaln(1.0 / nu) - gammaln(3.0 / nu))) / 2.0 ** (1.0 / nu)


def ged_logpdf(x, nu):
    """
    Log-density of the standardized GED(nu): psi(x) = C exp(-|x|^nu / (2 lambda^nu)). For nu = 2 it is the N(0, 1).
    """
    lam = ged_scale(nu)
    log_c = np.log(nu) - np.log(lam) - (1.0 + 1.0 / nu) * np.log(2.0) - gammaln(1.0 / nu)
    return log_c - 0.5 * np.abs(x / lam) ** nu


def ged_rvs(nu, size, rng):
    """
    Draws from the standardized GED(nu): |eps| = lambda (2 G)^(1/nu) with G ~ Gamma(1/nu, 1), and a random sign.
    """
    g = rng.gamma(1.0 / nu, 1.0, size)
    sign = np.where(rng.random(size) < 0.5, -1.0, 1.0)
    return sign * ged_scale(nu) * (2.0 * g) ** (1.0 / nu)


def mean_abs(nu):
    """
    E|eps| for the standardized GED(nu). For nu = 2 it equals sqrt(2 / pi).
    """
    return 2.0 ** (1.0 / nu) * ged_scale(nu) * np.exp(gammaln(2.0 / nu) - gammaln(1.0 / nu))


# ------------------------------------------------------------------ the model in facto
def f_shock(eps, alpha, gamma1, gamma2, m_abs):
    """
    f(eps; theta) = alpha 1(eps < 0) + gamma1 eps + gamma2 (|eps| - E|eps|).
    """
    return alpha * (eps < 0.0) + gamma1 * eps + gamma2 * (np.abs(eps) - m_abs)


def stationary_moments(theta, nu=2.0):
    """
    Mean and variance of h_t in the stationary regime. Because u_t = f(eps_t) + eta_t is IID, h_t is an AR(1):
        E[h]   = mu + E[f] / (1 - phi),            E[f] = alpha / 2  (eps is symmetric)
        Var[h] = (Var[f] + sigma2_eta) / (1 - phi^2)
    with Var[f] = alpha^2 / 4 + gamma1^2 + gamma2^2 (1 - E|eps|^2) - alpha gamma1 E|eps|.
    """
    mu, phi, alpha, gamma1, gamma2, s2 = theta
    m = mean_abs(nu)
    var_f = alpha ** 2 / 4.0 + gamma1 ** 2 + gamma2 ** 2 * (1.0 - m ** 2) - alpha * gamma1 * m
    return mu + (alpha / 2.0) / (1.0 - phi), (var_f + s2) / (1.0 - phi ** 2)


def simulate_tga_sv(theta, T, nu=2.0, seed=0, burn=2000):
    """
    Simulates T observations of the TGA-SV model. A burn-in is discarded so that h_1 is (almost exactly) stationary.
    Returns a DataFrame with the same columns as the simulated dataset of the project:
    t, h, sigma2, sigma, epsilon, eta, f_epsilon, Return.
    """
    mu, phi, alpha, gamma1, gamma2, s2 = theta
    rng = np.random.default_rng(seed)
    n = T + burn
    eps = rng.standard_normal(n) if nu == 2.0 else ged_rvs(nu, n, rng)
    eta = np.sqrt(s2) * rng.standard_normal(n)
    f = f_shock(eps, alpha, gamma1, gamma2, mean_abs(nu))

    h = np.empty(n)
    h[0] = stationary_moments(theta, nu)[0]
    for t in range(n - 1):
        h[t + 1] = mu + phi * (h[t] - mu) + f[t] + eta[t]
    y = np.exp(0.5 * h) * eps

    sl = slice(burn, n)
    return pd.DataFrame({
        "t": np.arange(1, T + 1), "h": h[sl], "sigma2": np.exp(h[sl]), "sigma": np.exp(0.5 * h[sl]),
        "epsilon": eps[sl], "eta": eta[sl], "f_epsilon": f[sl], "Return": y[sl],
    })


# ------------------------------------------------------------------ common random numbers
def draw_crn(T, n_particles, seed=0):
    """
    All the random numbers of one run of the filter, drawn once. Reusing the same dictionary for every theta
    (common random numbers) makes the estimated likelihood a deterministic function of theta.
        z0: N(0, 1) draws for the initial particles       (N,)
        Z : N(0, 1) draws for the propagation step        (T, N)
        U : Uniform(0, 1) draws for the resampling step    (T, N)
    """
    rng = np.random.default_rng(seed)
    return {"z0": rng.standard_normal(n_particles),
            "Z": rng.standard_normal((T, n_particles)),
            "U": rng.random((T, n_particles))}


# ------------------------------------------------------------------ resampling schemes
def _resample(h, p, u_row, scheme):
    """
    Returns N equally weighted particles from the weighted sample (h, p).
        multinomial: N independent draws from the weighted empirical distribution (discontinuous in theta)
        systematic : one uniform per time step, N equally spaced positions (low variance, discontinuous in theta)
        continuous : stratified uniforms and linear interpolation of the sorted particles (Malik and Pitt, 2011), continuous in theta for fixed random numbers
    """
    N = len(h)
    if scheme == "continuous":
        order = np.argsort(h)
        hs, ps = h[order], p[order]
        cum = np.cumsum(ps)
        knots = cum - 0.5 * ps                       # mid-point of each weight interval
        u = (np.arange(N) + u_row) / N               # stratified uniforms (one per stratum)
        return np.interp(u, knots, hs)               # piecewise-linear inverse of the weighted cdf
    cum = np.cumsum(p)
    cum[-1] = 1.0
    if scheme == "multinomial":
        u = u_row
    elif scheme == "systematic":
        u = (np.arange(N) + u_row[0]) / N
    else:
        raise ValueError("scheme must be 'multinomial', 'systematic' or 'continuous'")
    idx = np.minimum(np.searchsorted(cum, u), N - 1)
    return h[idx]


# ------------------------------------------------------------------ the bootstrap particle filter
def bootstrap_pf(y, theta, n_particles, nu=2.0, crn=None, seed=0, resampling="systematic", diagnostics=False):
    """
    Bootstrap particle filter for the TGA-SV model with state h_t. At each date t:
      1. weight:      w_n = p(y_t | h_t^n) = psi(eps) exp(-h/2),  with eps = y_t exp(-h/2)
      2. likelihood:  p_hat(y_t | y_1:t-1) = mean(w_n)
      3. resample:    N equally weighted particles from the weighted sample
      4. propagate:   h_{t+1} = mu + phi (h_t - mu) + f(eps_t) + eta_t, using the observed y_t (through eps_t)
    Returns the estimated log-likelihood (sum of the logs of the one-step predictive densities) and, if diagnostics=True, a DataFrame with the log-likelihood increments, the ESS and the filtered mean/sd of h_t.
    """
    mu, phi, alpha, gamma1, gamma2, s2 = theta
    y = np.asarray(y, dtype=float)
    T, N = len(y), n_particles
    if crn is None:
        crn = draw_crn(T, N, seed)
    assert crn["Z"].shape == (T, N) and crn["U"].shape == (T, N) and crn["z0"].shape == (N,), "CRN shape mismatch"

    m_abs = mean_abs(nu)
    sd_eta = np.sqrt(s2)
    mean_h, var_h = stationary_moments(theta, nu)
    h = mean_h + np.sqrt(var_h) * crn["z0"]                 # particles for h_1

    loglik = 0.0
    if diagnostics:
        inc, ess, fmean, fsd = (np.empty(T) for _ in range(4))

    for t in range(T):
        with np.errstate(over="ignore", invalid="ignore"):
            eps = y[t] * np.exp(-0.5 * h)
            logw = ged_logpdf(eps, nu) - 0.5 * h            # log p(y_t | h_t)
        mx = logw.max()
        if not np.isfinite(mx):                             # extreme parameter values, the proposal must be rejected
            return (-np.inf, None) if diagnostics else -np.inf
        w = np.exp(logw - mx)
        sw = w.sum()
        inc_t = mx + np.log(sw / N)                         # log of the mean weight, computed stably
        loglik += inc_t
        p = w / sw
        if diagnostics:
            inc[t] = inc_t
            ess[t] = 1.0 / np.sum(p ** 2)
            fmean[t] = np.sum(p * h)
            fsd[t] = np.sqrt(np.sum(p * (h - fmean[t]) ** 2))
        if t < T - 1:
            h_res = _resample(h, p, crn["U"][t], resampling)
            with np.errstate(over="ignore", invalid="ignore"):
                eps_res = y[t] * np.exp(-0.5 * h_res)
                h = mu + phi * (h_res - mu) + f_shock(eps_res, alpha, gamma1, gamma2, m_abs) + sd_eta * crn["Z"][t]

    if not diagnostics:
        return loglik
    return loglik, pd.DataFrame({"t": np.arange(1, T + 1), "y": y, "loglik_increment": inc, "ess": ess,
                                 "filtered_h_mean": fmean, "filtered_h_sd": fsd})


# ------------------------------------------------------------------ grid filter (almost exact reference)
def grid_filter_loglik(y, theta, nu=2.0, n_grid=600, n_sd=7.0):
    """
    Deterministic filter on a grid for h_t (the state is one-dimensional, so the model becomes a hidden Markov model with n_grid states). The log-likelihood has no Monte Carlo noise; its only error is the discretization, which is checked by changing n_grid. Used as a reference for the particle filters.
    """
    mu, phi, alpha, gamma1, gamma2, s2 = theta
    y = np.asarray(y, dtype=float)
    m_abs = mean_abs(nu)
    mean_h, var_h = stationary_moments(theta, nu)
    sd_h = np.sqrt(var_h)
    g = np.linspace(mean_h - n_sd * sd_h, mean_h + n_sd * sd_h, n_grid)

    pi = np.exp(-0.5 * ((g - mean_h) / sd_h) ** 2)          # prior of h_1 on the grid
    pi /= pi.sum()
    loglik = 0.0
    for t, yt in enumerate(y):
        eps = yt * np.exp(-0.5 * g)
        lik = np.exp(ged_logpdf(eps, nu) - 0.5 * g)         # p(y_t | h_t = grid point)
        joint = pi * lik
        inc = joint.sum()
        loglik += np.log(inc)
        if t < len(y) - 1:
            filt = joint / inc
            m = mu + phi * (g - mu) + f_shock(eps, alpha, gamma1, gamma2, m_abs)   # mean of h_{t+1} given h_t, y_t
            logK = -0.5 * ((g[None, :] - m[:, None]) ** 2) / s2                    # log transition kernel
            logK -= logK.max(axis=1, keepdims=True)                                # avoids rows that underflow to zero
            K = np.exp(logK)
            K /= K.sum(axis=1, keepdims=True)
            pi = filt @ K
    return loglik


# ------------------------------------------------------------------ parameter transformations
def to_unconstrained(theta):
    """
    theta = (mu, phi, alpha, gamma1, gamma2, sigma2_eta)  ->  u = (c, a, alpha, gamma1, gamma2, s) with
    c = mu (1 - phi) (the parametrization of Harvey and Shephard used in the paper), a = atanh(phi), s = log(sigma2_eta).
    """
    mu, phi, alpha, gamma1, gamma2, s2 = theta
    return np.array([mu * (1.0 - phi), np.arctanh(phi), alpha, gamma1, gamma2, np.log(s2)])


def from_unconstrained(u):
    """
    Inverse of to_unconstrained.
    """
    c, a, alpha, gamma1, gamma2, s = u
    phi = np.tanh(a)
    return np.array([c / (1.0 - phi), phi, alpha, gamma1, gamma2, np.exp(s)])


# ------------------------------------------------------------------ maximum likelihood
def fit_mle(y, start, n_particles=1000, nu=2.0, seed=0, resampling="continuous", maxiter=3000):
    """
    Maximum likelihood with the bootstrap particle filter. The log-likelihood is estimated with the SAME random numbers for every theta (common random numbers) and maximized over u = to_unconstrained(theta) with Nelder-Mead.
    Returns a dictionary with the estimate (theta, u), the maximized estimated log-likelihood, the number of likelihood evaluations and the optimizer message.
    """
    from scipy.optimize import minimize
    y = np.asarray(y, dtype=float)
    crn = draw_crn(len(y), n_particles, seed)

    def neg_loglik(u):
        theta = from_unconstrained(u)
        if not np.all(np.isfinite(theta)) or abs(theta[1]) >= 0.9999:
            return 1e10
        ll = bootstrap_pf(y, theta, n_particles, nu=nu, crn=crn, resampling=resampling)
        return 1e10 if not np.isfinite(ll) else -ll

    res = minimize(neg_loglik, to_unconstrained(start), method="Nelder-Mead",
                   options=dict(maxiter=maxiter, maxfev=maxiter, xatol=1e-3, fatol=1e-3, adaptive=True))
    return {"theta": from_unconstrained(res.x), "u": res.x, "loglik": -res.fun, "n_eval": res.nfev,
            "success": res.success, "message": res.message, "neg_loglik": neg_loglik}


def numerical_hessian(f, x, step=0.03):
    """
    Central-difference Hessian of f at x.
    """
    d = len(x)
    H = np.zeros((d, d))
    for i in range(d):
        for j in range(i, d):
            ei, ej = np.zeros(d), np.zeros(d)
            ei[i], ej[j] = step, step
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * step ** 2)
    return H


def standard_errors(neg_loglik, u_hat, step=0.03):
    """
    Standard errors of theta_hat from the inverse Hessian of the negative log-likelihood in the unconstrained parametrization u, mapped to theta with the delta method (numerical Jacobian of u -> theta).
    Returns (se, eigenvalues of the Hessian, covariance matrix of theta_hat). If the Hessian is not positive definite, se and the covariance are filled with NaN.
    """
    H = numerical_hessian(neg_loglik, u_hat, step)
    eig = np.linalg.eigvalsh(H)
    if eig.min() <= 0:
        d = len(u_hat)
        return np.full(d, np.nan), eig, np.full((d, d), np.nan)
    cov_u = np.linalg.inv(H)
    d = len(u_hat)
    J = np.zeros((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = 1e-5
        J[:, j] = (from_unconstrained(u_hat + e) - from_unconstrained(u_hat - e)) / 2e-5
    cov_theta = J @ cov_u @ J.T
    return np.sqrt(np.diag(cov_theta)), eig, cov_theta


# ------------------------------------------------------------------ data and Monte Carlo helpers
def load_or_simulate(path, theta, T, seed=3, nu=2.0):
    """
    Loads the simulated dataset of the project if the file exists (so that all the methods are compared on the same data), otherwise simulates one with simulate_tga_sv. Returns the DataFrame and a string saying where it came from.
    """
    import os
    if os.path.exists(path):
        return pd.read_csv(path), f"loaded from {os.path.basename(path)}"
    return simulate_tga_sv(theta, T, nu=nu, seed=seed), f"simulated with simulate_tga_sv(seed={seed})"


def mc_replication(args):
    """
    One replication of the Monte Carlo experiment: simulate a dataset, maximize the particle-filter likelihood from the common starting point, and compute the standard errors. Defined at module level so that it can be sent to worker processes. args = (seed, T, theta_true, start, n_particles, nu).
    """
    import time
    seed, T, theta_true, start, n_particles, nu = args
    y = simulate_tga_sv(theta_true, T, nu=nu, seed=seed)["Return"].values
    t0 = time.time()
    fit = fit_mle(y, start, n_particles=n_particles, nu=nu, seed=1000 + seed)
    se, eig, _ = standard_errors(fit["neg_loglik"], fit["u"])
    out = {"seed": seed, "loglik": fit["loglik"], "n_eval": fit["n_eval"], "success": fit["success"],
           "hessian_pd": bool(eig.min() > 0), "seconds": time.time() - t0}
    out.update({name: v for name, v in zip(PARAM_NAMES, fit["theta"])})
    out.update({"se_" + name: v for name, v in zip(PARAM_NAMES, se)})
    return out
