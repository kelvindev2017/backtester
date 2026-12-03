"""Bayesian Online Changepoint Detection (Adams & MacKay 2007) as a trend signal.

Daily returns are modelled as Normal with an unknown mean and variance (Normal-Gamma prior). After every close the
model updates how likely each "run length" is (days since the last change in the return pattern), with a constant
chance 1 / ``expected_days`` of a change each day. The trend signal is the chance that the mean return of the
current run is above zero, averaged over the run lengths: ``p_up``. A holding is on while ``p_up`` > 0.5.

Each new run starts from a prior whose variance is the long (252-day EWMA) variance known up to the day before, so
nothing from the future is used. Study: /mnt/project-files/analysis/bocpd-study-2026-12-01.md (read monthly with
``expected_days`` about 1000 it beat the 200-day line in the 5-ETF mix; read daily it whipsawed).
"""

import math

import numpy as np
import pandas as pd

PRIOR_SHAPE = 3.0      # Gamma shape of the prior on the variance (about 6 days' worth of evidence)
PRIOR_KAPPA = 1.0      # pseudo-days behind the prior mean of 0
MAX_RUN = 1500         # run lengths beyond this are folded into the last one
_CACHE = {}


def _normal_cdf(z):
    """Standard normal CDF (Abramowitz & Stegun 7.1.26, error < 1.5e-7), vectorised without scipy."""

    x = np.abs(z) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-x * x)
    return 0.5 * (1.0 + np.sign(z) * erf)


def p_up(returns, expected_days, check=None):
    """Chance the current run's mean return is above 0, at each close in ``returns`` (a Series of daily returns).

    ``check``: boolean array, the closes where the chance is needed (others are NaN), to save time.
    """

    x = pd.Series(returns, dtype=float)
    key = (int(expected_days), len(x), x.index[0] if len(x) else None, x.index[-1] if len(x) else None,
           float(np.nansum(x.to_numpy())), None if check is None else int(np.asarray(check).sum()))
    if key in _CACHE:
        return _CACHE[key]
    values = x.fillna(0.0).to_numpy()
    valid = x.notna().to_numpy()
    n = len(values)
    need = np.ones(n, bool) if check is None else np.asarray(check, bool)
    prior_var = pd.Series(values ** 2).ewm(span=252, min_periods=20).mean().shift(1).to_numpy()
    first = float(np.mean(values[valid][:20] ** 2)) if valid.any() else 1e-4
    prior_var = np.where(np.isnan(prior_var), first, prior_var)
    prior_var = np.maximum(prior_var, 1e-10)
    hazard = 1.0 / max(float(expected_days), 1.0)
    a0, k0 = PRIOR_SHAPE, PRIOR_KAPPA
    # The shape after r days is a0 + r/2 whatever the data, so the log-gamma terms are fixed per run length.
    shapes = a0 + np.arange(MAX_RUN + 1) / 2.0
    lg_ratio = np.array([math.lgamma(a + 0.5) - math.lgamma(a) for a in shapes])
    w = np.array([1.0])
    b = np.array([a0 * prior_var[0]])
    m = np.array([0.0])
    k = np.array([k0])
    out = np.full(n, np.nan)
    for t in range(n):
        if not valid[t]:
            continue
        xt = values[t]
        size = len(w)
        a = shapes[:size]
        scale2 = b * (k + 1) / (a * k)
        df = 2 * a
        log_pred = lg_ratio[:size] - 0.5 * np.log(df * np.pi * scale2) - (df + 1) / 2 * np.log1p((xt - m) ** 2 / (scale2 * df))
        pred = w * np.exp(log_pred - log_pred.max())
        w = np.concatenate([[pred.sum() * hazard], pred * (1 - hazard)])
        w /= w.sum()
        m_new = (k * m + xt) / (k + 1)
        b = np.concatenate([[a0 * prior_var[t]], b + k * (xt - m) ** 2 / (2 * (k + 1))])
        m = np.concatenate([[0.0], m_new])
        k = np.concatenate([[k0], k + 1])
        if len(w) > MAX_RUN:
            w[MAX_RUN - 1] += w[MAX_RUN:].sum()
            w, b, m, k = w[:MAX_RUN], b[:MAX_RUN], m[:MAX_RUN], k[:MAX_RUN]
        if need[t]:
            a = shapes[:len(w)]
            df = 2 * a
            # Student-t for the mean, approximated by a Normal with the t's variance (df >= 6 here).
            sd = np.sqrt(b / (a * k) * df / (df - 2))
            out[t] = float((w * _normal_cdf(m / sd)).sum())
    result = pd.Series(out, index=x.index)
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[key] = result
    return result
