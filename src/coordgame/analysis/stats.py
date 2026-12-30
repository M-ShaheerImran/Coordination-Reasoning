import hashlib

import numpy as np
from scipy import stats

N_BOOT = 5000


def boot_means(values, rng, n=N_BOOT):
    v = np.asarray(values, float)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    return v[idx].mean(axis=1)


def mean_ci(values, seed=0, n=N_BOOT, alpha=0.05):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    lo, hi = np.quantile(boot_means(v, rng, n), [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def diff_ci(x, y, seed=0, n=N_BOOT, alpha=0.05):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = boot_means(x, rng, n) - boot_means(y, rng, n)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(x.mean() - y.mean()), float(lo), float(hi)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan
    res = stats.spearmanr(x, y)
    return float(res.statistic), float(res.pvalue)


def stable_seed(*parts):
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big")
