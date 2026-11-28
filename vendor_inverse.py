"""Exact margin inversion and binomial tolerance ranks."""
import numpy as np
from scipy.stats import binom


def last_unsafe_margin(prediction, duration, tau=2., delta=5.):
    batches, n = prediction.shape
    a = prediction-np.arange(n)[None, :]*tau
    residual = duration-prediction
    prefix = np.maximum.accumulate(a, axis=1)
    threshold = np.zeros(batches)
    for i in range(1, n):
        ai = a[:, i]
        previous_max = prefix[:, i-1]
        for k in range(i):
            b = residual[:, k]-residual[:, i]-delta
            # U <= delta: w_i = max(a_i, previous_max+U-delta).
            upper = np.minimum(0., a[:, k]+b-previous_max)
            invalid = (ai < a[:, k]+b) & (upper > -delta)
            threshold = np.maximum(threshold, np.where(invalid, delta+upper, 0.))
            if k > 0:
                previous_k = prefix[:, k-1]
                lower = np.maximum(-delta, ai-previous_k-b)
                invalid = (previous_max < previous_k+b) & (lower < 0.)
                threshold = np.maximum(threshold, np.where(invalid, delta, 0.))
            # U >= delta: w_i = max_j[a_j+(i-j)(U-delta)].
            # Since w_i-w_k >= (i-k)(U-delta), b<=0 cannot violate here.
            active = np.flatnonzero(b > 0.)
            if not len(active):
                continue
            aa = a[active]
            bb = b[active]
            for j in range(k+1):
                t = i-k+j
                rhs = aa[:, j]+bb
                zero_slope_invalid = aa[:, t] < rhs
                ids = np.flatnonzero(zero_slope_invalid)
                if not len(ids):
                    continue
                values = aa[ids]
                rhs_values = rhs[ids]
                upper = np.min((rhs_values[:, None]-values[:, :t]) / (t-np.arange(t))[None, :], axis=1)
                if t < i:
                    lower = np.maximum(0., np.max((rhs_values[:, None]-values[:, t+1:i+1]) /
                        (t-np.arange(t+1, i+1))[None, :], axis=1))
                else:
                    lower = np.zeros(len(ids))
                valid = upper > lower
                original_ids = active[ids[valid]]
                np.maximum.at(threshold, original_ids, delta+upper[valid])
    return threshold


def tolerance_index(count, alpha, beta):
    indices = np.arange(1, count+1)
    failure_bound = binom.sf(indices-1, count, 1-alpha)
    eligible = np.flatnonzero(failure_bound <= beta)
    if not len(eligible):
        raise ValueError("Insufficient calibration batches for finite tolerance bound")
    k = int(eligible[0]+1)
    return k, float(failure_bound[k-1])
