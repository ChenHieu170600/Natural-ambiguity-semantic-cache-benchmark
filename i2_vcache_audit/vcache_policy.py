#!/usr/bin/env python3
"""Independent CPU implementation of the audited vCache policy equations."""
from __future__ import annotations

import collections
import math

import numpy as np
from scipy.special import expit, ndtri

VARIANCE_MAP = {
    6: .035445, 7: .028285, 8: .026436, 9: .021349, 10: .019371, 11: .012615,
    12: .011433, 13: .010228, 14: .009963, 15: .009253, 16: .011674, 17: .013015,
    18: .010897, 19: .011841, 20: .013081, 21: .010585, 22: .014255, 23: .012058,
    24: .013002, 25: .011715, 26: .008390, 27: .008839, 28: .010628, 29: .009899,
    30: .008033, 31: .004570, 32: .007335, 33: .008932, 34: .007290, 35: .007445,
    36: .007610, 37: .011423, 38: .011233, 39: .006783, 40: .005233, 41: .008720,
    42: .010005, 43: .011990, 44: .009770, 45: .018910, 46: .015130, 47: .021090,
    48: .015310,
}
EPSILON = np.linspace(1e-6, 1 - 1e-6, 50)
EPSILON_Z = ndtri(1 - EPSILON)
EPSILON_KEEP = 1 - EPSILON


class VCacheState:
    __slots__ = ("counts", "n", "beta", "dirty", "fit", "tau_cache")

    def __init__(self):
        self.counts = collections.defaultdict(int)
        self.n = 0
        self.beta = np.asarray([0.0, 1.0])
        self.dirty = True
        self.fit = None
        self.tau_cache = {}

    def observe(self, score: float, label: int) -> None:
        self.counts[(round(float(score), 3), int(label))] += 1
        self.n += 1
        self.dirty = True
        self.tau_cache.clear()


def fit_vcache(state: VCacheState):
    """Fit the per-entry logistic model and return rounded (t_hat, gamma, var_t)."""
    if not state.dirty:
        return state.fit
    state.dirty = False
    if state.n < 6:
        state.fit = None
        return None
    labels_present = {label for (_, label), count in state.counts.items() if count}
    if len(labels_present) < 2:
        state.fit = None
        return None

    rows = [(score, label, count) for (score, label), count in state.counts.items()]
    x = np.asarray([row[0] for row in rows], dtype=float)
    y = np.asarray([row[1] for row in rows], dtype=float)
    count = np.asarray([row[2] for row in rows], dtype=float)
    beta = state.beta.copy()

    # Aggregated-observation IRLS computes the same unregularized two-parameter MLE.
    for _ in range(40):
        z = np.clip(beta[0] + beta[1] * x, -40, 40)
        probability = expit(z)
        residual = count * (y - probability)
        weight = count * probability * (1 - probability)
        g0 = float(residual.sum())
        g1 = float(residual @ x)
        h00 = float(weight.sum())
        h01 = float(weight @ x)
        h11 = float(weight @ (x * x))
        determinant = h00 * h11 - h01 * h01
        if determinant <= 1e-14 or not math.isfinite(determinant):
            break
        step0 = (h11 * g0 - h01 * g1) / determinant
        step1 = (-h01 * g0 + h00 * g1) / determinant
        scale = max(1.0, abs(step0) / 10.0, abs(step1) / 50.0)
        beta += (step0 / scale, step1 / scale)
        if max(abs(step0 / scale), abs(step1 / scale)) < 1e-8:
            break

    raw_intercept, raw_gamma = map(float, beta)
    state.beta = beta
    if not math.isfinite(raw_intercept + raw_gamma):
        state.fit = None
        return None

    # The inspected repository floors rather than rejects a non-positive fit.
    gamma_for_threshold = max(raw_gamma, 1e-6)
    threshold = float(np.clip(-raw_intercept / gamma_for_threshold, 0, 1))
    positives = x[y == 1]
    negatives = x[y == 0]
    perfect = float(np.min(positives)) > float(np.max(negatives))
    if perfect:
        variance = VARIANCE_MAP.get(state.n, VARIANCE_MAP[48])
    else:
        # Match the repository: probabilities come from the raw fitted model,
        # while the delta-method gradient uses the positive slope floor.
        probability = expit(np.clip(raw_intercept + raw_gamma * x, -40, 40))
        weight = count * probability * (1 - probability)
        h00 = float(weight.sum())
        h01 = float(weight @ x)
        h11 = float(weight @ (x * x))
        determinant = h00 * h11 - h01 * h01
        if determinant <= 1e-14:
            state.fit = None
            return None
        cov00, cov01, cov11 = h11 / determinant, -h01 / determinant, h00 / determinant
        grad0 = -1 / gamma_for_threshold
        grad1 = raw_intercept / (gamma_for_threshold * gamma_for_threshold)
        variance = max(
            0.0,
            grad0 * grad0 * cov00 + 2 * grad0 * grad1 * cov01 + grad1 * grad1 * cov11,
        )

    # Repository-fidelity correction missing from both original clean-room scripts.
    state.fit = (round(threshold, 3), round(gamma_for_threshold, 3), variance)
    return state.fit


def vcache_tau(state: VCacheState, score: float, delta: float):
    score = round(float(score), 3)
    cache_key = (score, delta)
    if not state.dirty and cache_key in state.tau_cache:
        return state.tau_cache[cache_key]
    fit = fit_vcache(state)
    if fit is None:
        return None
    threshold, gamma, variance = fit
    upper_thresholds = np.clip(threshold + EPSILON_Z * math.sqrt(variance), 0, 1)
    correctness_lower_bounds = EPSILON_KEEP * expit(gamma * (score - upper_thresholds))
    taus = 1 - delta / (1 - correctness_lower_bounds)
    tau = round(float(np.min(taus)), 5)
    state.tau_cache[cache_key] = tau
    return tau
