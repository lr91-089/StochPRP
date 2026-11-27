# -*- coding: utf-8 -*-
"""
Created on Wed Sep 16 22:24:58 2026

@author: Luis Rocha
"""
# fleet_distributions.py
import math

DEFAULT_BINOMIAL_P = 0.9
DEFAULT_FLEET_DIST = "triangular"


def binomial_pmf(M, p=DEFAULT_BINOMIAL_P):
    support = list(range(0, M + 1))
    pmf = {k: round(math.comb(M, k) * (p ** k) * ((1 - p) ** (M - k)), 4)
           for k in support}
    return support, pmf

def get_start_vehicle(dist):
    if dist == "binomial":
        return 0
    return 1


def triangular_pmf(M, p=None):
    """
    Discrete triangular pmf on support 1..M, peak at the midpoint,
    re-derived per M so it always sums to 1.0 over that support (no
    phantom k=0 state, unlike binomial's 0..M support).
    `p` is accepted (and ignored) only so this has the same call
    signature as the other distributions in the registry.
    """
    support = list(range(1, M + 1))
    n = len(support)
    mode_idx = round((n - 1) / 2)
    weights = [n - abs(i - mode_idx) for i in range(n)]
    total = sum(weights)
    pmf = {support[i]: round(weights[i] / total, 4) for i in range(n)}
    return support, pmf


# Single source of truth for which distribution names are valid,
# both for the CLI's --fleet-dist choices and for build_fleet_config's
# dispatch below. Every entry must accept (M, p) and return
# (support_list, pmf_dict) with support == range(0, M+1).
FLEET_DISTRIBUTIONS = {
    "binomial": binomial_pmf,
    "triangular": triangular_pmf,
}


def get_fleet_pmf(dist, M, p=DEFAULT_BINOMIAL_P):
    try:
        fn = FLEET_DISTRIBUTIONS[dist]
    except KeyError:
        raise ValueError(
            f"Unknown fleet distribution '{dist}'; "
            f"choices: {sorted(FLEET_DISTRIBUTIONS)}"
        )
    return fn(M, p)