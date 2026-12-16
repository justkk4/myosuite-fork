# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Checks of the bound of ``myosuite.terms.distribution_reward`` that need no training.

1. The optimum: the largest mean ``E_q[b(log p* - log q)]`` of a bounded log ratio over a random search of discrete
   distributions ``q``, for the clip and for ``c * tanh(r / c)``, against ``q = p*``, whose mean is 0. One state lies
   outside the target's support.
2. The dimension: the share of frames beyond the clip when ``p*`` and ``q`` are Gaussians whose means are one target
   SD apart in each of ``d`` dimensions. ``log p* - log q`` is then normal under ``q``, with mean ``-d / 2`` and
   variance ``d``.

    python scripts/distribution_matching_bound.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

BOUNDS = {
    "clip": lambda r, c: np.clip(r, -c, c),
    "tanh": lambda r, c: c * np.tanh(r / c),
}


def best_mean(
    p: np.ndarray, bound: str, c: float, rng: np.random.Generator
) -> tuple[float, float]:
    """The largest mean of the bounded log ratio over the searched ``q``, and that ``q``'s L1 distance from ``p``."""
    n = len(p)
    qs = np.concatenate(
        [rng.dirichlet(np.ones(n) * a, size=200_000) for a in (0.1, 1.0, 10.0)]
        + [
            np.clip(p + rng.normal(0, s, (200_000, n)), 0, None)
            for s in (1e-3, 1e-2, 1e-1)
        ]
        + [
            (1 - e) * p + e * np.eye(n)[-1]
            for e in np.linspace(1e-4, 0.5, 2000)[:, None, None]
        ]
    )
    qs /= qs.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(p) - np.log(
            qs
        )  # -inf on the state outside the support, +inf where q is 0
    j = np.where(qs > 0, qs * BOUNDS[bound](r, c), 0.0).sum(-1)
    i = int(j.argmax())
    return float(j[i]), float(np.abs(qs[i] - p).sum())


def main() -> None:
    """Print both checks."""
    rng = np.random.default_rng(0)
    p = np.r_[rng.dirichlet(np.ones(5)), 0.0]
    print("1. largest mean over q (q = p* gives 0)")
    for bound in BOUNDS:
        for c in (0.5, 0.9, 1.0, 1.5, 3.0, 10.0):
            j, dist = best_mean(p, bound, c, rng)
            print(f"   {bound} c={c:<4}: {j:+.1e} at |q - p*|_1 = {dist:.3f}")
    print(
        "   slope of c*tanh(r/c) at r = -c, -2c, -3c:",
        [round(float(np.cosh(k) ** -2), 4) for k in (1, 2, 3)],
    )
    print(
        "2. share of frames below -10 with means one SD apart in each of d dimensions"
    )
    for d in (1, 2, 5, 10, 20):
        print(f"   d={d:<2}: {stats.norm.cdf((-10 + d / 2) / np.sqrt(d)):.2e}")


if __name__ == "__main__":
    main()
