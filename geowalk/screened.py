"""Screened-Poisson (Δu = V·u + f) by walk-on-spheres with survival weights.

M1 of the program (programa_metodos_estocasticos_trajetoria.md). Generalizes
wos.py: each maximal-sphere jump carries a deterministic survival weight
w = σR/sinh(σR) (σ=√V at the sphere centre), EXACT for constant V, biased
O(R·∇V) for variable V (step-controlled by r_cap). Source term via the ball
Green function. 3D, real exponent.

Feynman–Kac (sign convention Δu − V u = f):

    u(x) = E[ g(X_τ)·∏ w_k  −  Σ source_k ]

The estimator is derived from the ball mean-value property (no Brownian-time
constant), so there is no Δ-vs-½Δ ambiguity.

See docs/superpowers/specs/2026-08-02-m1-screened-poisson-design.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geowalk.wos import _sample_on_unit_sphere


@dataclass
class ScreenedResult:
    """Outcome of a screened-Poisson estimate at a single point."""

    estimate: float
    std_error: float
    n_paths: int
    contributions: np.ndarray

    def __repr__(self) -> str:
        return (f"ScreenedResult(estimate={self.estimate:.6f}, "
                f"std_error={self.std_error:.2e}, n_paths={self.n_paths})")


def _survival_weight(Vk: float, R: float) -> float:
    """σR/sinh(σR) with σ=√Vk; the σ→0 limit is 1. Vk ≥ 0."""
    if Vk <= 0.0:
        return 1.0
    a = np.sqrt(Vk) * R
    if a < 1e-8:
        return 1.0
    return float(a / np.sinh(a))


def _source_step(x: np.ndarray, R: float, f, rng) -> float:
    """One-sample estimate of ∫_{B_R} G_R(0,y) f(y) dy (Laplace ball Green fn, 3D).

    Vol_R · G_R(0,r) = (R²/3)(R/r − 1), with y uniform in the ball
    (r = R·U^{1/3}, direction uniform). Screening of the source is folded into
    the step bias (exact as R→0). The caller subtracts the accumulated result.
    """
    u = rng.random()
    r = R * u ** (1.0 / 3.0)
    direction = _sample_on_unit_sphere(rng, 3)
    y = x + r * direction
    green_vol = (R * R / 3.0) * (R / r - 1.0)
    return green_vol * float(f(y))


def solve_point_screened(
    x0,
    domain,
    rng,
    V,
    f=None,
    n_paths: int = 10_000,
    eps: float = 1e-4,
    r_cap=None,
    max_steps: int = 10_000,
) -> ScreenedResult:
    """Estimate u(x0) for the interior screened-Poisson BVP Δu = V·u + f.

    Parameters
    ----------
    x0 : array, shape (3,)
        Evaluation point, strictly inside the domain.
    domain : Domain
        Exposes dist_to_boundary(x), project(x), boundary_value(p) (same
        protocol as geowalk.wos).
    rng : numpy.random.Generator
        Explicit generator (fixed seed => reproducible).
    V : callable(x) -> float
        Killing rate, ≥ 0. V≡0 recovers Laplace/Poisson.
    f : callable(x) -> float or None
        Source term. None => homogeneous killing (no interior sampling, so the
        walk is bit-for-bit the pure-WoS walk when V≡0 too).
    n_paths, eps, max_steps :
        As in geowalk.wos.solve_point.
    r_cap : float or None
        Cap on sphere radius (bias-control knob for variable V). None => uncapped.
    """
    x0 = np.asarray(x0, dtype=float)
    assert x0.shape[0] == 3, "screened.py is 3D-only in v0.2"
    contributions = np.empty(n_paths, dtype=float)

    for i in range(n_paths):
        x = x0.copy()
        survival = 1.0
        source_acc = 0.0
        for _ in range(max_steps):
            R = domain.dist_to_boundary(x)
            if R <= eps:
                p = domain.project(x)
                contributions[i] = survival * domain.boundary_value(p) - source_acc
                break
            if r_cap is not None and R > r_cap:
                R = r_cap
            Vk = float(V(x))
            if f is not None:
                source_acc += survival * _source_step(x, R, f, rng)
            survival *= _survival_weight(Vk, R)
            x = x + R * _sample_on_unit_sphere(rng, 3)
        else:
            p = domain.project(x)
            contributions[i] = survival * domain.boundary_value(p) - source_acc

    mean = float(contributions.mean())
    std_err = float(contributions.std(ddof=1) / np.sqrt(n_paths))
    return ScreenedResult(mean, std_err, n_paths, contributions)
