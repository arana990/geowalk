"""
Walk-on-spheres (WoS) engine for the Dirichlet problem of the Laplace equation.

This is the lowest layer of the MapGravy kernel. It knows nothing about
geodesy, gravity, or oblique reflection. It solves the pure interior Dirichlet
problem

    Laplace(T) = 0   in  Omega
    T = g          on  boundary(Omega)

by the classical probabilistic (Kakutani) representation:

    T(x) = E[ g(X_tau) ]

where X is a Brownian motion started at x and tau is its first hitting time of
the boundary. Instead of simulating small Brownian steps, we use the
walk-on-spheres acceleration: from the current point we jump directly to a
uniformly random point on the largest sphere centred at the current point that
still fits inside the domain. Each such jump is exact for the Laplace equation,
so no time-step bias is introduced in the interior.

The domain is supplied as an object exposing:
    - dist_to_boundary(x)  -> largest empty-sphere radius at x
    - project(x)           -> nearest boundary point (used when we are eps-close)
    - boundary_value(p)    -> Dirichlet datum g at boundary point p

Design notes
------------
* The engine returns per-path contributions, not just the mean, so the caller
  gets the Monte Carlo standard error for free. This is the native
  self-validation the whole project is built around.
* An explicit RNG (numpy.random.Generator) is threaded through every call.
  Nothing is drawn from global random state. Reproducibility is structural.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Domain(Protocol):
    """Minimal geometric interface the WoS engine depends on."""

    def dist_to_boundary(self, x: np.ndarray) -> float:
        """Radius of the largest ball centred at x contained in the domain (positive inside)."""

    def project(self, x: np.ndarray) -> np.ndarray:
        """Nearest point on the boundary to x."""

    def boundary_value(self, p: np.ndarray) -> float:
        """Dirichlet datum g evaluated at a boundary point p."""


@dataclass
class WoSResult:
    """Outcome of a walk-on-spheres estimate at a single point."""

    estimate: float          # Monte Carlo mean of g(X_tau)
    std_error: float         # standard error of the mean (sigma / sqrt(N))
    n_paths: int
    contributions: np.ndarray  # per-path g(X_tau), kept for diagnostics

    def __repr__(self) -> str:
        return (f"WoSResult(estimate={self.estimate:.6f}, "
                f"std_error={self.std_error:.2e}, n_paths={self.n_paths})")


def _sample_on_unit_sphere(rng: np.ndarray, dim: int) -> np.ndarray:
    """Draw one point uniformly on the unit sphere S^{dim-1}."""
    v = rng.standard_normal(dim)
    return v / np.linalg.norm(v)


def _sample_on_unit_sphere_batch(rng, m: int, dim: int) -> np.ndarray:
    """m pontos uniformes na esfera S^{dim-1}, forma (m, dim)."""
    v = rng.standard_normal((m, dim))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def solve_point(
    x0: np.ndarray,
    domain: Domain,
    rng,
    n_paths: int = 10_000,
    eps: float = 1e-4,
    max_steps: int = 10_000,
) -> WoSResult:
    """
    Estimate T(x0) for the interior Dirichlet Laplace problem by walk-on-spheres.

    Parameters
    ----------
    x0 : array, shape (dim,)
        Evaluation point, strictly inside the domain.
    domain : Domain
        Geometry + boundary datum provider.
    rng : numpy.random.Generator
        Explicit random generator (fixed seed => reproducible result).
    n_paths : int
        Number of independent walks.
    eps : float
        Shell thickness. A walk terminates when within eps of the boundary; the
        datum is read at the projected boundary point. Smaller eps reduces bias
        but costs more steps.
    max_steps : int
        Safety cap on jumps per path.

    Returns
    -------
    WoSResult
    """
    x0 = np.asarray(x0, dtype=float)
    dim = x0.shape[0]
    contributions = np.empty(n_paths, dtype=float)

    for i in range(n_paths):
        x = x0.copy()
        for _ in range(max_steps):
            r = domain.dist_to_boundary(x)
            if r <= eps:
                p = domain.project(x)
                contributions[i] = domain.boundary_value(p)
                break
            x = x + r * _sample_on_unit_sphere(rng, dim)
        else:
            # Did not converge within max_steps: read datum at projection anyway.
            contributions[i] = domain.boundary_value(domain.project(x))

    mean = float(contributions.mean())
    std_err = float(contributions.std(ddof=1) / np.sqrt(n_paths))
    return WoSResult(mean, std_err, n_paths, contributions)
