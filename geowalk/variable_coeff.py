"""Variable-coefficient (divergence-form) BVP  ∇·(K∇u)=0  by the Liouville map.

M2 of the program (programa_metodos_estocasticos_trajetoria.md), Route C of
docs/superpowers/specs/2026-08-02-m2-variable-coefficient-design.md.

The math (verified in the spec by finite differences). For K>0, C²,

    ∇·(K∇u) = 0            in Ω,   u = g on ∂Ω,

write u = v/√K.  The first-order (drift) terms cancel and what is left is a
screened-Poisson equation WITHOUT drift:

    Δv = V·v,     v = √K·u,     V = Δ√K / √K.

That is *exactly* the equation geowalk.screened.solve_point_screened (M1)
already solves. So for smooth K, M2 is a thin wrapper over M1:

    1. rescale the boundary datum   g(p) -> √K(p)·g(p)   (this is v on ∂Ω),
    2. solve  Δv = V·v  with survival weights (M1),
    3. return  u(x0) = v(x0) / √K(x0).

There is NO drift step here. The estimator inherits M1's centre-of-cell bias
in V: the survival weight √V·R/sinh(√V·R) is EXACT for constant V and biased
O(R·‖∇V‖) for variable V — a step bias, honest and controllable by r_cap, not
a new drift bias. See §2.1 / §5 of the spec.

Honest limits (first cut, K smooth):
  * K must be C² so Δ√K exists. Discontinuous/layered K (interface deltas in
    ∇ln K, singular Δ√K) is DEFERRED (needs Euler–Maruyama or a transmission
    condition — spec §7). Not implemented here.
  * V must be ≥ 0 (sub-resonant / moderate Péclet). V<0 would need the sin-weight
    of helmholtz.py (resonance caveat). screened.py treats V≤0 as weight 1, so
    passing V<0 here silently drops the killing — do not. Routing to helmholtz
    is DEFERRED (spec §2.5, §3-F3).
  * High, drift-dominated Péclet is OPEN for every route (spec §2.5).

numpy only; explicit Generator; reuses ScreenedResult and the validated M1
engine untouched (architectural invariant preserved, spec §5).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from geowalk.screened import ScreenedResult, solve_point_screened


class _LiouvilleDomain:
    """Wraps a Dirichlet domain so its datum becomes v = √K·g on the boundary.

    Geometry (dist_to_boundary, project) is forwarded verbatim — the domain of v
    is the same Ω. Only the boundary value is rescaled by √K(p).
    """

    def __init__(self, base, sqrtK: Callable[[np.ndarray], float]):
        self._base = base
        self._sqrtK = sqrtK

    def dist_to_boundary(self, x):
        return self._base.dist_to_boundary(x)

    def project(self, x):
        return self._base.project(x)

    def boundary_value(self, p):
        return float(self._sqrtK(p)) * float(self._base.boundary_value(p))


def _fd_potential(K: Callable[[np.ndarray], float], h: float = 1e-4):
    """Build V(x) = Δ√K/√K by central finite differences of √K (Fork F4).

    Δ√K ≈ Σ_i [√K(x+h e_i) − 2√K(x) + √K(x−h e_i)] / h².  Second-order accurate,
    O(h²) truncation, but roundoff grows as O(ε_mach/h²): h=1e-4 keeps both near
    ~1e-8 for O(1) √K. This injects a DIFFERENTIATION bias on top of the step
    bias and is NOT the path the gates validate — the gates pass V analytically.
    Prefer supplying `potential` in closed form whenever K is known.
    """

    def V(x):
        x = np.asarray(x, dtype=float)
        sq = lambda y: np.sqrt(float(K(y)))
        c = sq(x)
        lap = 0.0
        for i in range(x.shape[0]):
            e = np.zeros_like(x)
            e[i] = h
            lap += sq(x + e) - 2.0 * c + sq(x - e)
        lap /= h * h
        return lap / c

    return V


def solve_point_variable_coeff(
    x0,
    domain,
    rng,
    K: Callable[[np.ndarray], float],
    potential: Optional[Callable[[np.ndarray], float]] = None,
    n_paths: int = 10_000,
    eps: float = 1e-4,
    r_cap=None,
    max_steps: int = 10_000,
) -> ScreenedResult:
    """Estimate u(x0) for  ∇·(K∇u)=0,  u=g on ∂Ω,  via the Liouville transform.

    v = √K·u solves the drift-free screened-Poisson  Δv = V·v  with
    V = Δ√K/√K; v is solved by M1 (solve_point_screened) and u(x0)=v(x0)/√K(x0).
    First cut: K∈C² smooth, V≥0 (Route C of the design; discontinuous K, V<0
    routing, and high Péclet are deferred — see module docstring).

    Parameters
    ----------
    x0 : array, shape (3,)
        Evaluation point, strictly inside the domain.
    domain : Domain
        Same protocol as geowalk.wos: dist_to_boundary(x), project(x),
        boundary_value(p) returns the ORIGINAL Dirichlet datum g(p).
    rng : numpy.random.Generator
        Explicit generator (fixed seed => reproducible).
    K : callable(x) -> float
        Conductivity / permeability, > 0, C².
    potential : callable(x) -> float or None
        V = Δ√K/√K, must be ≥ 0. None => estimate by central finite differences
        of √K (Fork F4, adds a differentiation bias — documented, not the gate
        path).
    n_paths, eps, max_steps :
        As in geowalk.screened.solve_point_screened.
    r_cap : float or None
        Sphere-radius cap: the M1 step-bias knob for variable V. None => uncapped.

    Returns
    -------
    ScreenedResult
        estimate / std_error / contributions are those of u (v rescaled by
        1/√K(x0)). The native std_error is Monte-Carlo noise only — it is BLIND
        to the step/differentiation bias (CLAUDE.md §1).
    """
    x0 = np.asarray(x0, dtype=float)
    sqrtK = lambda y: np.sqrt(float(K(y)))
    V = potential if potential is not None else _fd_potential(K)

    domain_v = _LiouvilleDomain(domain, sqrtK)
    res_v = solve_point_screened(
        x0, domain_v, rng, V, f=None,
        n_paths=n_paths, eps=eps, r_cap=r_cap, max_steps=max_steps,
    )

    scale = 1.0 / sqrtK(x0)
    contributions = res_v.contributions * scale
    mean = float(contributions.mean())
    std_err = float(contributions.std(ddof=1) / np.sqrt(len(contributions)))
    return ScreenedResult(mean, std_err, res_v.n_paths, contributions)
