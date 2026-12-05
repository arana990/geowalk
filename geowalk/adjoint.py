"""M6 — adjoint / reverse SDE: the receptor -> source influence function (stationary).

Program module M6 (programa_metodos_estocasticos_trajetoria.md, §2). First cut:
STATIONARY (elliptic) only. The transient/parabolic (finite-horizon backward
Kolmogorov) case is deferred to v0.6+ (see the design spec, Fork D).

The problem
-----------
A receptor reads a linear functional m = <r, c> of a steady advection-diffusion
field c (a contaminant concentration). The inverse question — "where did what
arrives here come from?" — is answered by the INFLUENCE FUNCTION phi(x): the
sensitivity of the receptor reading to a unit source placed at x. It is the
adjoint state, the base of source localization.

Forward operator (steady advection-diffusion, constant/solenoidal v):

    L c = K.Delta c - v.grad c - lambda c = -s,   c = 0 on dOmega.

Formal adjoint (L2 inner product, Green/Lagrange identity):

    L* phi = K.Delta phi + v.grad phi - lambda phi = -r,   phi = 0 on dOmega.

THE DRIFT CHANGES SIGN: -div(v .) -> +v.grad. The adjoint is an advection-
diffusion with the flux REVERSED — this *is* the "reverse SDE" of the module
name. The div(v) term of the forward expansion does NOT reappear in the adjoint
(integration by parts removes it); do not add it "for symmetry" (spec §5).

Feynman-Kac representation
--------------------------
Solving L* phi = -r, phi = 0 on dOmega gives

    phi(x0) = E[ int_0^tau r(Y_s) exp(-int_0^s lambda du) ds ],

with Y the diffusion of the ADJOINT generator,  dY = +v(Y) dt + sqrt(2K) dW,
started at x0, tau its exit time from Omega. So phi(x0) is the killing-discounted
OCCUPATION of the receptor function r along walks that climb the flow (against
the advection) from x0 — where the mass would have come from.

The "spurious drift" correction (spec §2)
-----------------------------------------
There are two ways to "integrate backward in time". Route A (literal ensemble
reversal, Anderson/Nelson) needs the score 2K.grad ln p_t of the forward density
p_t — a mesh or a second Monte Carlo layer, which destroys geowalk's mesh-free
purpose and injects a density-estimation bias. It is NOT implemented. Route B
(this module) builds the diffusion whose generator IS L* and integrates it
forward with drift +v: no score, no p_t, a clean Feynman-Kac. Formulating via
the adjoint operator makes the spurious drift vanish by construction.

Relation to M1 (screened.py)
----------------------------
With v == 0 the operator is SELF-ADJOINT (L = L* = K.Delta - lambda) and the walk
has no drift: M6 delegates literally to solve_point_screened with source f = -r/K
and killing V = lambda/K (see solve_point_adjoint). All the new machinery is the
drifted walk (+v) for v != 0, and the duality layer that validates it (tests).

Scope (first cut): stationary; v constant (or slowly varying), via a minimal
internal Euler-Maruyama walk with an O(dt) step bias (honest, dt-controlled,
measured — spec Fork C). General variable v/K is the future composition M6.M2 and
is NOT delivered here. Only Dirichlet<->Dirichlet, solenoidal constant v gated.

See docs/superpowers/specs/2026-08-02-m6-adjoint-reverse-design.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geowalk.screened import solve_point_screened


@dataclass
class InfluenceResult:
    """Outcome of an influence-function (adjoint state) estimate at a single point."""

    estimate: float            # phi(x0): influence of a unit source at x0 on the receptor
    std_error: float           # Monte Carlo standard error (MC noise, NOT the step bias)
    n_paths: int
    contributions: np.ndarray  # per-path occupation, kept for diagnostics

    def __repr__(self) -> str:
        return (f"InfluenceResult(estimate={self.estimate:.6f}, "
                f"std_error={self.std_error:.2e}, n_paths={self.n_paths})")


def _as_scalar_field(lam):
    """Normalize a killing argument (float or callable) to callable(x)->float."""
    if callable(lam):
        return lam
    val = float(lam)
    return lambda x: val


def _as_vector_field(velocity):
    """Normalize a velocity argument (array-like or callable) to callable(x)->ndarray."""
    if callable(velocity):
        return velocity
    vec = np.asarray(velocity, dtype=float)
    return lambda x: vec


def solve_point_adjoint(
    x0,
    domain,
    rng,
    receptor,
    velocity=None,
    lam=0.0,
    K: float = 1.0,
    n_paths: int = 10_000,
    eps: float = 1e-4,
    r_cap=None,
    dt=None,
    max_steps: int = 10_000,
) -> InfluenceResult:
    """Influence function phi(x0) of the adjoint BVP  L* phi = -receptor, phi = 0 on dOmega.

    phi(x0) is the killing-discounted occupation of ``receptor`` along the adjoint
    diffusion dY = +velocity dt + sqrt(2K) dW started at x0 (REVERSED drift, +v).
    Returns phi at ONE point (mesh-free — the geowalk advantage). To localize a
    source, evaluate phi over a grid of candidate points.

    Parameters
    ----------
    x0 : array, shape (3,)
        Evaluation point (candidate source location), strictly inside the domain.
    domain : Domain
        Same protocol as geowalk.wos: dist_to_boundary(x), project(x),
        boundary_value(p). In the advective branch only dist_to_boundary is used
        for absorption at dOmega (the adjoint BC is homogeneous, phi = 0).
    rng : numpy.random.Generator
        Explicit generator (fixed seed => reproducible bit for bit).
    receptor : callable(x) -> float
        Receptor sampling function r(x) — the source term of the adjoint PDE.
        Use a region indicator for a region receptor.
    velocity : callable(x)->ndarray, array-like, or None
        Advection v. None (or v == 0) => pure diffusion, SELF-ADJOINT operator:
        delegates to solve_point_screened (no drift, no step bias). Non-None =>
        internal Euler walk with drift +velocity; requires ``dt``. Constant/slowly
        varying only; step bias O(dt) (spec §5, Fork C). General v awaits M2.

        SIGN TRAP (spec §5): the adjoint uses +velocity; the forward uses
        -velocity. Flipping the sign is the most likely error and is SILENT when
        v == 0 — only the advective duality gate catches it.
    lam : callable(x)->float or float
        Killing / decay rate lambda >= 0. The gauge closed-form validation
        (spec §4) assumes lambda constant; a callable is integrated along the walk
        (biased) in the advective branch.
    K : float
        Diffusivity (> 0).
    dt : float or None
        Euler time step; REQUIRED iff velocity is non-None, ignored otherwise.
    r_cap : float or None
        Sphere-radius cap (M1 bias knob), used only in the v == 0 branch.
    n_paths, eps, max_steps :
        As in geowalk.wos / geowalk.screened.
    """
    x0 = np.asarray(x0, dtype=float)
    assert x0.shape[0] == 3, "adjoint.py is 3D-only (matches screened.py)"
    if K <= 0.0:
        raise ValueError("K must be positive")
    lam_func = _as_scalar_field(lam)

    # --- Self-adjoint branch: v == 0. Delegate literally to M1 (screened.py). ---
    # L* phi = K.Delta phi - lambda phi = -r  <=>  Delta phi - (lambda/K) phi = -r/K.
    # screened solves  Delta u - V u = f  => V = lambda/K, f = -r/K, g = 0.  phi = u
    # DIRECTLY (no negation): the occupation of r is exactly minus the screened
    # source contribution, which already carries a minus sign. (Spec §7 writes
    # "f=-r, negated"; that combination returns -phi and is a spec slip — the
    # occupation of r >= 0 must be >= 0. We pass f=-r and do NOT negate.)
    v_is_zero = velocity is None or (
        not callable(velocity) and not np.any(np.asarray(velocity, dtype=float))
    )
    if v_is_zero:
        res = solve_point_screened(
            x0, domain, rng,
            V=lambda x: lam_func(x) / K,
            f=lambda x: -float(receptor(x)) / K,
            n_paths=n_paths, eps=eps, r_cap=r_cap, max_steps=max_steps,
        )
        return InfluenceResult(res.estimate, res.std_error, res.n_paths, res.contributions)

    # --- Advective branch: drifted Euler-Maruyama with REVERSED drift +v. ---
    # Vectorized: one Euler step advances ALL paths at once (the per-path Python
    # loop is ~100x slower and makes small-dt multi-seed gating impractical).
    # Requires domain.dist_to_boundary / receptor / velocity to accept a batch
    # x of shape (m, 3) and return shape (m,) / (m,) / (m, 3) (a constant
    # velocity broadcasts). Only the gated constant-v case needs this.
    if dt is None:
        raise ValueError("dt is required when velocity is given (Euler step)")
    vel_func = _as_vector_field(velocity)
    scale = np.sqrt(2.0 * K * dt)

    X = np.tile(x0, (n_paths, 1))          # (n, 3) current positions
    lam_integral = np.zeros(n_paths)       # int_0^{t_k} lambda ds  (left Riemann)
    acc = np.zeros(n_paths)                # occupation accumulator
    active = np.ones(n_paths, dtype=bool)  # still inside Omega

    for _ in range(max_steps):
        active &= domain.dist_to_boundary(X) > 0.0   # exited => integral ended at tau
        if not active.any():
            break
        r_val = np.asarray(receptor(X), dtype=float)
        lam_val = np.asarray(lam_func(X), dtype=float) * np.ones(n_paths)
        acc[active] += r_val[active] * np.exp(-lam_integral[active]) * dt
        lam_integral[active] += lam_val[active] * dt
        # +velocity: adjoint drift (spec §5 sign trap). NOT -velocity.
        drift = np.asarray(vel_func(X), dtype=float) * np.ones((n_paths, 3))
        noise = scale * rng.standard_normal((n_paths, 3))
        X[active] = X[active] + drift[active] * dt + noise[active]

    contributions = acc
    mean = float(contributions.mean())
    std_err = float(contributions.std(ddof=1) / np.sqrt(n_paths))
    return InfluenceResult(mean, std_err, n_paths, contributions)
