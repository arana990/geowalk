"""Gates for M6 adjoint / reverse SDE (geowalk/adjoint.py), STATIONARY first cut.

Protocol (CLAUDE.md §1.1, §4.1): multi-seed or it does not count; tolerances
aware of the step bias (tight for the exact self-adjoint branch, wider for the
Euler-biased advective branch); never report few-% accuracy of a biased estimator.
Closed truth in every piece.

Two families of gate:
  (1) v == 0 delegates to / matches M1 (screened.py) — the occupation with killing,
      bit-for-bit reuse and a closed-form self-adjoint check.
  (2) the DUALITY <r,c> = <phi,s> in closed form via the gauge transform, WITH
      advection (v != 0), including the v -> -v reciprocity. The gauge
      c = e^{v.x/2K} psi reduces advection-diffusion to the screened-Poisson /
      Yukawa that M1 already validates.
"""
import numpy as np

from geowalk.adjoint import solve_point_adjoint, InfluenceResult
from geowalk.screened import solve_point_screened
from geowalk.sphere import UnitBall


class _ZeroBall:
    """Unit ball with HOMOGENEOUS Dirichlet datum (phi = 0 on dOmega), as the
    adjoint BC requires. (UnitBall's boundary_value is x*y, not usable here.)"""

    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return 0.0


# ---------------------------------------------------------------------------
# Family 1: v == 0 (self-adjoint) — delegation to and agreement with M1.
# ---------------------------------------------------------------------------

def test_v_zero_delegates_to_screened_bitwise():
    """velocity=None must reproduce solve_point_screened(f=-r, V=lambda) bit-for-bit
    under the same seed: no drift => the walk is not perturbed (spec gate 5)."""
    dom = _ZeroBall()
    x0 = np.array([0.2, 0.1, -0.15])
    receptor = lambda x: 1.0 + x[0] ** 2   # arbitrary smooth receptor
    lam = 1.3

    a = solve_point_adjoint(
        x0, dom, np.random.default_rng(11), receptor=receptor,
        velocity=None, lam=lam, K=1.0, n_paths=3000, eps=1e-4,
    )
    b = solve_point_screened(
        x0, dom, np.random.default_rng(11),
        V=lambda x: lam / 1.0, f=lambda x: -receptor(x) / 1.0,
        n_paths=3000, eps=1e-4,
    )
    assert isinstance(a, InfluenceResult)
    assert np.array_equal(a.contributions, b.contributions)


def _phi_selfadjoint_closed(x, c0, sigma):
    """phi for K.Delta phi - sigma^2 phi = -c0 on the unit ball, phi=0 on dOmega,
    K=1: phi(r) = (c0/sigma^2)[1 - sinh(sigma r)/(r sinh sigma)]."""
    r = np.linalg.norm(x)
    if r < 1e-12:
        return (c0 / sigma ** 2) * (1.0 - sigma / np.sinh(sigma))
    return (c0 / sigma ** 2) * (1.0 - np.sinh(sigma * r) / (r * np.sinh(sigma)))


def test_v_zero_matches_selfadjoint_closed_form():
    """Self-adjoint occupation with constant killing vs its closed form.

    The constant-V SURVIVAL weight is exact, but the receptor enters through the
    ball-source term, which carries M1's O(R) step bias (uncapped): measured
    ~+0.008 here (~6% high), the same source bias M1's Poisson gate lives with.
    So this is a bias-AWARE tolerance (spec §4.1 rule 2): wide enough for that
    bias, tight enough to catch a sign flip or a factor-2."""
    dom = _ZeroBall()
    x0 = np.array([0.3, 0.1, -0.1])
    c0, sigma = 1.0, 1.2
    truth = _phi_selfadjoint_closed(x0, c0, sigma)
    vals = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        r = solve_point_adjoint(
            x0, dom, rng, receptor=lambda x: c0, velocity=None,
            lam=sigma ** 2, K=1.0, n_paths=40_000, eps=1e-4,
        )
        vals.append(r.estimate)
    mean = np.mean(vals)
    assert mean > 0.0, mean                       # occupation of r>=0 is >=0
    assert abs(mean - truth) < 0.013, (mean, truth)


# ---------------------------------------------------------------------------
# Family 2: advective duality by gauge transform (closed form, v constant).
# ---------------------------------------------------------------------------
#
# L* phi = K.Delta phi + v.grad phi - lambda phi = -r,  phi = 0 on dOmega.
# Gauge phi = e^{-a.x} chi with a = v/2K turns L* into K.Delta chi - lambda' chi
# with lambda' = lambda + |v|^2/4K. Pick receptor r(x) = c0 e^{-a.x} so the chi
# source e^{a.x} r(x) = c0 is CONSTANT; then chi is the self-adjoint closed form
# with (c0, sigma' = sqrt(lambda'/K)) and phi(x) = e^{-a.x} chi(|x|).
#
# Reciprocity v -> -v flips a -> -a: receptor becomes c0 e^{+a.x} and the closed
# form carries e^{+a.x}. lambda' is unchanged (depends on |v|^2). Running both +v
# and -v exercises the +v drift sign (the spec §5 trap): a flipped drift breaks
# the exponential modulation.

_K = 1.0
_V = np.array([0.8, 0.0, 0.0])
_LAM = 1.0
_C0 = 1.0
_A = _V / (2.0 * _K)
_LAMP = _LAM + _V.dot(_V) / (4.0 * _K)
_SIGP = np.sqrt(_LAMP / _K)


def _phi_advective_closed(x, sign):
    """Closed-form phi(x) for velocity = sign*_V (sign = +1 or -1)."""
    a = sign * _A
    chi = _phi_selfadjoint_closed(x, _C0, _SIGP)   # same chi (lambda' unchanged)
    return np.exp(-a.dot(x)) * chi


def _run_advective(sign, seed, x0, dt, n_paths):
    a = sign * _A
    # receptor written polymorphically (x @ a works for a single (3,) point AND a
    # batch (n,3)) so the vectorized advective walk can call it on all paths.
    receptor = lambda x: _C0 * np.exp(-(x @ a))
    rng = np.random.default_rng(seed)
    return solve_point_adjoint(
        x0, UnitBall(), rng, receptor=receptor, velocity=sign * _V,
        lam=_LAM, K=_K, n_paths=n_paths, dt=dt, max_steps=20_000,
    ).estimate


def test_advective_duality_closed_form_and_reciprocity():
    """Advective adjoint matches the gauge closed form for BOTH +v and -v,
    multi-seed. Step-bias-aware tolerance, tight enough to catch a sign flip."""
    x0 = np.array([0.2, 0.1, -0.1])
    dt = 1.5e-3
    for sign in (+1.0, -1.0):
        truth = _phi_advective_closed(x0, sign)
        vals = [_run_advective(sign, s, x0, dt, 20_000) for s in range(5)]
        mean = np.mean(vals)
        assert mean > 0.0, (sign, mean)
        assert abs(mean - truth) < 0.013, (sign, mean, truth)


def test_sign_flip_is_detectable():
    """Sanity: +v and -v give DIFFERENT closed forms at an off-axis point, so the
    advective gate genuinely constrains the drift sign (guards spec §5)."""
    x0 = np.array([0.5, 0.0, 0.0])
    assert abs(_phi_advective_closed(x0, +1.0) - _phi_advective_closed(x0, -1.0)) > 0.03


def test_advective_step_bias_converges_with_dt():
    """The advective error decays as dt shrinks, multi-seed — confirming the
    residual is an Euler STEP bias, not a method error (spec gate 3)."""
    x0 = np.array([0.2, 0.1, -0.1])
    truth = _phi_advective_closed(x0, +1.0)

    def err(dt):
        vals = [_run_advective(+1.0, s, x0, dt, 20_000) for s in range(5)]
        return abs(np.mean(vals) - truth)

    e_coarse = err(6e-3)
    e_fine = err(1.5e-3)
    assert e_fine < e_coarse, (e_coarse, e_fine)
