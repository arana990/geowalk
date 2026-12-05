"""Gates for M2 variable-coefficient / divergence-form  ∇·(K∇u)=0  (geowalk/variable_coeff.py).

Route C (Liouville → M1). Protocol (CLAUDE.md §1.1, §4.1): multi-seed or it does
not count; constant-V weight is exact and gets the tight gate; variable-V is
step-biased (r_cap knob) and gets a bias-aware tolerance plus a monotone-decay
check; never 4·std_err. First cut: K smooth (C²), V ≥ 0.
"""
import numpy as np

from geowalk.variable_coeff import solve_point_variable_coeff, _fd_potential
from geowalk.wos import solve_point
from geowalk.sphere import UnitBall


# ---------------------------------------------------------------------------
# Gate 1 — log-linear K = e^{2 a·x} (exponentially stratified aquifer).
#   √K = e^{a·x},  Δ√K = |a|² e^{a·x}  =>  V = |a|²  CONSTANT ≥ 0 (Yukawa).
#   Closed form:  u(x) = e^{-2 a·x}   (K∇u = -2a e^{2a·x}e^{-2a·x} = const).
#   Exact survival weight => tight gate.
# ---------------------------------------------------------------------------

class _LogLinearKBall:
    """Unit ball, K = e^{2 a·x}, u = e^{-2 a·x}, g(p) = e^{-2 a·p}."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return float(np.exp(-2.0 * np.dot(self.a, p)))

    def K(self, x):
        return float(np.exp(2.0 * np.dot(self.a, x)))

    def V(self, x):
        return float(np.dot(self.a, self.a))

    def exact(self, x):
        return float(np.exp(-2.0 * np.dot(self.a, x)))


def test_log_linear_K_constant_V_matches_closed_form():
    dom = _LogLinearKBall(a=[0.3, 0.0, 0.0])  # V = 0.09, moderate Péclet
    x0 = np.array([0.5, 0.0, 0.0])
    truth = dom.exact(x0)  # e^{-0.3} = 0.740818...
    vals = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        r = solve_point_variable_coeff(
            x0, dom, rng, K=dom.K, potential=dom.V, n_paths=40_000, eps=1e-4,
        )
        vals.append(r.estimate)
    mean = np.mean(vals)
    # Weight exact for constant V: tight, like the M1 Yukawa gate.
    assert abs(mean - truth) < 0.005, (mean, truth, np.std(vals))


def test_a_zero_recovers_wos():
    # Control negative: a=0 => K=1, V=0 => pure WoS on harmonic datum e^0=... use xy.
    dom = UnitBall()  # harmonic u=xy, K=1
    x0 = np.array([0.3, 0.2, 0.1])
    a = solve_point(x0, dom, np.random.default_rng(11), n_paths=3000, eps=1e-4)
    b = solve_point_variable_coeff(
        x0, dom, np.random.default_rng(11), K=lambda x: 1.0,
        potential=lambda x: 0.0, n_paths=3000, eps=1e-4,
    )
    # K=1 => √K=1 everywhere, no rescale => bit-for-bit the pure WoS walk.
    assert np.array_equal(a.contributions, b.contributions)


# ---------------------------------------------------------------------------
# Gate 2 — smooth K with VARIABLE V (step-bias convergence + accuracy).
#   √K = 1 + 2 x0²  =>  Δ√K = 4,  V = 4/(1 + 2 x0²)  ∈ (0,4], smooth, positive.
#   (steep enough that the step bias sits ABOVE Monte-Carlo noise — a gentler K
#    keeps the bias buried under the noise floor, so nothing to converge.)
#   u = u(x0) only:  (K u')' = 0  =>  u' = (1 + 2 x0²)^{-2},
#   u(t) = t/(2(1+2t²)) + (1/(2√2)) arctan(√2 t)   (verified: F'(t)=(1+2t²)^{-2}).
# ---------------------------------------------------------------------------

_C = 2.0


def _F(t):
    return t / (2.0 * (1.0 + _C * t * t)) + (1.0 / (2.0 * np.sqrt(_C))) * np.arctan(np.sqrt(_C) * t)


class _SmoothVarVKBall:
    """Unit ball, √K = 1 + 2 x0², u depends only on x0, u = F(x0)."""

    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return float(_F(p[0]))

    def K(self, x):
        return float((1.0 + _C * x[0] ** 2) ** 2)

    def V(self, x):
        return float(2.0 * _C / (1.0 + _C * x[0] ** 2))

    def exact(self, x):
        return float(_F(x[0]))


def _mean_estimate(dom, x0, r_cap, n_paths=20_000, seeds=6):
    vals = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        vals.append(
            solve_point_variable_coeff(
                np.asarray(x0, dtype=float), dom, rng, K=dom.K, potential=dom.V,
                n_paths=n_paths, eps=1e-4, r_cap=r_cap,
            ).estimate
        )
    return np.mean(vals)


def test_smooth_variable_V_bias_decays_and_accurate():
    """Variable V: step bias decays with r_cap (measured), and the capped
    estimate is accurate within a bias-aware tolerance.

    Measured (seeds 0-5, N=20000): truth=0.33353; uncapped bias 0.00567,
    r_cap=0.1 bias 0.00068 — an 8x drop, well above the ~0.002 seed spread.
    Confirms a STEP bias (controllable by r_cap), not a method bias. The native
    std_error is blind to this bias (CLAUDE.md §1).
    """
    dom = _SmoothVarVKBall()
    x0 = [0.4, 0.0, 0.0]
    truth = dom.exact(np.asarray(x0))  # ~0.33353

    e_uncapped = abs(_mean_estimate(dom, x0, r_cap=None) - truth)   # large bias, cheap
    e_capped = abs(_mean_estimate(dom, x0, r_cap=0.1) - truth)      # small bias

    # (1) step-bias convergence: capping the sphere shrinks the centre-of-cell bias.
    assert e_capped < e_uncapped, (e_uncapped, e_capped)
    # (2) bias-aware accuracy: capped estimate within a few % (catches sign/factor-2).
    assert e_capped < 0.01, (e_capped, truth)


# ---------------------------------------------------------------------------
# Gate 3 — K ≡ const regresses to WoS (Laplace). K const => V=0, √K cancels.
# ---------------------------------------------------------------------------

def test_constant_K_regresses_to_wos_bitwise():
    dom = UnitBall()  # harmonic u = xy
    x0 = np.array([0.3, 0.2, 0.1])
    truth = UnitBall.exact(x0)  # 0.06

    a = solve_point(x0, dom, np.random.default_rng(7), n_paths=4000, eps=1e-4)
    # K=4 (perfect square => √K=2.0 exact, so 2·g/2 == g bit-for-bit).
    b = solve_point_variable_coeff(
        x0, dom, np.random.default_rng(7), K=lambda x: 4.0,
        potential=lambda x: 0.0, n_paths=4000, eps=1e-4,
    )
    assert np.array_equal(a.contributions, b.contributions)
    assert abs(b.estimate - truth) < 4.0 * a.std_error  # sanity, WoS is unbiased here


# ---------------------------------------------------------------------------
# FD potential (Fork F4) — exercise the None path: FD Δ√K/√K reproduces the
# analytic V. Light check that the differentiation logic is not broken.
# ---------------------------------------------------------------------------

def test_fd_potential_matches_analytic():
    dom = _SmoothVarVKBall()
    Vfd = _fd_potential(dom.K)
    for x in (np.array([0.3, 0.1, -0.2]), np.array([0.0, 0.0, 0.0])):
        assert abs(Vfd(x) - dom.V(x)) < 1e-5, (x, Vfd(x), dom.V(x))
