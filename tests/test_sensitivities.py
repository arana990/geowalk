"""Gates for M4 gradient by Bismut–Elworthy–Li (geowalk/sensitivities.py).

Protocol (CLAUDE.md §4.1, inherited from mapgravy): multi-seed or it does not
count; tolerances aware of the estimator's character. The BEL gradient is
UNBIASED (exact in expectation), so error is noise-dominated and tightens with
N — but its variance GROWS like R0^{-2} near the boundary (weight ∝ 1/R0, spec
Fork C). Tolerances are therefore wide enough for the MC noise at the chosen N,
tight enough to catch a sign flip or a factor of 2. Closed-form truths are the
harmonics u=x, u=xy, u=xyz on the unit ball (∇ known by hand).
"""
import numpy as np

from geowalk.sensitivities import (
    solve_gradient,
    solve_param_sensitivity_loglinear,
    solve_parameter_sensitivity_V0,
)


def test_parameter_sensitivity_V0_matches_closed_form():
    """∂u/∂V0 do screened-Poisson homogêneo (g≡1, bola) por score/Malliavin vs a
    derivada da forma fechada u(r;V0)=sinh(√V0·r)/(r·sinh√V0). A u sai de graça na
    mesma passada. Multi-semente; mede ~0,2% relativo no ∂u/∂V0."""
    class _G1Ball:
        def dist_to_boundary(self, x):
            return 1.0 - np.linalg.norm(x)

        def project(self, x):
            return x / np.linalg.norm(x)

        def boundary_value(self, p):
            return 1.0

    def u_exact(r, V0):
        s = np.sqrt(V0)
        return np.sinh(s * r) / (r * np.sinh(s))

    V0 = 2.0
    x0 = np.array([0.5, 0.0, 0.0])
    r, h = 0.5, 1e-3
    truth = (u_exact(r, V0 + h) - u_exact(r, V0 - h)) / (2.0 * h)   # ∂u/∂V0 fechada
    u_truth = u_exact(r, V0)
    us, dus = [], []
    for seed in range(6):
        res = solve_parameter_sensitivity_V0(x0, _G1Ball(), np.random.default_rng(seed),
                                             V0, n_paths=40_000)
        us.append(res.value)
        dus.append(res.sensitivity)
    assert abs(np.mean(us) - u_truth) < 0.005, (np.mean(us), u_truth)          # u de graça
    assert abs(np.mean(dus) - truth) < 0.02 * abs(truth), (np.mean(dus), truth)  # ~2% (mede 0,2%)


class _HarmonicBall:
    """Unit ball with an arbitrary harmonic boundary datum g(p), 3D.

    Same geometry as geowalk.sphere.UnitBall (dist/project/boundary_value), but
    parameterised by the datum so one class serves u=x, u=xy, u=xyz without
    touching sphere.py.
    """

    def __init__(self, g, radius: float = 1.0):
        self.g = g
        self.radius = float(radius)

    def dist_to_boundary(self, x):
        return self.radius - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x) * self.radius

    def boundary_value(self, p):
        return float(self.g(p))


_X0 = np.array([0.3, 0.2, 0.1])  # R0 = 1 - |x| ≈ 0.626, comfortably interior


# --- Gate 1: linear harmonic u=x, ∇u ≡ (1,0,0) everywhere -------------------

def test_gradient_linear_harmonic():
    dom = _HarmonicBall(lambda p: p[0])
    truth = np.array([1.0, 0.0, 0.0])
    ests = []
    for seed in range(6):
        r = solve_gradient(_X0, dom, np.random.default_rng(seed), n_paths=8000)
        ests.append(r.estimate)
    mean = np.mean(ests, axis=0)
    # Unbiased, noise-dominated at N=8000×6; 0.03 catches a factor-2 or sign error.
    assert np.max(np.abs(mean - truth)) < 0.03, (mean, truth)


def test_control_variate_zeroes_constant_datum_exactly():
    """u≡const ⇒ ∇u≡0. With the control variate c=û, g(X_τ)−c=0 for EVERY walk,
    so the gradient is identically zero — not just zero in the mean. Sharpest
    possible negative control (spec gate 1)."""
    dom = _HarmonicBall(lambda p: 7.0)
    for seed in range(3):
        r = solve_gradient(_X0, dom, np.random.default_rng(seed), n_paths=500,
                           control_variate=True)
        assert np.abs(r.contributions).max() == 0.0
        assert np.array_equal(r.estimate, np.zeros(3))


# --- Gate 2: u=xy, ∇u=(y,x,0); at _X0 -> (0.2, 0.3, 0) ----------------------

def test_gradient_xy():
    dom = _HarmonicBall(lambda p: p[0] * p[1])
    truth = np.array([0.2, 0.3, 0.0])
    ests = []
    value_ests = []
    for seed in range(5):
        r = solve_gradient(_X0, dom, np.random.default_rng(seed), n_paths=16000)
        ests.append(r.estimate)
        value_ests.append(r.value_estimate)
    mean = np.mean(ests, axis=0)
    assert np.max(np.abs(mean - truth)) < 0.02, (mean, truth)
    # Third component ≡ 0 is a cheap symmetry check: must carry no bias.
    assert abs(mean[2]) < 0.015, mean
    # value_estimate falls out of the SAME pass for free (spec §2.2): u(_X0)=xy=0.06.
    assert abs(np.mean(value_ests) - 0.06) < 0.01, np.mean(value_ests)


# --- Gate 3: u=xyz (degree 3), ∇u=(yz,xz,xy); at _X0 -> (0.02,0.03,0.06) -----

def test_gradient_xyz():
    dom = _HarmonicBall(lambda p: p[0] * p[1] * p[2])
    truth = np.array([0.02, 0.03, 0.06])
    ests = []
    for seed in range(5):
        r = solve_gradient(_X0, dom, np.random.default_rng(seed), n_paths=16000)
        ests.append(r.estimate)
    mean = np.mean(ests, axis=0)
    # Tighter tol (0.012): smallest component is 0.02, so this still catches a
    # factor-2 error there while staying above the ~0.002 noise floor.
    assert np.max(np.abs(mean - truth)) < 0.012, (mean, truth)


def test_antithetic_branch_matches_xy():
    """Antithetic pairing (ω0,−ω0) is a distinct code path (c cancels
    automatically) — validate it reproduces the u=xy gradient."""
    dom = _HarmonicBall(lambda p: p[0] * p[1])
    truth = np.array([0.2, 0.3, 0.0])
    ests = []
    for seed in range(4):
        r = solve_gradient(_X0, dom, np.random.default_rng(seed), n_paths=6000,
                           antithetic=True)
        ests.append(r.estimate)
    mean = np.mean(ests, axis=0)
    assert np.max(np.abs(mean - truth)) < 0.03, (mean, truth)


def test_reproducible_bitwise():
    """Invariant #4: same Generator seed ⇒ identical contributions, bit for bit."""
    dom = _HarmonicBall(lambda p: p[0] * p[1])
    a = solve_gradient(_X0, dom, np.random.default_rng(11), n_paths=2000)
    b = solve_gradient(_X0, dom, np.random.default_rng(11), n_paths=2000)
    assert np.array_equal(a.contributions, b.contributions)


# --- Gate 5 (Fork C honesty): variance blows up like 1/R0 near the wall ------

def test_variance_grows_like_inverse_R0_near_boundary():
    """The weight 3/R0 diverges as x→∂Ω, so std_error ~ 1/R0 (Var ~ R0^{-2}).
    This is a REGIME gate (honesty), not an accuracy gate: it declares where the
    bar stops being useful. Multi-seed."""
    dom = _HarmonicBall(lambda p: p[0] * p[1])
    R0s = [0.7, 0.4, 0.2, 0.1]
    se_norms = []
    for R0 in R0s:
        x0 = np.array([1.0 - R0, 0.0, 0.0])
        ses = []
        for seed in range(3):
            r = solve_gradient(x0, dom, np.random.default_rng(seed), n_paths=5000)
            ses.append(np.linalg.norm(r.std_error))
        se_norms.append(np.mean(ses))
    se_norms = np.array(se_norms)
    # Monotone growth as R0 shrinks.
    assert np.all(np.diff(se_norms) > 0), se_norms
    # se·R0 ≈ const confirms the 1/R0 law: the product must stay within a factor
    # of 2 across a 7× range of R0 (it drifts down slightly as Var(g·ω) also
    # shrinks near the wall — measured ~0.010→0.007, well inside).
    prod = se_norms * np.array(R0s)
    assert prod.max() / prod.min() < 2.0, prod


def test_error_decreases_with_N():
    """Unbiased estimator: std_error must fall like 1/sqrt(N). Quadrupling N
    should roughly halve the error bar. Multi-seed averaged."""
    dom = _HarmonicBall(lambda p: p[0] * p[1])

    def mean_se(n_paths):
        vals = []
        for seed in range(3):
            r = solve_gradient(_X0, dom, np.random.default_rng(seed), n_paths=n_paths)
            vals.append(np.linalg.norm(r.std_error))
        return np.mean(vals)

    se_small = mean_se(4000)
    se_large = mean_se(16000)  # 4× the paths
    ratio = se_large / se_small
    # Ideal 1/sqrt(4)=0.5; allow noise in the ratio estimate itself.
    assert 0.35 < ratio < 0.7, (se_small, se_large, ratio)


# --- solve_param_sensitivity_loglinear: sensibilidade a parametro do K -------
# log-linear (fase 1b, task 2 do Marco 1). K(x)=exp(2 a.x); verdade fechada:
# u=exp(-2 a.x0), du/da_i = -2 x0_i * u.

def _closed(a, x0):
    a = np.asarray(a, float); x0 = np.asarray(x0, float)
    u = float(np.exp(-2.0 * np.dot(a, x0)))
    grad = -2.0 * x0 * u
    return u, grad


def test_loglinear_sensitivity_matches_closed_form_1d():
    x0 = np.array([0.3, 0.0, 0.0])
    a = np.array([0.4, 0.0, 0.0])
    u_c, g_c = _closed(a, x0)         # u=exp(-0.24)=0.7866; du/da1=-2*0.3*u=-0.4720
    means = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        r = solve_param_sensitivity_loglinear(x0, a, rng, n_paths=20000,
                                              eps=1e-3, r_cap=0.1, max_steps=4000)
        means.append((r.value, r.grad[0]))
    means = np.array(means)
    # tolerancia ciente do vies de passo (~1%); multi-semente (regra §4.1 no4)
    assert abs(means[:, 0].mean() - u_c) < 0.01, (means[:, 0].mean(), u_c)
    assert abs(means[:, 1].mean() - g_c[0]) < 0.02, (means[:, 1].mean(), g_c[0])


def test_loglinear_sensitivity_transverse_is_zero():
    x0 = np.array([0.3, 0.0, 0.0])         # x0_2 = x0_3 = 0
    a = np.array([0.4, 0.0, 0.0])
    rng = np.random.default_rng(3)
    r = solve_param_sensitivity_loglinear(x0, a, rng, n_paths=20000,
                                          eps=1e-3, r_cap=0.1, max_steps=4000)
    # du/da2 = -2 x0_2 u = 0 (fechado); o estimador deve ficar dentro de ~2*se
    assert abs(r.grad[1]) < 2.0 * r.grad_std_error[1] + 1e-3, (r.grad[1],)
