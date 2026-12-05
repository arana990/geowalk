"""Gates for M1 screened-Poisson (geowalk/screened.py).

Protocol (inherited from mapgravy): multi-seed or it does not count; tolerances
aware of the variable-V bias; the constant-V weight is exact and gets the tight
gate. Manufactured-solution (MMS) gate follows Oberkampf–Roy V&V.
"""
import numpy as np

from geowalk.screened import solve_point_screened
from geowalk.wos import solve_point
from geowalk.sphere import UnitBall


class _YukawaBall:
    """Unit ball, Δu = σ²u, u=1 on the sphere. Exact u(r) = (1/r)·sinh(σr)/sinh(σ)."""

    def __init__(self, sigma):
        self.sigma = sigma

    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return 1.0

    def V(self, x):
        return self.sigma ** 2

    def exact(self, x):
        r = np.linalg.norm(x)
        s = self.sigma
        if r < 1e-12:
            return s / np.sinh(s)
        return (1.0 / r) * np.sinh(s * r) / np.sinh(s)


def test_yukawa_constant_V_matches_closed_form():
    dom = _YukawaBall(sigma=1.5)
    x0 = np.array([0.5, 0.0, 0.0])
    truth = dom.exact(x0)
    vals = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        r = solve_point_screened(x0, dom, rng, V=dom.V, n_paths=40_000, eps=1e-4)
        vals.append(r.estimate)
    mean = np.mean(vals)
    assert abs(mean - truth) < 0.005, (mean, truth)


def test_V_zero_recovers_wos_bitwise():
    dom = UnitBall()
    x0 = np.array([0.3, 0.2, 0.1])
    a = solve_point(x0, dom, np.random.default_rng(7), n_paths=2000, eps=1e-4)
    b = solve_point_screened(
        x0, dom, np.random.default_rng(7), V=lambda x: 0.0, f=None,
        n_paths=2000, eps=1e-4,
    )
    assert np.array_equal(a.contributions, b.contributions)


def test_r_cap_still_correct_for_constant_V():
    dom = _YukawaBall(sigma=1.0)
    x0 = np.array([0.1, 0.0, 0.0])
    truth = dom.exact(x0)
    vals = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        r = solve_point_screened(x0, dom, rng, V=dom.V, n_paths=20_000, eps=1e-4, r_cap=0.1)
        vals.append(r.estimate)
    assert abs(np.mean(vals) - truth) < 0.01, (np.mean(vals), truth)


class _PoissonConstSource:
    """Unit ball, Δu = 6 (V=0, f=6), u=0 on the sphere. Exact u(x) = |x|² − 1."""

    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return 0.0

    def exact(self, x):
        return float(np.dot(x, x) - 1.0)


def test_constant_source_poisson_matches_closed_form():
    dom = _PoissonConstSource()
    x0 = np.array([0.2, -0.1, 0.15])
    truth = dom.exact(x0)
    vals = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        r = solve_point_screened(
            x0, dom, rng, V=lambda x: 0.0, f=lambda x: 6.0, n_paths=40_000, eps=1e-4,
        )
        vals.append(r.estimate)
    assert abs(np.mean(vals) - truth) < 0.01, (np.mean(vals), truth)


# --- Manufactured solution: u(x) = 1 + x0 + x1², V(x) = 1 + x2², f = Δu − V·u --

def _mms_u(x):
    return 1.0 + x[0] + x[1] ** 2


def _mms_V(x):
    return 1.0 + x[2] ** 2


def _mms_f(x):
    return 2.0 - _mms_V(x) * _mms_u(x)


class _MMSDom:
    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return _mms_u(p)


def test_mms_variable_V_and_source():
    dom = _MMSDom()
    x0 = np.array([0.2, 0.1, -0.3])
    truth = _mms_u(x0)
    vals = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        r = solve_point_screened(
            x0, dom, rng, V=_mms_V, f=_mms_f, n_paths=60_000, eps=1e-4, r_cap=0.25,
        )
        vals.append(r.estimate)
    mean = np.mean(vals)
    assert abs(mean - truth) < 0.02, (mean, truth)


def test_variable_V_bias_converges_with_r_cap():
    dom = _MMSDom()
    x0 = np.array([0.2, 0.1, -0.3])
    truth = _mms_u(x0)

    def err(r_cap):
        vals = []
        for seed in range(8):
            rng = np.random.default_rng(seed)
            vals.append(
                solve_point_screened(
                    x0, dom, rng, V=_mms_V, f=_mms_f, n_paths=60_000, eps=1e-4, r_cap=r_cap
                ).estimate
            )
        return abs(np.mean(vals) - truth)

    e_coarse = err(0.5)
    e_fine = err(0.15)
    assert e_fine < e_coarse, (e_coarse, e_fine)
