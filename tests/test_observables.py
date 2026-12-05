"""Gates for M4 occupation observables (geowalk/observables.py).

Occupation as a first-class observable. Volumetric occupation reuses the exact
WoS/screened weight (tight gate); boundary local time reuses the strip-biased
Robin engine (bias-aware tolerance). Multi-seed throughout.
"""
import numpy as np

from geowalk.observables import (
    occupation_volumetric,
    local_time_boundary,
    region_indicator,
)
from geowalk.sphere import UnitBall, RobinBall


def test_occupation_volumetric_mean_exit_time():
    """φ≡1 → mean-exit-time functional (R²−|x|²)/6 on the unit ball (Δw=−1)."""
    dom = UnitBall()
    x0 = np.array([0.2, -0.1, 0.15])
    truth = (1.0 - float(np.dot(x0, x0))) / 6.0
    vals = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        r = occupation_volumetric(x0, dom, rng, phi=lambda x: 1.0, n_paths=40_000, eps=1e-4)
        vals.append(r.estimate)
    assert abs(np.mean(vals) - truth) < 0.008, (np.mean(vals), truth)


def test_region_indicator_additivity_exact():
    """1_A + 1_Ac = 1 pointwise ⇒ occ(A) + occ(Ac) = occ(total) per path (same seed)."""
    dom = UnitBall()
    x0 = np.array([0.1, 0.05, -0.2])
    phi_A = region_indicator(lambda x: x[..., 2] > 0.0)
    phi_Ac = region_indicator(lambda x: x[..., 2] <= 0.0)
    kw = dict(n_paths=20_000, eps=1e-4)
    occ_A = occupation_volumetric(x0, dom, np.random.default_rng(3), phi=phi_A, **kw).estimate
    occ_Ac = occupation_volumetric(x0, dom, np.random.default_rng(3), phi=phi_Ac, **kw).estimate
    occ_T = occupation_volumetric(x0, dom, np.random.default_rng(3), phi=lambda x: 1.0, **kw).estimate
    assert abs((occ_A + occ_Ac) - occ_T) < 1e-9, (occ_A, occ_Ac, occ_T)


def test_local_time_boundary_conservation():
    """ψ≡1, c const ⇒ E[∫e^{-∫c dL} dL] ≡ 1/c for ALL x (Robin conservation)."""
    c = 2.0
    truth = 1.0 / c
    geom = RobinBall()  # provides reflect / reflection_normal_component / geometry
    for x0 in (np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])):
        vals = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            r = local_time_boundary(x0, geom, rng, psi=lambda p: 1.0, c=c, n_paths=10_000)
            vals.append(r.estimate)
        # strip-biased engine (~0.5% calibrated): bias-aware tolerance, not 4·std_err
        assert abs(np.mean(vals) - truth) < 0.02, (x0, np.mean(vals), truth)


def test_local_time_requires_positive_c():
    geom = RobinBall()
    try:
        local_time_boundary(np.zeros(3), geom, np.random.default_rng(0),
                            psi=lambda p: 1.0, c=0.0, n_paths=10)
        assert False, "expected ValueError for c=0"
    except ValueError:
        pass
