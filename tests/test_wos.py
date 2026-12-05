"""
Automated tests for the walk-on-spheres engine.

These guard the spine of the project. They check three things:
  1. mean-value property   -- WoS at the centre of the ball recovers the
     average of the boundary datum (a known harmonic-function identity);
  2. pointwise accuracy    -- WoS matches the closed-form harmonic at a
     generic interior point, within a few standard errors;
  3. error-bar honesty     -- the reported std error is a real predictor of
     the actual error (they agree in order of magnitude).

Run with:  python -m pytest tests/ -v
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from geowalk.wos import solve_point
from geowalk.sphere import UnitBall


def test_mean_value_property_at_centre():
    """
    For a harmonic function, the value at the sphere's centre equals the mean
    of the boundary datum. For g = x*y on the unit sphere that mean is 0.
    So WoS at the origin must return ~0.
    """
    ball = UnitBall(radius=1.0)
    rng = np.random.default_rng(42)
    res = solve_point(np.array([0.0, 0.0, 0.0]), ball, rng, n_paths=20000)
    # True value is exactly 0; allow a few standard errors of slack.
    assert abs(res.estimate) < 5 * res.std_error


def test_pointwise_accuracy():
    """WoS must match the closed-form harmonic at a generic interior point."""
    ball = UnitBall(radius=1.0)
    x0 = np.array([0.3, 0.4, 0.1])
    truth = UnitBall.exact(x0)
    rng = np.random.default_rng(123)
    res = solve_point(x0, ball, rng, n_paths=40000)
    # Estimate within 4 standard errors of truth: a very safe statistical bound.
    assert abs(res.estimate - truth) < 4 * res.std_error


def test_std_error_predicts_actual_error():
    """
    The reported std error should be a believable predictor of the true error,
    not an arbitrary number. Averaged over several seeds, the actual error
    should not systematically exceed the reported std error.
    """
    ball = UnitBall(radius=1.0)
    x0 = np.array([0.2, -0.3, 0.25])
    truth = UnitBall.exact(x0)

    actual_errs = []
    reported_ses = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        res = solve_point(x0, ball, rng, n_paths=8000)
        actual_errs.append(abs(res.estimate - truth))
        reported_ses.append(res.std_error)

    mean_actual = np.mean(actual_errs)
    mean_reported = np.mean(reported_ses)
    # They should agree within a factor of ~2 in either direction.
    ratio = mean_actual / mean_reported
    assert 0.4 < ratio < 2.5, f"error/std_error ratio out of range: {ratio:.2f}"


def test_reproducibility():
    """Same seed must give bit-identical results. Non-negotiable for the paper."""
    ball = UnitBall(radius=1.0)
    x0 = np.array([0.1, 0.2, 0.3])
    r1 = solve_point(x0, ball, np.random.default_rng(7), n_paths=3000)
    r2 = solve_point(x0, ball, np.random.default_rng(7), n_paths=3000)
    assert r1.estimate == r2.estimate
    assert np.array_equal(r1.contributions, r2.contributions)
