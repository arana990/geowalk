"""Gates for M1 complex exponent (geowalk/helmholtz.py).

One elementary closed form covers real-decay, real-Helmholtz and complex:
    u(r) = (R/r) sinh(√V r) / sinh(√V R).
The weight is exact for constant V, so those gates are tight; the variance
diagnostic documents the honest resonance limit. Multi-seed throughout.
"""
import numpy as np

from geowalk.helmholtz import solve_point_helmholtz, solve_point_helmholtz_cv


def _helm_exact(V, x, R=1.0):
    """(R/r) sinh(√V r)/sinh(√V R), the u(0)=R√V/sinh(√V R) limit at the centre."""
    r = float(np.linalg.norm(x))
    s = np.sqrt(complex(V))
    if r < 1e-12:
        return R * s / np.sinh(s * R)
    return (R / r) * np.sinh(s * r) / np.sinh(s * R)


class _BallWithDatum:
    """Unit ball whose boundary datum IS the closed-form solution for a given V."""

    def __init__(self, V):
        self.V = V

    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return _helm_exact(self.V, p)


def _run(V, x0, seeds=6, n_paths=40_000):
    vals = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        r = solve_point_helmholtz(x0, _BallWithDatum(V), rng, V=lambda x: V,
                                  n_paths=n_paths, eps=1e-4)
        vals.append(r.estimate)
    return np.mean(vals)


def test_helmholtz_real_matches_closed_form():
    """V=-k², kR=2<π (sub-resonant): estimate vs (R/r)sin(kr)/sin(kR)."""
    V = -(2.0 ** 2)
    x0 = np.array([0.5, 0.0, 0.0])
    truth = _helm_exact(V, x0)
    mean = _run(V, x0)
    assert abs(mean - truth) < 0.01, (mean, truth)


def test_complex_V_matches_closed_form():
    """V complex (skin-effect flavour V=iωμσ ~ 4j): complex estimate, real+imag."""
    V = 4.0j
    x0 = np.array([0.4, 0.1, -0.2])
    truth = _helm_exact(V, x0)
    mean = _run(V, x0)
    assert abs(mean - truth) < 0.01, (mean, truth, abs(mean - truth))
    # both parts non-trivial (guards against a real-only estimator passing by luck)
    assert abs(truth.imag) > 0.05, truth


def test_decay_regression_matches_closed_form():
    """V>0 real recovers the screened/decay solution (complex path reduces correctly)."""
    V = 1.0
    x0 = np.array([0.5, 0.0, 0.0])
    truth = _helm_exact(V, x0)          # real
    mean = _run(V, x0)
    assert abs(mean.imag) < 5e-3, mean   # decay is real
    assert abs(mean.real - truth.real) < 0.01, (mean, truth)


def test_variance_grows_toward_resonance():
    """std_error grows as kR climbs toward π (the honest variance limit)."""
    x0 = np.array([0.3, 0.0, 0.0])
    rng = np.random.default_rng(0)
    se_low = solve_point_helmholtz(x0, _BallWithDatum(-(1.0**2)), rng,
                                   V=lambda x: -(1.0**2), n_paths=20_000).std_error
    rng = np.random.default_rng(0)
    se_high = solve_point_helmholtz(x0, _BallWithDatum(-(3.0**2)), rng,
                                    V=lambda x: -(3.0**2), n_paths=20_000).std_error
    assert se_high > se_low, (se_low, se_high)


# --- Controle de variância (variável de controle vs referência constante) --------

class _ConstDatumBall:
    """Bola unitária com dado de contorno g≡1 (variância de contorno = zero)."""

    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return 1.0


def test_cv_collapses_at_reference():
    """V≡V0 ⇒ X=X0 bit-a-bit, β=1, resíduo ≡ u0(x0): estimativa exata, variância ~0."""
    V0 = -(2.0 ** 2)
    x0 = np.array([0.3, 0.1, -0.2])
    u0 = _helm_exact(V0, x0)          # g≡1 closed form
    r = solve_point_helmholtz_cv(x0, _ConstDatumBall(), np.random.default_rng(0),
                                 V=lambda x: V0, V0=V0, u0_x0=u0, n_paths=3000)
    assert r.std_error < 1e-12, r.std_error
    assert abs(r.estimate - u0) < 1e-12, (r.estimate, u0)


def test_cv_reduces_variance_and_is_consistent():
    """V variável (contraste ~30%), sub-ressonante: CV corta a variância >2x sem viés."""
    V0 = -(2.5 ** 2)
    x0 = np.array([0.3, 0.0, 0.0])
    u0 = _helm_exact(V0, x0)
    V = lambda x: V0 * (1.0 + 0.3 * x[2])   # 30% de contraste espacial
    ratios = []
    for seed in range(4):
        plain = solve_point_helmholtz(x0, _ConstDatumBall(), np.random.default_rng(seed),
                                      V=V, n_paths=20_000)
        cv = solve_point_helmholtz_cv(x0, _ConstDatumBall(), np.random.default_rng(seed),
                                      V=V, V0=V0, u0_x0=u0, n_paths=20_000)
        ratios.append(cv.std_error / plain.std_error)
        # consistência: CV não muda a resposta, só a variância
        assert abs(cv.estimate - plain.estimate) < 4.0 * plain.std_error, (cv.estimate, plain.estimate)
    assert np.median(ratios) < 0.5, ("cv/plain std_error ratios", ratios)
