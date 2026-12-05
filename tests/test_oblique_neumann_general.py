import numpy as np
import pytest
from geowalk.exterior import _ObliqueNeumannInterior, _DipoleObliqueNeumannInterior


def test_general_robin_f_is_datum():
    # o domínio geral apenas devolve o datum como robin_f
    datum = lambda p: np.asarray(p)[..., 0] * 2.0 + 1.0
    dom = _ObliqueNeumannInterior(0.3, 1.0, datum=datum)
    P = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]])
    assert np.allclose(dom.robin_f(P), datum(P))


def test_general_nu_is_mu_minus():
    # direção de reflexão interior = cosθ·p̂ − sinθ·τ (SINAL MENOS)
    dom = _ObliqueNeumannInterior(0.4, 1.0, datum=lambda p: np.zeros(np.shape(p)[:-1]))
    p = np.array([1.0, 0.0, 0.0]); p_hat = p / np.linalg.norm(p)
    tau = dom._tangent(p_hat)
    assert np.allclose(dom._nu(p), dom._cos * p_hat - dom._sin * tau)


def test_general_c_is_cos_over_R():
    dom = _ObliqueNeumannInterior(0.5, 2.0, datum=lambda p: np.zeros(np.shape(p)[:-1]))
    assert dom.robin_coefficient == pytest.approx(np.cos(0.5) / 2.0)


def test_dipole_refactor_robin_f_matches_formula():
    # a refatoração NÃO muda a matemática do dipolo: robin_f = -[cosθ dTdn + sinθ dTdτ]
    dip = _DipoleObliqueNeumannInterior(0.4, radius=1.0, d=(1.0, 0.0, 0.0))
    p = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    p_hat = p / np.linalg.norm(p, axis=-1, keepdims=True)
    tau = dip._tangent(p_hat)
    grad = dip._grad_dipole(p)
    dTdn = np.sum(grad * p_hat, axis=-1); dTdtau = np.sum(grad * tau, axis=-1)
    expected = -(dip._cos * dTdn + dip._sin * dTdtau)
    assert np.allclose(dip.robin_f(p), expected)


def test_dipole_exact_exterior_unchanged():
    dip = _DipoleObliqueNeumannInterior(0.3, radius=1.0, d=(1.0, 0.0, 0.0))
    x0 = np.array([1.5, 0.3, 0.2])
    assert dip.exact_exterior(x0) == pytest.approx(x0 @ dip.d / np.linalg.norm(x0) ** 3)
