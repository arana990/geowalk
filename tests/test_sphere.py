"""
Testes do domínio esférico com verdade analítica.

Cobrem a nova RobinBall (solução de Zhou-Cai + dado de Robin) e garantem que o
refactor da geometria não alterou o comportamento da UnitBall já validada.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from geowalk.sphere import UnitBall, RobinBall


def test_unitball_behaviour_unchanged():
    """O refactor da geometria não pode mudar a API/valores da UnitBall."""
    ball = UnitBall(radius=1.0)
    x = np.array([0.3, 0.4, 0.1])
    assert np.isclose(ball.dist_to_boundary(x), 1.0 - np.linalg.norm(x))
    p = ball.project(x)
    assert np.isclose(np.linalg.norm(p), 1.0)
    assert np.isclose(ball.boundary_value(p), p[0] * p[1])
    assert np.isclose(UnitBall.exact(x), x[0] * x[1])


def test_outward_normal_is_radial():
    """Na bola, a normal externa é x/|x|; na origem, uma direção arbitrária unitária."""
    ball = RobinBall()
    x = np.array([0.3, -0.4, 0.2])
    n = ball.outward_normal(x)
    assert np.isclose(np.linalg.norm(n), 1.0)
    assert np.allclose(n, x / np.linalg.norm(x))
    n0 = ball.outward_normal(np.zeros(3))
    assert np.isclose(np.linalg.norm(n0), 1.0)


def test_exact_solution_is_harmonic():
    """u = sin(3x) sin(4y) e^{5z} + 5 é harmônica: Laplaciano numérico ~ 0."""
    x = np.array([0.2, -0.1, 0.15])
    h = 1e-4
    lap = 0.0
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        lap += (RobinBall.exact(x + e) - 2 * RobinBall.exact(x) + RobinBall.exact(x - e)) / h**2
    assert abs(lap) < 1e-3


def test_robin_f_matches_finite_difference_normal_derivative():
    """
    f = du/dn + c u (forma coerciva). Verifica com uma derivada normal por
    diferença finita (checagem independente do gradiente analítico usado em
    robin_f).
    """
    ball = RobinBall(robin_coefficient=1.0)
    p = ball.project(np.array([1.0, 2.0, -0.5]))  # ponto na esfera unitária
    n = ball.outward_normal(p)
    d = 1e-5
    dudn = (RobinBall.exact(p + d * n) - RobinBall.exact(p - d * n)) / (2 * d)
    expected = dudn + ball.robin_coefficient * RobinBall.exact(p)
    assert abs(ball.robin_f(p) - expected) < 1e-4


def test_robinball_reflect_is_radial_projection():
    """Reflexão normal: o pull-back é a projeção radial (direção = normal)."""
    ball = RobinBall()
    x_out = np.array([1.3, -0.4, 0.2])  # fora da bola unitária
    assert np.allclose(ball.reflect(x_out), ball.project(x_out))


def test_domain_methods_are_array_polymorphic():
    """Os metodos do dominio devem operar em lote (N,3) e casar, linha a linha,
    com a versao escalar (3,)."""
    ball = RobinBall(robin_coefficient=1.0)
    pts = np.array([[0.3, 0.4, 0.1], [0.5, -0.2, 0.3], [0.0, 0.0, 0.0]])
    d = ball.dist_to_boundary(pts)
    assert d.shape == (3,)
    for i, p in enumerate(pts):
        assert np.isclose(d[i], ball.dist_to_boundary(p))
    P = ball.project(pts)
    assert P.shape == (3, 3)
    assert np.allclose(P[0], ball.project(pts[0]))
    f = ball.robin_f(ball.project(pts[:2]))
    assert f.shape == (2,)
    assert np.isclose(f[0], ball.robin_f(ball.project(pts[0])))
