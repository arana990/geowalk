"""
Testes do motor de reflexao OBLIQUA (Passo 3 -- camada de risco).

  1. bem-postura      -- angulo >= 90deg e' rejeitado (Lions-Sznitman);
  2. reprodutibilidade -- mesma semente => bit-a-bit;
  3. solucao constante por theta -- sinal/desconto/recorrencia (CEGO a escala);
  4. ancora theta=0    -- reproduz o RobinBall bit-a-bit (juiz da escala, i);
  5. reproducao da harmonica em theta moderado (juiz da escala, ii).

Run:  python -m pytest tests/ -v
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from geowalk.oblique import ObliqueBall
from geowalk.sphere import RobinBall
from geowalk.reflected import solve_point_robin


def test_ill_posed_angle_rejected():
    """theta >= 90deg: reflexao obliqua mal-posta (componente normal <= 0)."""
    with pytest.raises(AssertionError):
        ObliqueBall(theta=np.pi / 2)
    with pytest.raises(AssertionError):
        ObliqueBall(theta=np.pi)
    with pytest.raises(AssertionError):
        ObliqueBall(theta=-0.1)


def test_reproducibility():
    """Mesma semente => resultado bit-identico (invariante #4)."""
    ball = ObliqueBall(theta=np.deg2rad(45))
    x0 = np.array([0.3, 0.2, 0.1])
    r1 = solve_point_robin(x0, ball, np.random.default_rng(7), n_paths=200, dx=0.05, max_steps=500)
    r2 = solve_point_robin(x0, ball, np.random.default_rng(7), n_paths=200, dx=0.05, max_steps=500)
    assert r1.estimate == r2.estimate
    assert np.array_equal(r1.contributions, r2.contributions)


def test_theta_zero_matches_normal_reflection():
    """
    ANCORA (juiz da escala, parte i): em theta=0 a reflexao obliqua E' a
    reflexao normal, entao ObliqueBall(0) tem que reproduzir o RobinBall
    BIT-A-BIT (mesma semente/params). Se nao bater exato, a construcao de
    nu/reflect/robin_f esta errada.
    """
    x0 = np.array([0.3, 0.2, 0.1])
    params = dict(n_paths=300, dx=0.05, eps=0.05, max_steps=1000)
    r_normal = solve_point_robin(x0, RobinBall(), np.random.default_rng(11), **params)
    r_oblique = solve_point_robin(x0, ObliqueBall(theta=0.0), np.random.default_rng(11), **params)
    assert r_oblique.estimate == r_normal.estimate
    assert np.array_equal(r_oblique.contributions, r_normal.contributions)


def test_constant_solution_recovered_across_theta():
    """
    Solucao constante por theta: sinal/desconto/recorrencia. Para u==K, a BC
    obliqua COERCIVA da' f = du/dnu + cK = +cK (derivada direcional de
    constante e' 0), e o estimador devolve K para todo theta, pois
    integral c e^{-cL} dL = 1. NAO valida a escala do local time (e' cego a um
    fator alpha(theta); ver spec sec 2) -- so garante que o reflect obliquo
    mantem a recorrencia.
    """
    class _ConstObliqueBall(ObliqueBall):
        K = 7.0
        def robin_f(self, p):
            return +self.robin_coefficient * self.K

    x0 = np.array([0.3, 0.2, 0.1])
    for theta_deg in [0, 30, 60, 80]:
        ball = _ConstObliqueBall(theta=np.deg2rad(theta_deg))
        res = solve_point_robin(x0, ball, np.random.default_rng(0),
                                n_paths=200, dx=0.05, max_steps=4000)
        # Deficit de DISCRETIZACAO DO DESCONTO (nao truncamento: frac_trunc=0). A
        # soma discreta de e^{-cL} dL sub-estima a integral por O(dL)=O(tau/cos θ);
        # cresce com 1/cos θ (θ=80 o amplifica) e e' ~um pouco maior com o default
        # recalibrado (eps=dx/_RHO_CAL da tau maior que o antigo 3*dx). E' um gate
        # de SANIDADE (sinal/recorrencia), cego ao fator alpha(θ) -- ver docstring.
        # Tolerancia 0.02 relativo cobre esse deficit (θ=80: ~1.5%) e ainda reprova
        # um flip de sinal (>100%) ou erro de escala.
        assert abs(res.estimate - _ConstObliqueBall.K) < 0.02 * _ConstObliqueBall.K, \
            f"theta={theta_deg}: {res.estimate}"


def test_reproduces_harmonic_at_moderate_theta():
    """
    Reproducao da harmonica em theta moderado (juiz da escala, parte ii),
    dentro de 4*std_error (ballpark, mesmo caveat de vies em dx grosso do
    Passo 2). Um fator de escala alpha(theta) errado apareceria como desvio
    estruturado -- se este teste falhar de forma sistematica (nao ruido),
    e' o achado de calibracao da escala do local time obliquo; investigar e
    calibrar em oblique.py, NAO enfraquecer a asercao.
    """
    x0 = np.array([0.3, 0.2, 0.1])
    exact = ObliqueBall.exact(x0)
    ball = ObliqueBall(theta=np.deg2rad(30))
    res = solve_point_robin(x0, ball, np.random.default_rng(2024),
                            n_paths=1000, dx=0.03, eps=0.03, max_steps=4000)
    assert abs(res.estimate - exact) < 4 * res.std_error


def test_reflect_geometry_oblique():
    """
    Fixa a matematica do reflect() obliquo (o esquema de semi-espaco tangente):
    o ponto refletido cai NA esfera e o deslocamento tangencial e' ~ d*tan(theta).
    Em theta=0 nao ha deslocamento tangencial (reflect == project).
    """
    R = 1.0
    d = 0.02
    p_hat = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    x_out = (R + d) * p_hat  # ponto fora da esfera unitaria

    # theta=0: reflexao radial, sem componente tangencial.
    b0 = ObliqueBall(theta=0.0)
    assert np.allclose(b0.reflect(x_out), b0.project(x_out))

    for theta_deg in [30, 60]:
        ball = ObliqueBall(theta=np.deg2rad(theta_deg))
        r = ball.reflect(x_out)
        assert np.isclose(np.linalg.norm(r), R)          # cai na esfera (snap)
        tang = r - (r @ p_hat) * p_hat                    # componente tangencial
        expected = d * np.tan(np.deg2rad(theta_deg))      # ~ d*tan(theta) (pre-snap)
        assert np.isclose(np.linalg.norm(tang), expected, rtol=0.1), \
            f"theta={theta_deg}: |tang|={np.linalg.norm(tang):.5f} vs {expected:.5f}"


def test_xy_analytic_oblique():
    """
    Valida a escala 1/cosθ (C4): u=xy com reflexao obliqua e BC coerciva
    f = grad(u).nu + c u. A verdade e' u(x0)=+0.06 para TODO theta (u resolve o
    problema obliquo por construcao). Sem a escala 1/cosθ, o motor daria valor
    theta-dependente errado. Tolerancia apertada.
    """
    class _XYObliqueBall(ObliqueBall):
        @staticmethod
        def exact(x):
            x = np.asarray(x, dtype=float); return x[..., 0] * x[..., 1]
        def robin_f(self, p):
            p = np.asarray(p, dtype=float)
            zero = np.zeros_like(p[..., 0])
            grad = np.stack([p[..., 1], p[..., 0], zero], axis=-1)
            return (np.sum(grad * self._nu(p), axis=-1)
                    + self.robin_coefficient * self.exact(p))

    x0 = np.array([0.3, 0.2, 0.1])
    for theta_deg in [30, 60]:
        ball = _XYObliqueBall(theta=np.deg2rad(theta_deg))
        # regime CONVERGIDO (ver test_xy_analytic); max_steps generoso por
        # margem (a dinamica obliqua muda a contagem de passos por caminho).
        res = solve_point_robin(x0, ball, np.random.default_rng(2),
                                n_paths=6000, dx=0.03, eps=0.03, max_steps=60000)
        assert res.frac_truncated < 0.15, f"theta={theta_deg}: trunc {res.frac_truncated}"
        assert abs(res.estimate - 0.06) < 0.02, f"theta={theta_deg}: {res.estimate}"
