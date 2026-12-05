"""
Testes do Dirichlet exterior via transformada de Kelvin (Passo 3.5a).

Validam a reducao do problema exterior (Laplace(T)=0 em |x|>R, T->0 no infinito)
ao interior, contra harmonicas exteriores fechadas:
  - monopolo T=1/|x| (g constante => interior exato, variancia ~zero);
  - dipolo T=(x.d)/|x|^3 (interior linear; caso nao-trivial, dentro das barras).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from geowalk.ellipsoid_graph import EllipsoidGraph
from geowalk.exterior import (
    KelvinDirichletExterior, _MonopoleInterior, _DipoleInterior,
    KelvinObliqueNeumann, _DipoleObliqueNeumannInterior,
    _GraphNeumannInterior, _DipoleGraphNeumannInterior)


def test_inversion_is_involution_and_maps_exterior_to_interior():
    R = 2.0
    k = KelvinDirichletExterior(_MonopoleInterior(radius=R), radius=R)
    x0 = np.array([3.0, -1.0, 2.0])  # exterior: |x0| ~ 3.74 > R
    y0 = k.to_interior(x0)
    assert np.linalg.norm(y0) < R                       # cai no interior
    assert np.isclose(np.linalg.norm(y0), R**2 / np.linalg.norm(x0))
    assert np.allclose(k.to_interior(k.to_interior(x0)), x0)        # involucao


def test_monopole_exact():
    """g constante => T~ interior = 1/R exato => T(x0) = 1/|x0| exato (var ~0)."""
    R = 2.0
    dom = _MonopoleInterior(radius=R)
    k = KelvinDirichletExterior(dom, radius=R)
    x0 = np.array([3.0, -1.0, 2.0])
    res = k.solve(x0, np.random.default_rng(0), n_paths=500)
    truth = dom.exact_exterior(x0)                      # = 1/|x0|
    assert np.isclose(res.estimate, truth, atol=1e-12)
    assert res.std_error == 0.0


def test_dipole_within_error_bars():
    """Dipolo (interior linear): estimativa dentro de 4 erros-padrao da verdade."""
    R = 1.0
    dom = _DipoleInterior(radius=R, d=(1.0, 0.5, -0.3))
    k = KelvinDirichletExterior(dom, radius=R)
    x0 = np.array([1.5, 0.4, 0.8])                      # |x0| ~ 1.76 > R
    res = k.solve(x0, np.random.default_rng(2024), n_paths=40000)
    truth = dom.exact_exterior(x0)
    assert abs(res.estimate - truth) < 4 * res.std_error, f"est={res.estimate} truth={truth}"


def test_reproducibility():
    R = 1.0
    k = KelvinDirichletExterior(_DipoleInterior(radius=R), radius=R)
    x0 = np.array([1.5, 0.4, 0.8])
    r1 = k.solve(x0, np.random.default_rng(7), n_paths=2000)
    r2 = k.solve(x0, np.random.default_rng(7), n_paths=2000)
    assert r1.estimate == r2.estimate
    assert np.array_equal(r1.contributions, r2.contributions)


def _dipole_oblique_setup(theta_deg, R=1.0, d=(0.7, -0.4, 1.1)):
    theta = np.deg2rad(theta_deg)
    interior = _DipoleObliqueNeumannInterior(theta=theta, radius=R, d=d,
                                             wind=(0.2, 1.0, -0.3))
    return KelvinObliqueNeumann(interior, radius=R), interior


# Tolerancia CIENTE-DO-VIES (relativa), nao 4*std_error. A reducao de Kelvin e os
# sinais sao EXATOS (residuo 5.7e-11 por diferenca finita; um flip de sinal daria
# +90.7%/+127.5%). O residuo ~10-12% no regime do gate (dx=0.03, N=8000) e' vies
# do estimador de FAIXA do motor refletido.
#
# ATENCAO -- este vies NAO CONVERGE com dx (medido em
# experiments/kelvin_oblique_convergence.py, seed 20260709): ele e' funcao da
# razao dx/eps, e como os testes usam eps=dx, a razao fica presa em 1 e refinar
# dx por 16x nao muda nada. Nao "aperte" estes testes esperando que dx menor
# reduza o erro -- nao reduz. A janela 20% cobre o vies + ruido MC e AINDA
# reprova um flip de sinal ou um erro de fator ~2. Valida o MECANISMO (reducao +
# transformada obliqua-Robin + estrutura em θ/sinal/ancora θ=0), nao a acuracia
# fina, que exige o motor de reflexao exata (Passo 3.6). Ver draft.md Sec 4.5.
def test_oblique_neumann_anchor_theta0():
    """theta=0: recai no Neumann normal via Kelvin (c=1/R). Reproduz o dipolo."""
    k, interior = _dipole_oblique_setup(0.0, R=1.0)
    x0 = np.array([1.5, 0.4, 0.8])                    # |x0|~1.76 > R
    res = k.solve(x0, np.random.default_rng(2024),
                  n_paths=8000, dx=0.03, eps=0.03, max_steps=40000)
    assert res.frac_truncated < 0.1
    truth = interior.exact_exterior(x0)               # = (x0.d)/|x0|^3
    assert abs(res.estimate - truth) < 0.20 * abs(truth), \
        f"est={res.estimate} truth={truth} (rel={100*(res.estimate-truth)/truth:.1f}%)"


def test_oblique_neumann_theta_sweep():
    """Sweep de obliquidade: reproduz o dipolo exterior (tolerancia ciente-do-vies)."""
    x0 = np.array([1.5, 0.4, 0.8])
    for theta_deg in [15, 30, 45]:
        k, interior = _dipole_oblique_setup(theta_deg, R=1.0)
        res = k.solve(x0, np.random.default_rng(7 + theta_deg),
                      n_paths=8000, dx=0.03, eps=0.03, max_steps=40000)
        assert res.frac_truncated < 0.15, f"theta={theta_deg}: trunc {res.frac_truncated}"
        truth = interior.exact_exterior(x0)
        assert abs(res.estimate - truth) < 0.20 * abs(truth), \
            f"theta={theta_deg}: est={res.estimate} truth={truth} (rel={100*(res.estimate-truth)/truth:.1f}%)"


def test_oblique_neumann_reproducibility():
    k, _ = _dipole_oblique_setup(30.0)
    x0 = np.array([1.5, 0.4, 0.8])
    r1 = k.solve(x0, np.random.default_rng(3), n_paths=1000, dx=0.05, eps=0.05, max_steps=20000)
    r2 = k.solve(x0, np.random.default_rng(3), n_paths=1000, dx=0.05, eps=0.05, max_steps=20000)
    assert r1.estimate == r2.estimate
    assert np.array_equal(r1.contributions, r2.contributions)


def test_oblique_neumann_ill_posed_rejected():
    import pytest
    with pytest.raises(AssertionError):
        _DipoleObliqueNeumannInterior(theta=np.pi / 2, radius=1.0, d=(1.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# Caso r != R (contorno NAO e' a esfera de inversao). draft.md Sec 3.4 "caso
# geral": a bola interior vira rho=R^2/r, c=cos(theta)/rho, e o dado ganha o
# fator (r/R)^3 com o ponto fisico mapeado por x=(r^2/R^2) p. r=R e' o caso
# especial ja validado; estes testes cobrem r<R e r>R.
# ---------------------------------------------------------------------------

def _kelvin_dipole_image(y, R, d):
    """T~(y) = (R/|y|) T(R^2 y/|y|^2), T=(x.d)/|x|^3 (imagem de Kelvin, POR DEF)."""
    y = np.asarray(y, dtype=float); d = np.asarray(d, dtype=float)
    ny = np.linalg.norm(y, axis=-1, keepdims=True)
    x = R ** 2 * y / ny ** 2
    return (R / ny[..., 0]) * (x @ d) / np.linalg.norm(x, axis=-1) ** 3


def test_general_r_interior_radius_and_coefficient():
    """A bola interior e' rho=R^2/r e c=cos(theta)/rho (nao 1/r nem 1/R)."""
    R, r, theta = 1.0, 0.6, np.deg2rad(30)
    dom = _DipoleObliqueNeumannInterior(theta=theta, radius=R, d=(1.0, 0.3, -0.2),
                                        boundary_radius=r)
    assert dom.radius == pytest.approx(R ** 2 / r)
    assert dom.robin_coefficient == pytest.approx(np.cos(theta) / (R ** 2 / r))


def test_general_r_reduces_to_rR_when_equal():
    """boundary_radius=R reproduz o caso r=R byte-a-byte (retrocompat)."""
    R, theta, d = 1.3, np.deg2rad(25), (0.7, -0.4, 1.1)
    P = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0], [0.5, -0.5, 0.707]]) * 1.3
    base = _DipoleObliqueNeumannInterior(theta=theta, radius=R, d=d)
    gen = _DipoleObliqueNeumannInterior(theta=theta, radius=R, d=d, boundary_radius=R)
    assert np.array_equal(gen.robin_f(P), base.robin_f(P))
    assert gen.radius == base.radius


@pytest.mark.parametrize("R,r", [(1.0, 0.6), (1.0, 1.7), (2.0, 1.2)])
@pytest.mark.parametrize("theta_deg", [0.0, 30.0, 60.0])
def test_general_r_bc_is_exact_by_finite_difference(R, r, theta_deg):
    """
    GUARDA DA DERIVACAO (deterministico, exato). No contorno interior |p|=rho, a
    imagem de Kelvin T~ do dipolo tem de satisfazer a BC interior que o dominio
    codifica:  dT~/dmu + c T~ = f (=robin_f/datum). Se c, mu ou o fator (r/R)^3
    estiverem errados, o residuo explode; um flip de sinal daria O(1).
    """
    theta, d = np.deg2rad(theta_deg), (1.0, 0.3, -0.2)
    dom = _DipoleObliqueNeumannInterior(theta=theta, radius=R, d=d,
                                        boundary_radius=r, wind=(0.2, 1.0, -0.3))
    rho = dom.radius
    phat = np.array([0.4, -0.5, 0.766]); phat /= np.linalg.norm(phat)
    p = rho * phat
    mu = dom._nu(p)                                   # direcao obliqua interior
    c = dom.robin_coefficient
    f = dom.robin_f(p)                                # o datum transformado
    h = 1e-6
    dTtil_dmu = (_kelvin_dipole_image(p + h * mu, R, d)
                 - _kelvin_dipole_image(p - h * mu, R, d)) / (2 * h)
    residual = dTtil_dmu + c * _kelvin_dipole_image(p, R, d) - f
    assert abs(residual) < 1e-6, f"R={R} r={r} theta={theta_deg}: residuo BC={residual:.2e}"


@pytest.mark.parametrize("R,r,theta_deg", [(1.0, 0.7, 30.0), (1.0, 1.5, 20.0)])
def test_general_r_recovers_dipole(R, r, theta_deg):
    """
    Gate end-to-end r!=R: recupera T(x0) do dipolo exterior. Tolerancia
    CIENTE-DO-VIES (20%, como no caso r=R): o motor de faixa carrega o vies
    dx/eps ~10-15% que NAO converge (draft 4.5); a janela reprova flip de sinal
    (+90%/+127%) e fator 2, nao mede acuracia fina.
    """
    theta = np.deg2rad(theta_deg)
    interior = _DipoleObliqueNeumannInterior(theta=theta, radius=R, d=(0.7, -0.4, 1.1),
                                             wind=(0.2, 1.0, -0.3), boundary_radius=r)
    k = KelvinObliqueNeumann(interior, radius=R)
    x0 = np.array([2.3, 0.5, 1.1])                    # |x0|~2.62 > r (exterior fisico)
    assert np.linalg.norm(x0) > r
    res = k.solve(x0, np.random.default_rng(100 + int(theta_deg)),
                  n_paths=8000, dx=0.03, eps=0.03, max_steps=60000)
    assert res.frac_truncated < 0.15, f"R={R} r={r}: trunc {res.frac_truncated}"
    truth = interior.exact_exterior(x0)
    assert abs(res.estimate - truth) < 0.20 * abs(truth), \
        f"R={R} r={r} theta={theta_deg}: est={res.estimate} truth={truth} " \
        f"(rel={100*(res.estimate-truth)/truth:.1f}%)"


# ===========================================================================
# Task 2 (Passo 5d): Neumann NORMAL exterior sobre um ESFEROIDE OBLATO via
# Kelvin + grafo. O contorno fisico e' o elipsoide (nao a esfera de inversao);
# a imagem interior e' EllipsoidGraph e a transformada da BC vira CAMPOS
# c(p)=(n_grafo.p^)/|p| e f(p)=(R/|p|)^3 delta_g. Gate de verdade fechada com
# o dipolo T=(x.d)/|x|^3 exterior ao elipsoide.
# ===========================================================================

def _kelvin_dipole_image(y, R, d):
    """T~(y) = (R/|y|) T(R^2 y/|y|^2), T=(x.d)/|x|^3 (imagem de Kelvin, POR DEF).
    (Duplicado do bloco r!=R acima; independente da geometria do contorno.)"""
    y = np.asarray(y, dtype=float); d = np.asarray(d, dtype=float)
    ny = np.linalg.norm(y, axis=-1, keepdims=True)
    x = R ** 2 * y / ny ** 2
    return (R / ny[..., 0]) * (x @ d) / np.linalg.norm(x, axis=-1) ** 3


@pytest.mark.parametrize("flattening", [0.1, 0.05, 1.0 / 298.257])
def test_graph_bc_is_exact_by_finite_difference(flattening):
    """
    GUARDA DA DERIVACAO (deterministico, exato). No contorno interior do grafo
    (|p|=rho*(p^)), a imagem de Kelvin T~ do dipolo tem de satisfazer a BC
    interior que o dominio codifica: dT~/dn_grafo + c(p) T~ = f (=robin_f). Se
    c(p), a normal do grafo ou o fator (R/|p|)^3 estiverem errados, o residuo
    explode; um flip de sinal ou fator 2 daria O(1). Testa polo, equador e
    direcoes genericas.
    """
    R, d = 1.0, np.array([1.0, 0.3, -0.2])
    dom = _DipoleGraphNeumannInterior(flattening=flattening, R=R, d=d)
    dirs = np.array([[0.4, -0.5, 0.766], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0],
                     [0.6, 0.6, 0.529], [-0.3, 0.7, -0.65]])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    h = 1e-6
    for phat in dirs:
        p = dom.rho(phat) * phat                      # ponto no contorno interior
        n_g = dom.outward_normal(p)                   # normal (=direcao de reflexao)
        c = float(dom._c_field(p))
        f = float(dom.robin_f(p))
        dTtil_dn = (_kelvin_dipole_image(p + h * n_g, R, d)
                    - _kelvin_dipole_image(p - h * n_g, R, d)) / (2 * h)
        residual = dTtil_dn + c * _kelvin_dipole_image(p, R, d) - f
        assert abs(residual) < 1e-7, f"f={flattening} dir={phat}: residuo BC={residual:.2e}"


def test_graph_flat_reduces_datum_to_spherical():
    """Regressao DETERMINISTICA: achatamento 0 => o datum e o c do grafo
    coincidem com o gabarito esferico normal (_DipoleObliqueNeumannInterior,
    theta=0). Isola a transformada da geometria/MC."""
    R, d = 1.0, np.array([0.7, -0.4, 1.1])
    graph = _DipoleGraphNeumannInterior(flattening=0.0, R=R, d=d)
    sphere = _DipoleObliqueNeumannInterior(theta=0.0, radius=R, d=d)
    P = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0], [0.5, -0.5, 0.707]])
    P /= np.linalg.norm(P, axis=-1, keepdims=True)    # no contorno |p|=R
    assert np.allclose(graph.robin_f(P), sphere.robin_f(P), atol=1e-12)
    assert np.allclose(graph._c_field(P), 1.0 / R, atol=1e-12)  # c esferico = 1/R


# Tolerancia CIENTE-DO-VIES 20% (como o gate r!=R): o motor de FAIXA carrega o
# vies dx/eps ~10-15% que NAO converge (Sec 1.1) MAIS a distorcao O(tan^2 beta)
# da geometria do grafo. A janela reprova flip de sinal e fator 2; nao mede
# acuracia fina. >=3 sementes (regra 4 da Sec 1.1).
def test_kelvin_elipsoide_recupera_dipolo():
    """Gate de verdade fechada EXTERIOR ao elipsoide: dipolo T=(x.d)/|x|^3, seu
    delta_g NORMAL na superficie elipsoidal transformado, recuperado pelo solve
    Kelvin+grafo num x0 exterior. Achatamento EXAGERADO (0.1) para estressar a
    geometria nao-esferica."""
    R, d = 1.0, np.array([0.7, -0.4, 1.1])
    interior = _DipoleGraphNeumannInterior(flattening=0.1, R=R, d=d)
    k = KelvinObliqueNeumann(interior, radius=R)
    x0 = np.array([1.5, 0.4, 0.8])                    # |x0|~1.76 > r_ell<=1 (exterior)
    truth = interior.exact_exterior(x0)
    for seed in (20260712, 1, 2):
        res = k.solve(x0, np.random.default_rng(seed),
                      n_paths=8000, dx=0.03, eps=0.03, max_steps=60000)
        assert res.frac_truncated < 0.05, f"seed={seed}: trunc {res.frac_truncated}"
        assert abs(res.estimate - truth) < 0.20 * abs(truth), \
            f"seed={seed}: est={res.estimate} truth={truth} " \
            f"(rel={100*(res.estimate-truth)/truth:.1f}%)"


def test_kelvin_elipsoide_flat_reproduz_esferico():
    """Regressao end-to-end: achatamento 0 reproduz o KelvinObliqueNeumann
    esferico (theta=0), mesma semente, dentro do ruido MC (as trajetorias
    diferem — grafo vs ObliqueBall — mas ambos estimam a mesma verdade)."""
    R, d = 1.0, np.array([0.7, -0.4, 1.1])
    x0 = np.array([1.5, 0.4, 0.8])
    graph = _DipoleGraphNeumannInterior(flattening=0.0, R=R, d=d)
    sphere = _DipoleObliqueNeumannInterior(theta=0.0, radius=R, d=d)
    rg = KelvinObliqueNeumann(graph, radius=R).solve(
        x0, np.random.default_rng(2024), n_paths=8000, dx=0.03, eps=0.03, max_steps=60000)
    rs = KelvinObliqueNeumann(sphere, radius=R).solve(
        x0, np.random.default_rng(2024), n_paths=8000, dx=0.03, eps=0.03, max_steps=60000)
    combined = np.hypot(rg.std_error, rs.std_error)
    assert abs(rg.estimate - rs.estimate) < 4.0 * combined, \
        f"graph={rg.estimate} sphere={rs.estimate} (4*se={4*combined:.4f})"


def test_kelvin_elipsoide_reprodutibilidade():
    interior = _DipoleGraphNeumannInterior(flattening=0.1, R=1.0, d=(0.7, -0.4, 1.1))
    k = KelvinObliqueNeumann(interior, radius=1.0)
    x0 = np.array([1.5, 0.4, 0.8])
    r1 = k.solve(x0, np.random.default_rng(3), n_paths=1000, dx=0.05, eps=0.05, max_steps=20000)
    r2 = k.solve(x0, np.random.default_rng(3), n_paths=1000, dx=0.05, eps=0.05, max_steps=20000)
    assert r1.estimate == r2.estimate
    assert np.array_equal(r1.contributions, r2.contributions)


def test_enclosing_ball_radius_e_c_sup():
    """Portao (sem MC) das duas propriedades da Task 1 do motor estrelado:
    enclosing_ball_radius (geometria pura, EllipsoidGraph) e c_sup (cota do
    campo de Robin do grafo, _GraphNeumannInterior/_DipoleGraphNeumannInterior).
    f=0 reduz aos valores da bola byte a byte; f=0.05 confere as formulas
    fechadas 1.5/(1-e^2) e 1/rho_min contra o proprio calculo da classe."""
    assert EllipsoidGraph(flattening=0.0).enclosing_ball_radius == 1.0

    f = 0.05
    e2 = 2.0 * f - f * f
    assert EllipsoidGraph(flattening=f).enclosing_ball_radius == \
        pytest.approx(1.5 / (1.0 - e2))

    assert _DipoleGraphNeumannInterior(flattening=0.0).c_sup == pytest.approx(1.0)

    R = 1.0
    dom = _DipoleGraphNeumannInterior(flattening=f, R=R)
    assert dom.c_sup == pytest.approx(1.0 / dom._rho_min)
    assert dom._rho_min == R                      # rho_min = R (equador, f=0..1)
    assert dom.graph is dom
