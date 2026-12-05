"""
Task 5 (graph star radius): reducao algebrica + certificado de raio-0 (sem MC).

`_star_radius_graph` (wos_stars_graph.py) generaliza `_star_radius`
(geowalk/wos_stars.py, so' IMPORTADO -- nunca alterado) para a fronteira
CURVA do esferoide-grafo: troca o gap p/ a esfera unitaria (1-a^2) pelo gap
analogo p/ a bola tangente ENGLOBANTE de raio R_c = domain.enclosing_ball_radius.

Dois gates:

  1. reducao algebrica: R_c=1, d=1-a reproduz `_star_radius` BIT A BIT --
     confere a derivacao do consultor no caso degenerado (f=0).
  2. certificado de passo-0 (decisivo, o que a derivacao promete): amostra a
     casca rasa do grafo em f=0.00335 e confere que a refletancia BRUTA
     ((c(p)*t/cosT)*(1-t/R)) cai em [0,1] SEM precisar do clamp -- se R_c/c_sup
     estiverem certos, o clamp de wos_stars_graph.py e' rede, nao muleta. Zero
     violacoes esperadas (se nao, `enclosing_ball_radius` precisa de mais
     margem -- ver wos_stars_graph.py/exterior.py).
"""
from __future__ import annotations

import numpy as np
import pytest

from geowalk.wos_stars import _star_radius

from geowalk.exterior import _DipoleGraphNeumannInterior
from geowalk.wos_stars_graph import _star_radius_graph, _star_radius_graph_batch
from geowalk.ray_graph import ray_graph_t


def test_star_radius_graph_batch_bate_o_escalar():
    """A versao em LOTE (_star_radius_graph_batch, usada pelo motor batched)
    deve dar EXATAMENTE o mesmo raio que o escalar `_star_radius_graph` por
    elemento -- e' a mesma formula vetorizada. Sem isso, a fidelidade do raio
    de estrela do motor batched fica so' afirmada (ressalva da revisao)."""
    eps = 1e-3
    rng = np.random.default_rng(0)
    d = rng.uniform(0.0, 0.9, size=64)                 # profundidades interiores
    for c_sup in (0.1, 0.5, 0.5000001, 0.6, 1.0, 2.0):  # os dois branches de c*R_c
        for R_c in (1.0, 1.2, 1.5):
            got = _star_radius_graph_batch(d, c_sup, R_c, eps)
            want = np.array([_star_radius_graph(float(di), c_sup, R_c, eps) for di in d])
            assert np.allclose(got, want, rtol=1e-12, atol=0.0), (
                c_sup, R_c, np.abs(got - want).max())


def test_star_radius_graph_reduz_a_star_radius_na_bola():
    # R_c=1.0, d=1-a: q2=(1-a)(1+a)=1-a^2 -- MESMA formula de _star_radius
    # (um lado do regime c<=0.5 e outro c>0.5, para pegar os dois branches).
    # rel_tol (nao ==) porque (1-a)*(1+a) e 1-a*a sao algebricamente iguais mas
    # nao bit-identicos -- a diferenca de ULP amplifica perto da singularidade
    # c->0.5 (fator (2c-1)^-1.5), sem nada de errado na REDUCAO algebrica.
    eps = 1e-3
    for a in (0.0, 0.2, 0.5, 0.8, 0.95, 0.999):
        for c in (0.1, 0.5, 0.5000001, 0.6, 1.0, 2.0):
            got = _star_radius_graph(1.0 - a, c, 1.0, eps)
            want = _star_radius(a, c, eps)
            assert got == pytest.approx(want, rel=1e-6), (a, c, got, want)


@pytest.mark.slow
def test_certificado_passo_zero_sem_violacao():
    """
    Amostra ~1e5 pontos x na casca rasa {1<=|x|<rho*(x^)} de f=0.00335, direcao
    v uniforme; pousa em p = x+t*v via `ray_graph_t`. Para toda batida t<=R (R
    da `_star_radius_graph`), confere 0<=(c(p)*t/cosT)*(1-t/R)<=1 -- a mesma
    quantidade que wos_stars_graph.py testa contra o clamp
    (`one_minus_rho_raw`). Zero violacoes e' o gate decisivo da derivacao.
    """
    rng = np.random.default_rng(0)
    dom = _DipoleGraphNeumannInterior(flattening=0.00335)
    eps = 1e-3
    n = 100_000
    n_hits = 0
    n_viol = 0
    for _ in range(n):
        xhat = rng.standard_normal(3)
        xhat /= np.linalg.norm(xhat)
        rho_max = float(dom.rho(xhat))
        r = 1.0 + rng.random() * (rho_max - 1.0)     # casca 1 <= |x| < rho*(x^)
        x = r * xhat
        v = rng.standard_normal(3)
        v /= np.linalg.norm(v)

        d = float(dom.dist_to_boundary(x))
        R_c = dom.enclosing_ball_radius
        c_sup = dom.c_sup
        R = _star_radius_graph(max(d, 0.0), c_sup, R_c, eps)

        t = float(ray_graph_t(x, v, dom.graph))
        if t > R:
            continue
        n_hits += 1
        p = x + t * v
        n_p = np.asarray(dom.outward_normal(p), dtype=float)
        cos_th = float(n_p @ (p - x)) / t
        c_p = float(dom.robin_coefficient(p))
        val = (c_p * t / cos_th) * (1.0 - t / R)
        if not (0.0 <= val <= 1.0):
            n_viol += 1

    assert n_hits > 0, "amostragem nao gerou nenhuma batida de fronteira (t<=R)"
    assert n_viol == 0, (n_viol, n_hits)
