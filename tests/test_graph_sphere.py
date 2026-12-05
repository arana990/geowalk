"""
Testes do dominio grafo-sobre-esfera (Passo 5d, 1o marco) + c variavel no motor.

Guardam, em camadas isolaveis:
  1. c-campo == c-escalar quando o campo e' constante (plumbing do desconto
     e^{-int c dL}; o caminho escalar do motor e' preservado byte a byte);
  2. bump nulo reduz a geometria de bola BIT a BIT (regressao da geometria);
  3. a cota de distancia com declive e' de fato INFERIOR (falsificador por
     nuvem densa de fronteira);
  4. a normal do grafo e' o gradiente do level set (diferenca finita);
  5. gate de verdade fechada: c VARIAVEL na esfera (isola o c-campo);
  6. gate de verdade fechada: BUMP + c variavel (a cadeia toda).

Tolerancias dos gates 5-6 sao CIENTES-DO-VIES (Sec. 1.1 do CLAUDE.md): janela
0.015 sobre a verdade 0.06 cobre vies de faixa (~0.5-1.6% pos-recalibracao
rho=0.62) + distorcao O(tan^2 beta) do grafo + ruido MC (~4.3*se), e AINDA
rejeita sinal trocado (0.12) e fator 2 (0.03). >= 3 sementes por gate
(regra 4 da Sec. 1.1). Medido em 2026-07-12 (sementes 20260712/1/2,
n_paths/dx dos testes, cota de distancia com teto ja corrigida): |erro| max
0.0044 (esfera c-var), 0.0045 (bump), se ~0.0032-0.0036 — ruido MC domina,
nenhum vies visivel acima da barra.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from geowalk.graph_sphere import BumpRobinXY
from geowalk.reflected import solve_point_robin
from geowalk.sphere import RobinBallXY

X0 = np.array([0.3, 0.2, 0.1])
TRUTH = 0.06                      # u = x*y em X0


def test_c_campo_constante_equivale_a_escalar():
    """Campo c(p) == 1 constante e c escalar 1.0 dao a MESMA estimativa (a
    integral int c dL colapsa em c*L termo a termo). Valida o plumbing do
    caminho c-campo do motor contra o caminho escalar original."""
    d_esc = BumpRobinXY(radius=0.9, amp=0.0, c1=0.0)
    d_campo = BumpRobinXY(radius=0.9, amp=0.0, c1=0.0)
    d_campo.robin_coefficient = lambda p: np.full(np.asarray(p).shape[:-1], 1.0)
    a = solve_point_robin(X0, d_esc, np.random.default_rng(5), n_paths=2000, dx=0.03)
    b = solve_point_robin(X0, d_campo, np.random.default_rng(5), n_paths=2000, dx=0.03)
    # mesma trajetoria (RNG identico); toleramos so reordenacao de float na
    # acumulacao (medido: diff = 0.0)
    assert abs(a.estimate - b.estimate) < 1e-12, (a.estimate, b.estimate)


def test_bump_zero_reduz_a_esfera():
    """amp=0 e c1=0: o grafo E' a esfera de raio 0.9 e o dominio deve
    reproduzir RobinBallXY com a mesma semente. As primitivas foram escritas
    com a MESMA ordem de operacoes float (projecao x*(rho/|x|), distancia
    rho-|x| com cos(beta)=1.0 exato), entao as trajetorias sao bit a bit
    identicas; so a normal (renormalizada no grafo) perturba o ultimo bit de
    robin_f. Medido: diff ~1e-17."""
    d_bump = BumpRobinXY(radius=0.9, amp=0.0, c1=0.0)
    d_ball = RobinBallXY(radius=0.9, robin_coefficient=1.0)
    a = solve_point_robin(X0, d_bump, np.random.default_rng(3), n_paths=2000, dx=0.03)
    b = solve_point_robin(X0, d_ball, np.random.default_rng(3), n_paths=2000, dx=0.03)
    assert abs(a.estimate - b.estimate) < 1e-12, (a.estimate, b.estimate)
    assert a.frac_truncated == b.frac_truncated


def test_cota_de_distancia_e_inferior():
    """dist_to_boundary deve ser cota INFERIOR da distancia euclidiana real
    (senao o WoS interior salta para fora sem detectar = vies). Falsificador:
    nuvem densa de pontos de fronteira (grade Fibonacci, 200k) — a distancia
    a nuvem e' >= a distancia real, entao cota > distancia-a-nuvem denuncia
    violacao real (acima do erro de grade).

    HISTORICO: este teste PEGOU a 1a versao da cota (gap*cos(beta) global, sem
    teto) — ela falha num ponto profundo (cota 0.775 > d_real 0.767 perto da
    origem: a superficie mergulha mais perto em outra direcao). A cota atual
    (teto G0 + bola inscrita, ver graph_sphere.py) passa em profundo E raso."""
    dom = BumpRobinXY(radius=0.9, amp=0.15, c0=1.0, c1=0.5)
    m = 200_000
    i = np.arange(m, dtype=float)
    phi = np.pi * (3.0 - np.sqrt(5.0))          # grade Fibonacci na esfera
    z = 1.0 - 2.0 * (i + 0.5) / m
    r_xy = np.sqrt(1.0 - z * z)
    dirs = np.stack([r_xy * np.cos(phi * i), r_xy * np.sin(phi * i), z], axis=-1)
    cloud = dom.rho(dirs)[:, None] * dirs        # (m, 3) pontos de fronteira

    rng = np.random.default_rng(20260712)        # semente registrada
    u = rng.normal(size=(150, 3))                # profundos: raio uniforme
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    s = rng.uniform(0.0, 1.0, size=150) * dom.rho(u)
    u2 = rng.normal(size=(100, 3))               # rasos: gap <= 0.12 (regime
    u2 /= np.linalg.norm(u2, axis=-1, keepdims=True)   # da faixa do motor)
    s2 = dom.rho(u2) - rng.uniform(0.0, 0.12, size=100)
    xs = np.vstack([s[:, None] * u, s2[:, None] * u2])

    bound = dom.dist_to_boundary(xs)
    assert np.all(bound > 0.0)
    for x, b in zip(xs, bound):
        d_cloud = np.min(np.linalg.norm(cloud - x, axis=-1))
        assert d_cloud >= b, f"cota {b} > distancia real <= {d_cloud} em {x}"


def test_normal_e_gradiente_do_level_set():
    """outward_normal deve ser o gradiente unitario de F(x) = |x| - rho(x^)
    (level set do grafo). Checagem por diferenca finita central em pontos de
    fronteira variados (inclui polo e equador)."""
    dom = BumpRobinXY(radius=0.9, amp=0.15)

    def F(x):
        n = np.linalg.norm(x)
        return n - dom.rho(x / n)

    rng = np.random.default_rng(20260712)
    dirs = rng.normal(size=(20, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs = np.vstack([dirs, [[0, 0, 1.0]], [[1.0, 0, 0]]])
    h = 1e-6
    for d in dirs:
        p = dom.rho(d) * d
        g = np.array([(F(p + h * e) - F(p - h * e)) / (2 * h) for e in np.eye(3)])
        g /= np.linalg.norm(g)
        assert np.allclose(dom.outward_normal(p), g, atol=1e-5), (p, g)


def test_gate_c_variavel_na_esfera():
    """Verdade fechada com c VARIAVEL isolado da geometria: esfera r=0.9,
    u = x*y, c(p) = 1 + 0.5 (p^.z^)^2, f derivado analiticamente. Janela
    ciente-do-vies 0.015 (ver cabecalho); medido |erro| <= 0.0044 nas 3
    sementes (se ~0.0036)."""
    for seed in (20260712, 1, 2):
        dom = BumpRobinXY(radius=0.9, amp=0.0, c0=1.0, c1=0.5)
        res = solve_point_robin(X0, dom, np.random.default_rng(seed),
                                n_paths=10000, dx=0.02)
        assert res.frac_truncated < 0.05
        assert abs(res.estimate - TRUTH) < 0.015, (seed, res.estimate)


def test_gate_bump_verdade_fechada():
    """O gate do marco 5d: contorno NAO-esferico rho = 0.9(1 + 0.15 z^2) com
    c variavel, verdade fechada u = x*y. O solver segue a fronteira deformada
    (normal nao-radial, cota de distancia com declive, reflexao no grafo) e
    recupera u(X0) = 0.06. Janela ciente-do-vies 0.015 (rejeita sinal trocado
    e fator 2; ver cabecalho); medido |erro| <= 0.0045 nas 3 sementes
    (se ~0.0032). O vies O(eps) da faixa + O(tan^2 beta) do grafo ficam
    abaixo do ruido MC neste orcamento — este gate valida o MECANISMO do
    dominio, nao acurácia sub-%."""
    for seed in (20260712, 1, 2):
        dom = BumpRobinXY(radius=0.9, amp=0.15, c0=1.0, c1=0.5)
        res = solve_point_robin(X0, dom, np.random.default_rng(seed),
                                n_paths=15000, dx=0.02)
        assert res.frac_truncated < 0.05
        assert abs(res.estimate - TRUTH) < 0.015, (seed, res.estimate)
