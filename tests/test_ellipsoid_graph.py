"""
Testes do grafo-imagem-de-Kelvin do elipsoide (Passo 5d, geometria pura).

Guardam:
  1. achatamento 0 reduz a geometria de bola BIT a BIT (regressao — o grafo
     ES' a esfera de raio R, mesma ordem de operacoes float que RobinBallXY);
  2. a cota de distancia do grafo elipsoidal e' de fato INFERIOR (falsificador
     por nuvem densa de fronteira, mesmo padrao de test_graph_sphere.py).

O gate 2 usa um achatamento EXAGERADO (f=0.1, muito acima da Terra ~1/298)
para estressar a cota de declive; na Terra o declive e' ~e^2/2 ~ 0.003 e a
cota fica quase exata (falsificador fraco). Semente 20260712.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from geowalk.ellipsoid_graph import EllipsoidGraph
from geowalk.reflected import solve_point_robin
from geowalk.sphere import RobinBallXY

X0 = np.array([0.3, 0.2, 0.1])


def test_achatamento_zero_reduz_a_esfera():
    """f=0: r_ell=R => rho*=R => o grafo E' a bola de raio R; reflexao normal.
    As primitivas herdadas de GraphOverSphere com rho=R constante e declive 0
    reproduzem RobinBallXY bit a bit (mesma semente)."""
    R = 0.9
    dom = EllipsoidGraph(flattening=0.0, R=R, robin_coefficient=1.0)
    ball = RobinBallXY(radius=R, robin_coefficient=1.0)
    a = solve_point_robin(X0, dom, np.random.default_rng(3), n_paths=2000, dx=0.03)
    b = solve_point_robin(X0, ball, np.random.default_rng(3), n_paths=2000, dx=0.03)
    assert abs(a.estimate - b.estimate) < 1e-12, (a.estimate, b.estimate)
    assert a.frac_truncated == b.frac_truncated


def test_cota_de_distancia_e_inferior():
    """dist_to_boundary deve ser cota INFERIOR da distancia euclidiana real
    (senao o WoS interior salta para fora sem detectar = vies). Falsificador:
    nuvem densa de pontos de fronteira (grade Fibonacci, 200k) — a distancia
    a nuvem e' >= a distancia real, entao cota > distancia-a-nuvem denuncia
    violacao real. Testado em pontos PROFUNDOS (raio uniforme) E RASOS
    (gap pequeno), o regime onde a cota plana global falharia."""
    dom = EllipsoidGraph(flattening=0.1, R=0.9, robin_coefficient=1.0)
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
    u2 = rng.normal(size=(100, 3))               # rasos: gap <= 0.12
    u2 /= np.linalg.norm(u2, axis=-1, keepdims=True)
    s2 = dom.rho(u2) - rng.uniform(0.0, 0.12, size=100)
    xs = np.vstack([s[:, None] * u, s2[:, None] * u2])

    bound = dom.dist_to_boundary(xs)
    assert np.all(bound > 0.0)
    for x, b in zip(xs, bound):
        d_cloud = np.min(np.linalg.norm(cloud - x, axis=-1))
        assert d_cloud >= b, f"cota {b} > distancia real <= {d_cloud} em {x}"
