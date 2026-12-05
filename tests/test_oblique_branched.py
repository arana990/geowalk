"""
Testes do estimador oblíquo RAMIFICADO (Passo 3.7, rota 7.3a) — feasibility.

Guardam três fatos MEDIDOS (§0.3: número sem teste versionado não existe):
  G1  θ=0 recupera o motor normal (wos_stars), verdade 0.06.
  G2  o termo tangencial diferenciado (K_τ, densidade q∝1/r, pesos) reproduz a
      verdade fechada 0.06 quando a diferença usa u EXATO — valida a MECÂNICA
      espacial sem a recursão (re-versiona o check.py efêmero da nota).
  G3  a recursão (diferença por sub-caminhadas) é SUPERCRÍTICA: o custo da árvore
      EXPLODE com a profundidade. É o veredito negativo do estudo, travado como
      teste para não silenciar.
"""
import numpy as np
import pytest

from geowalk.oblique_branched import (
    solve_point_oblique_branched, ObliqueBallXY)
from geowalk.sphere import RobinBallXY
from geowalk.wos_stars import solve_point_robin_exact

X0 = np.array([0.3, 0.2, 0.1])
TRUTH = 0.06


def test_g1_theta0_recupera_wos_stars():
    """θ=0: o termo tangencial some; deve casar o motor normal e a verdade 0.06."""
    dom = ObliqueBallXY(theta=0.0, robin_coefficient=1.0)
    res = solve_point_oblique_branched(X0, dom, np.random.default_rng(1),
                                       n_paths=4000, eps=0.05, max_steps=4000,
                                       exact_diff=True)
    ref = solve_point_robin_exact(X0, RobinBallXY(robin_coefficient=1.0),
                                  np.random.default_rng(1), n_paths=4000, eps=0.05)
    assert res.mean_nodes_per_path == 1.0                 # sem ramificação
    assert abs(res.estimate - TRUTH) < 4 * res.std_error
    assert abs(res.estimate - ref.estimate) < 4 * (res.std_error + ref.std_error)


@pytest.mark.parametrize("theta_deg", [30, 60])
def test_g2_termo_tangencial_diferenciado_bate_verdade(theta_deg):
    """Diferença com u EXATO: o estimador FULL reproduz 0.06 (valida K_τ+pesos),
    em 3 sementes. Sem recursão (exact_diff), custo=1 nó/caminho."""
    dom = ObliqueBallXY(theta=np.deg2rad(theta_deg), robin_coefficient=1.0)
    for seed in (1, 2, 3):
        res = solve_point_oblique_branched(X0, dom, np.random.default_rng(seed),
                                           n_paths=4000, eps=0.05, max_steps=4000,
                                           exact_diff=True)
        assert res.mean_nodes_per_path == 1.0
        assert abs(res.estimate - TRUTH) < 0.04, \
            f"theta={theta_deg} seed={seed}: {res.estimate}"


def test_g3_recursao_e_supercritica():
    """VEREDITO NEGATIVO travado: o custo da árvore (nós/caminho) cresce
    super-linearmente com a profundidade — supercrítico, não converge."""
    dom = ObliqueBallXY(theta=np.deg2rad(45), robin_coefficient=np.cos(np.deg2rad(45)))
    nodes = {}
    for D in (1, 2, 3):
        res = solve_point_oblique_branched(X0, dom, np.random.default_rng(7),
                                           n_paths=150, eps=0.05, max_steps=2000,
                                           max_depth=D, exact_diff=False)
        nodes[D] = res.mean_nodes_per_path
    # crescimento multiplicativo (medido ~×7-10/nível): trava >×3 por nível.
    assert nodes[2] / nodes[1] > 3.0, nodes
    assert nodes[3] / nodes[2] > 3.0, nodes
