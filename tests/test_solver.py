"""
Testes da interface abstrata PVCSolver (Passo 4): o contrato Estimate/solve, os
adaptadores finos sobre os motores brownianos, e o validador multi-ponto.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from geowalk.solver import (
    Estimate, BrownianDirichlet, BrownianRobin,
    KelvinExteriorDirichlet, validate_against_truth)
from geowalk.sphere import UnitBall, RobinBall
from geowalk.exterior import _MonopoleInterior
from geowalk.wos import solve_point


def test_brownian_dirichlet_matches_engine_and_shape():
    """Adaptador Dirichlet: M=1 casa bit-a-bit com solve_point; lote da' (M,)."""
    ball = UnitBall(radius=1.0)
    solver = BrownianDirichlet(ball, n_paths=2000)
    x0 = np.array([0.3, 0.4, 0.1])
    est = solver.solve(x0, np.random.default_rng(1))
    ref = solve_point(x0, ball, np.random.default_rng(1), n_paths=2000)
    assert est.values.shape == (1,) and est.std_errors.shape == (1,)
    assert est.values[0] == ref.estimate                 # bit-a-bit (mesma semente)
    assert est.n_evaluations == 2000
    # lote de 3 pontos
    pts = np.array([[0.3, 0.4, 0.1], [0.2, -0.3, 0.25], [0.0, 0.0, 0.0]])
    est3 = solver.solve(pts, np.random.default_rng(1))
    assert est3.values.shape == (3,) and est3.n_evaluations == 6000


def test_validate_against_truth_dirichlet():
    """Validador multi-ponto contra a verdade fechada (UnitBall: T=xy)."""
    ball = UnitBall(radius=1.0)
    solver = BrownianDirichlet(ball, n_paths=20000)
    pts = np.array([[0.3, 0.4, 0.1], [0.2, -0.3, 0.25]])
    truths = np.array([UnitBall.exact(p) for p in pts])
    rep = validate_against_truth(solver, pts, truths, np.random.default_rng(7), k=4)
    assert rep["ok"].all()                               # dentro de 4*std_error, por ponto
    assert abs(rep["bias"]) < 0.05 and rep["rms"] < 0.05


def test_estimate_none_std_error_uses_tol_abs():
    """Metodo sem barra nativa (std_errors=None): validador exige tol_abs."""
    class _FakeExact:                                    # solver deterministico ficticio
        def solve(self, points, rng):
            pts = np.atleast_2d(np.asarray(points, dtype=float))
            vals = np.array([float(p[0] * p[1]) for p in pts])  # 'resolve' T=xy exato
            return Estimate(vals, None, n_evaluations=0, info={})
    pts = np.array([[0.3, 0.4, 0.1]])
    truths = np.array([0.12])
    rep = validate_against_truth(_FakeExact(), pts, truths, np.random.default_rng(0), tol_abs=1e-9)
    assert rep["ok"].all()
    # sem tol_abs, um metodo sem barra nativa nao pode ser validado -> erro.
    import pytest
    with pytest.raises(ValueError):
        validate_against_truth(_FakeExact(), pts, truths, np.random.default_rng(0))


def test_brownian_robin_info_carries_frac_truncated():
    """Adaptador Robin: Estimate.info carrega frac_truncated (diagnostico de vies)."""
    solver = BrownianRobin(RobinBall(robin_coefficient=1.0), n_paths=1000, dx=0.05, max_steps=500)
    est = solver.solve(np.array([0.3, 0.2, 0.1]), np.random.default_rng(2))
    assert est.values.shape == (1,)
    assert "frac_truncated_max" in est.info


def test_kelvin_exterior_dirichlet_adapter():
    """Adaptador Kelvin exterior: reproduz o monopolo (exato) via a interface."""
    R = 2.0
    solver = KelvinExteriorDirichlet(_MonopoleInterior(radius=R), radius=R, n_paths=500)
    x0 = np.array([3.0, -1.0, 2.0])
    est = solver.solve(x0, np.random.default_rng(0))
    assert np.isclose(est.values[0], 1.0 / np.linalg.norm(x0), atol=1e-12)
    assert est.std_errors[0] == 0.0


def test_reproducibility():
    solver = BrownianDirichlet(UnitBall(), n_paths=1000)
    pts = np.array([[0.3, 0.4, 0.1], [0.1, 0.2, 0.3]])
    e1 = solver.solve(pts, np.random.default_rng(5))
    e2 = solver.solve(pts, np.random.default_rng(5))
    assert np.array_equal(e1.values, e2.values)


def test_wos_stars_robin_matches_engine_and_shape():
    """Adaptador walk-on-stars: M=1 casa bit-a-bit com solve_point_robin_exact; lote da' (M,)."""
    from geowalk.solver import WoStarsRobin
    from geowalk.wos_stars import solve_point_robin_exact
    from geowalk.sphere import RobinBallXY
    dom = RobinBallXY(robin_coefficient=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    solver = WoStarsRobin(dom, n_paths=800)
    est = solver.solve(x0, np.random.default_rng(11))
    ref = solve_point_robin_exact(x0, dom, np.random.default_rng(11), n_paths=800)
    assert est.values.shape == (1,)
    assert est.values[0] == ref.estimate          # bit-identico: adaptador nao perturba
    assert est.std_errors[0] == ref.std_error
    assert "frac_truncated_max" in est.info
    assert est.n_evaluations == 800


from geowalk.solver import KelvinExteriorNeumannExactGraph
from geowalk.exterior import (KelvinNormalNeumannExactGraph,
                              _DipoleGraphNeumannInterior)
from geowalk.wos_stars_graph import (solve_point_robin_inscribed,
                                     solve_point_robin_inscribed_batched)


def _dominio_elipsoidal():
    return _DipoleGraphNeumannInterior(flattening=0.1, R=1.0, d=(1.0, 0.0, 0.0))


def test_adaptador_de_grafo_roteia_para_o_motor_em_lote():
    """`motor=` alcanca o motor em LOTE e devolve o MESMO da chamada direta.

    Sem este parametro o consumidor fica preso ao motor ESCALAR do default, que
    e' ~5,5x mais lento (medido 2026-08-08 num marco a raio 1,0003: 7,2 s contra
    1,3 s por 500 caminhos) -- e alcancar o lote exigiria duplicar o laco deste
    adaptador do lado do consumidor.
    """
    dom = _dominio_elipsoidal()
    x0 = np.array([[1.4, 0.2, 0.3]])
    est = KelvinExteriorNeumannExactGraph(
        dom, radius=1.0, n_paths=300, max_steps=5000,
        motor=solve_point_robin_inscribed_batched).solve(x0, np.random.default_rng(7))
    ref = KelvinNormalNeumannExactGraph(dom, radius=1.0).solve(
        x0[0], np.random.default_rng(7), n_paths=300, max_steps=5000,
        motor=solve_point_robin_inscribed_batched, eps=1e-3)
    assert est.values[0] == ref.estimate                 # bit-a-bit, mesma semente
    assert est.info["contributions"].shape == (1, 300)


def test_adaptador_de_grafo_sem_motor_segue_no_escalar():
    """Regressao: omitir `motor` preserva o comportamento de hoje bit a bit.

    Tambem e' a mordida da escolha do nome do parametro: o escalar so aceita
    `eps_abs` e o lote so aceita `eps`, entao mandar o nome errado levanta
    TypeError em vez de passar calado.
    """
    dom = _dominio_elipsoidal()
    x0 = np.array([[1.4, 0.2, 0.3]])
    est = KelvinExteriorNeumannExactGraph(
        dom, radius=1.0, n_paths=300, max_steps=5000).solve(x0, np.random.default_rng(7))
    ref = KelvinNormalNeumannExactGraph(dom, radius=1.0).solve(
        x0[0], np.random.default_rng(7), n_paths=300, max_steps=5000,
        motor=solve_point_robin_inscribed, eps_abs=1e-3)
    assert est.values[0] == ref.estimate
