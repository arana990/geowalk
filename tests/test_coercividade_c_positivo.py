"""O `c` da forma coerciva `du/dn + c u = f` tem de ser > 0, e os motores RECUSAM o resto.

Ate 2026-09-16 a hipotese vivia so no cabecalho de reflected.py; `c = 0` (Neumann interior,
nao-unico) e `c < 0` (Steklov, mal-posto) passavam e devolviam um numero plausivel.
"""
import numpy as np
import pytest

from geowalk.reflected import solve_point_robin, _solve_point_robin_scalar
from geowalk.sphere import RobinBall
from geowalk.wos_stars import solve_point_robin_exact, solve_point_robin_exact_batched


@pytest.mark.parametrize("c", [0.0, -1.0])
@pytest.mark.parametrize("motor", [solve_point_robin, _solve_point_robin_scalar,
                                   solve_point_robin_exact, solve_point_robin_exact_batched])
def test_c_nao_positivo_e_RECUSADO(c, motor):
    dom = RobinBall(robin_coefficient=c)
    with pytest.raises(AssertionError, match="deve ser > 0"):
        motor(np.zeros(3), dom, np.random.default_rng(0), n_paths=4)


def test_c_positivo_passa():
    dom = RobinBall(robin_coefficient=1.0)
    r = solve_point_robin_exact(np.zeros(3), dom, np.random.default_rng(0), n_paths=8)
    assert np.isfinite(r.estimate)
