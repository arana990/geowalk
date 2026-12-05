import numpy as np
import pytest
from geowalk.wos_stars import (
    _ray_unit_sphere_t, _star_radius, _sample_cap_point, _sample_unit_vector,
    solve_point_robin_exact, solve_point_robin_exact_batched, WoStarsResult)
from geowalk.sphere import RobinBallXY, RobinBall


def test_ray_hits_unit_sphere():
    x = np.array([0.3, 0.2, 0.1])
    for _ in range(20):
        v = _sample_unit_vector(np.random.default_rng(_))
        t = _ray_unit_sphere_t(x, v)
        hit = x + t * v
        assert t > 0
        assert abs(np.linalg.norm(hit) - 1.0) < 1e-12   # cai na esfera unitaria


def test_star_radius_clamp_free_regime():
    # c<=1/2: raio livre (2.0), sempre alcanca a fronteira (>d) para todo interior
    for a in [0.0, 0.3, 0.9, 0.999]:
        assert _star_radius(a, 0.5, 1e-3) == 2.0
        assert _star_radius(a, 0.5, 1e-3) > (1.0 - a)
    # c>1/2: raio finito, > d no interior (nao estola), -> eps na fronteira
    for a in [0.0, 0.3, 0.9]:
        R = _star_radius(a, 1.0, 1e-3)
        assert R > (1.0 - a)
    assert _star_radius(1.0, 1.0, 1e-3) == pytest.approx(1e-3)   # a=1 -> eps


def test_cap_sample_on_sphere_within_radius():
    x = np.array([0.3, 0.2, 0.1]); R = 2.0
    rng = np.random.default_rng(0)
    for _ in range(200):
        z, Lam = _sample_cap_point(x, R, rng)
        assert abs(np.linalg.norm(z) - 1.0) < 1e-12      # na esfera
        assert np.linalg.norm(z - x) <= R + 1e-12        # dentro da bola B(x,R)
        assert Lam > 0


def test_cap_deterministic_factor_matches_closed_form():
    # Lam = (1/2a)[(r_max-d) - (r_max^2-d^2)/(2R)], r_max=min(R,1+a), d=1-a
    x = np.array([0.5, 0.0, 0.0]); R = 2.0
    a = 0.5; d = 0.5; r_max = min(R, 1.0 + a)
    expected = (1.0/(2*a)) * ((r_max - d) - (r_max**2 - d**2)/(2*R))
    _, Lam = _sample_cap_point(x, R, np.random.default_rng(0))
    assert Lam == pytest.approx(expected, rel=1e-12)     # fator e' deterministico


def test_empty_cap_returns_none():
    # R < d: a bola nao alcanca a fronteira -> calota vazia
    x = np.array([0.0, 0.0, 0.0]); R = 0.5   # d=1.0 > R
    z, Lam = _sample_cap_point(x, R, np.random.default_rng(0))
    assert z is None and Lam == 0.0


def test_robin_ball_xy_truth():
    assert RobinBallXY().exact(np.array([0.3, 0.2, 0.1])) == pytest.approx(0.06)


class _ConstRobinBall:
    """Domínio trivial u≡k (harmônica constante) ⇒ f = c·k. O estimador deve
    retornar k exatamente (pega erro de escala/sinal), como a prova constante
    que blindou o motor refletido."""
    def __init__(self, k, c):
        self.k = float(k); self.robin_coefficient = float(c)
    def robin_f(self, p):
        p = np.asarray(p, float)
        return np.full(p.shape[:-1], self.robin_coefficient * self.k) if p.ndim > 1 \
            else self.robin_coefficient * self.k


def test_constant_solution_exact():
    # u≡2, c=0.5 ⇒ estimador retorna 2 dentro da barra (sinal+escala corretos)
    dom = _ConstRobinBall(k=2.0, c=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    res = solve_point_robin_exact(x0, dom, np.random.default_rng(0), n_paths=4000)
    assert abs(res.estimate - 2.0) < 4 * res.std_error


def test_gate_xy_coercive_c_half():
    # gate harmônico u=xy em c=1/2 (regime clamp-free): reproduz +0.06 na barra.
    # ISTO confirma o sinal h=-f (trocado -> -0.06, falha enorme).
    dom = RobinBallXY(robin_coefficient=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    res = solve_point_robin_exact(x0, dom, np.random.default_rng(1), n_paths=20000)
    assert abs(res.estimate - 0.06) < 4 * res.std_error


def test_reproducible_bit_identical():
    dom = RobinBallXY(robin_coefficient=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    a = solve_point_robin_exact(x0, dom, np.random.default_rng(7), n_paths=500)
    b = solve_point_robin_exact(x0, dom, np.random.default_rng(7), n_paths=500)
    assert np.array_equal(a.contributions, b.contributions)   # mesma semente ⇒ idêntico
    assert a.estimate == b.estimate


def test_frac_truncated_is_small():
    # roleta russa (c>0) termina geometricamente ⇒ quase nada bate em max_steps
    dom = RobinBallXY(robin_coefficient=0.5)
    res = solve_point_robin_exact(np.array([0.3, 0.2, 0.1]), dom,
                                  np.random.default_rng(3), n_paths=2000)
    assert res.frac_truncated < 0.01


def test_batched_reproducible():
    # mesma semente ⇒ resultado idêntico (invariante 4 do §2 do CLAUDE.md)
    dom = RobinBallXY(robin_coefficient=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    a = solve_point_robin_exact_batched(x0, dom, np.random.default_rng(7), n_paths=500)
    b = solve_point_robin_exact_batched(x0, dom, np.random.default_rng(7), n_paths=500)
    assert np.array_equal(a.contributions, b.contributions)
    assert a.estimate == b.estimate


def test_batched_xy_closed_truth():
    # verdade fechada u=xy=0.06 em c=1/2 (regime clamp-free, viés zero): o batched
    # não pode introduzir viés próprio — bate a verdade na barra, em várias sementes.
    dom = RobinBallXY(robin_coefficient=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    for s in (1, 2, 3):
        res = solve_point_robin_exact_batched(x0, dom, np.random.default_rng(s),
                                              n_paths=20000)
        assert abs(res.estimate - 0.06) < 4 * res.std_error, f"semente {s}"


def test_batched_bate_o_escalar():
    """CRUZAMENTO: batched e escalar são dois estimadores do MESMO valor. Concordam
    dentro do erro combinado, em várias sementes e nos DOIS regimes — c=1/2 e c=1
    (este o do fase_a, radius=1 ⇒ c=1/R=1). Prova que a vetorização é FIEL, não só
    reprodutível: qualquer viés de vetorização (escala, fator, ordem) apareceria como
    desacordo além da barra."""
    x0 = np.array([0.3, -0.2, 0.1])
    for c in (0.5, 1.0):
        dom = RobinBallXY(robin_coefficient=c)
        for s in (10, 11, 12):
            rs = solve_point_robin_exact(x0, dom, np.random.default_rng(s), n_paths=20000)
            rb = solve_point_robin_exact_batched(x0, dom, np.random.default_rng(s),
                                                 n_paths=20000)
            tol = 4 * np.sqrt(rs.std_error ** 2 + rb.std_error ** 2)
            assert abs(rb.estimate - rs.estimate) < tol, f"c={c} semente={s}"


def test_batched_bate_o_escalar_datum_rugoso():
    """CRUZAMENTO num datum RUGOSO / alta-variancia: u = sin(3x)sin(4y)e^{5z}+5
    (Zhou-Cai), em c=1/2 (regime clamp-free, sem vies -- so variancia). O gate
    anterior so cobria u=xy (suave, baixa variancia); aqui as duas rodadas ESPALHAM
    muito, que e' justo o regime onde um vies de vetorizacao poderia se esconder (a
    licao do estudo de ruido do mapmag: a 3 sementes batched e escalar pareciam
    divergir, a 30 convergiam). Testa a diferenca MEDIA sobre 6 sementes contra zero:
    um vies sistematico do batched apareceria como media != 0 alem da barra; o
    espalhamento por-semente e' absorvido pela media (nao flaka)."""
    dom = RobinBall(robin_coefficient=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    difs, vars_ = [], []
    for s in range(1, 7):                                   # 6 sementes
        rs = solve_point_robin_exact(x0, dom, np.random.default_rng(s), n_paths=20000)
        rb = solve_point_robin_exact_batched(x0, dom, np.random.default_rng(s), n_paths=20000)
        difs.append(rb.estimate - rs.estimate)
        vars_.append(rs.std_error ** 2 + rb.std_error ** 2)
    difs = np.array(difs)
    se_media = np.sqrt(np.mean(vars_) / len(difs))          # erro da diferenca MEDIA
    assert abs(difs.mean()) < 4 * se_media, (
        f"vies sistematico batched-escalar no datum rugoso: "
        f"media {difs.mean():+.4f} vs 4*se {4*se_media:.4f}")


def test_batched_preserva_tipo_e_frac_truncated():
    # tipo float puro (contrato WoStarsResult) e roleta termina (frac_truncated~0)
    res = solve_point_robin_exact_batched(np.array([0.3, 0.2, 0.1]),
                                          RobinBallXY(robin_coefficient=0.5),
                                          np.random.default_rng(3), n_paths=2000)
    assert type(res.estimate) is float and type(res.std_error) is float
    assert res.contributions.ndim == 1 and res.frac_truncated < 0.01


class _VectorRobinBall(RobinBallXY):
    """Bola de Robin cujo dado de contorno devolve um VETOR: [f(z), 3*f(z)+1].

    Duas colunas com relacao ANALITICA conhecida: como o estimador e' linear no dado,
    u_2 = 3*u_1 + 1*u(f=1) -- mas o teste nao precisa disso: compara cada coluna
    contra a rodada ESCALAR do mesmo campo, que e' o gate decisivo.
    """

    def robin_f(self, z):
        base = super().robin_f(z)
        return np.array([float(base), 3.0 * float(base) + 1.0])


class _ScalarSecond(RobinBallXY):
    """A SEGUNDA coluna de _VectorRobinBall, como campo escalar."""

    def robin_f(self, z):
        return 3.0 * float(super().robin_f(z)) + 1.0


def test_vetorial_reproduz_escalar_bit_a_bit():
    """GATE DECISIVO da vetorizacao (K PVCs numa caminhada).

    A caminhada nao depende do dado (R, sorteios e roleta dependem so da geometria e
    de c), logo cada coluna do estimador vetorial DEVE reproduzir a rodada escalar do
    mesmo campo bit a bit -- nao "dentro da tolerancia": IDENTICA. Se este teste
    passa, a vetorizacao esta provada correta, nao amostrada.
    """
    x0 = np.array([0.3, -0.2, 0.1])
    kw = dict(n_paths=400, eps=1e-3)
    vec = solve_point_robin_exact(x0, _VectorRobinBall(robin_coefficient=0.5),
                                  np.random.default_rng(4242), **kw)
    s1 = solve_point_robin_exact(x0, RobinBallXY(robin_coefficient=0.5),
                                 np.random.default_rng(4242), **kw)
    s2 = solve_point_robin_exact(x0, _ScalarSecond(robin_coefficient=0.5),
                                 np.random.default_rng(4242), **kw)

    assert vec.contributions.shape == (400, 2)
    # O GATE: as contribuicoes POR TRAJETORIA sao IDENTICAS. Isto prova o que importa
    # -- mesmas trajetorias, mesmos pontos z, mesmo dado avaliado. Nao ha tolerancia.
    assert np.array_equal(vec.contributions[:, 0], s1.contributions), "coluna 0"
    assert np.array_equal(vec.contributions[:, 1], s2.contributions), "coluna 1"
    # Ja a MEDIA nao e' bit-a-bit, e nao deve ser exigida assim: numpy soma em pares,
    # e a ordem de soma sobre um (n,2) difere da de um (n,) -- ponto flutuante nao e'
    # associativo. A discrepancia e' de 1 ulp (~1e-16 relativo), ordens abaixo de
    # qualquer barra de MC. Exigir igualdade exata aqui seria testar o numpy, nao o
    # estimador.
    assert vec.estimate[0] == pytest.approx(s1.estimate, rel=1e-12)
    assert vec.estimate[1] == pytest.approx(s2.estimate, rel=1e-12)
    assert vec.std_error[0] == pytest.approx(s1.std_error, rel=1e-12)


def test_escalar_preserva_tipo_float():
    """O caminho escalar nao pode virar np.float64/array: consumidores (solver.py,
    exterior.py) e o contrato WoStarsResult esperam float puro."""
    res = solve_point_robin_exact(np.array([0.2, 0.1, 0.0]),
                                  RobinBallXY(robin_coefficient=0.5),
                                  np.random.default_rng(1), n_paths=200)
    assert type(res.estimate) is float and type(res.std_error) is float
    assert res.contributions.ndim == 1


class _PerturbedRobinBall(RobinBallXY):
    """Colunas [f, 1.05*f]: dois campos VIZINHOS, como dois n_eff vizinhos."""

    def robin_f(self, z):
        base = float(super().robin_f(z))
        return np.array([base, 1.05 * base])


def test_barra_pareada_cancela_o_ruido_comum():
    """O produto cientifico da vetorizacao: para campos VIZINHOS (o caso de uma
    varredura de parametro), a barra da DIFERENCA e' muito menor que as individuais,
    porque o ruido das trajetorias e' COMUM e cancela. E' o que permite afirmar 'as
    duas configuracoes dao o mesmo resultado' em vez de so 'nao consigo ver
    diferenca' -- um resultado nulo com poder, nao um sem.

    Com colunas [f, 1.05f] a previsao e' EXATA por linearidade: a diferenca pareada
    e' 0.05*coluna0, logo se_pareada = 0.05*se_individual. Medir isso confirma que o
    pareamento e' perfeito (nenhum ruido residual de trajetorias divergentes).
    """
    x0 = np.array([0.3, -0.2, 0.1])
    vec = solve_point_robin_exact(x0, _PerturbedRobinBall(robin_coefficient=0.5),
                                  np.random.default_rng(7), n_paths=2000)
    c = vec.contributions
    n = c.shape[0]
    se_pareada = (c[:, 1] - c[:, 0]).std(ddof=1) / np.sqrt(n)
    se_individual = c[:, 0].std(ddof=1) / np.sqrt(n)
    # pareamento perfeito => a razao e' exatamente o 5% da perturbacao
    assert se_pareada / se_individual == pytest.approx(0.05, rel=1e-9)
    assert se_pareada < 0.06 * se_individual        # ~17x menor que a individual
