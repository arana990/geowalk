"""
Testes do motor de reflexão normal + boundary local time.

Guardam o mecanismo do Passo 2:
  1. reprodutibilidade    -- mesma semente => resultado bit-a-bit identico;
  2. plumbing do estimador -- dado de Robin nulo => estimativa exatamente 0;
  3. sinal/normalizacao -- solucao constante u==K recuperada com variancia ~zero
     (fixa o sinal e a normalizacao do fator +e^{-cL}, forma coerciva);
  4. validacao de Zhou-Cai -- reproduz u = sin3x sin4y e^5z + 5 na esfera,
     dentro das barras de erro estatisticas.

Run com:  python -m pytest tests/ -v
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from geowalk.reflected import solve_point_robin, _solve_point_robin_scalar
from geowalk.sphere import RobinBall


class _XYBall(RobinBall):
    """u = x*y (harmonica). BC coerciva f = grad(u).n + c u = 2xy + xy = 3xy (c=1)."""
    @staticmethod
    def exact(x):
        x = np.asarray(x, dtype=float)
        return x[..., 0] * x[..., 1]
    @staticmethod
    def _grad_u(p):
        p = np.asarray(p, dtype=float)
        zero = np.zeros_like(p[..., 0])
        return np.stack([p[..., 1], p[..., 0], zero], axis=-1)


def test_batched_matches_scalar():
    """O motor em lote e o escalar-referencia (ordens de RNG diferentes)
    concordam dentro do erro de MC combinado -- a vetorizacao nao muda a
    matematica."""
    ball = _XYBall(robin_coefficient=1.0)
    x0 = np.array([0.3, 0.2, 0.1])
    kw = dict(n_paths=1500, dx=0.05, eps=0.05, max_steps=30000)
    rb = solve_point_robin(x0, ball, np.random.default_rng(0), **kw)
    rs = _solve_point_robin_scalar(x0, ball, np.random.default_rng(0), **kw)
    se = np.hypot(rb.std_error, rs.std_error)
    assert abs(rb.estimate - rs.estimate) < 4 * se, f"lote={rb.estimate} escalar={rs.estimate}"
    assert rb.frac_truncated < 0.1 and rs.frac_truncated < 0.1


def test_xy_analytic():
    """
    Gate analitico COM PODER: verdade fechada u(x0)=+0.06. O motor corrigido
    (coercivo, +sinal, fator 2) reproduz +0.06; o motor com bug dava -0.02
    (sinal trocado). Roda no regime CONVERGIDO (max_steps grande => o desconto
    e^{-cL} morre sozinho, frac_truncated ~ 0), senao o gate validaria um valor
    truncado em vez da escala real. A asercao prende SINAL (-0.02 falha por
    0.08) E ESCALA (um fator 2 daria ~0.09 ou ~0.036, falhando por 0.030/0.024).

    RECALIBRADO -- a versao anterior passava POR SORTE DA SEMENTE.
    Ela usava dx=eps=0.0025, n_paths=10000, semente 1, tolerancia 0.006. Medido
    em experiments/xy_gate_eps_dx.py: naquela configuracao o vies MEDIO e' +0.0089
    (+14.8%) com std_err 0.0048, e as sementes 1..5 dao |diff| = 0.0011, 0.0060,
    0.0107, 0.0157, 0.0109 -- so a semente 1 (e, na borda, a 2) passava. A nota de
    calibracao anterior alegava que "o residuo encolhe com dx como esperado do
    vies O(eps)": FALSO. A sequencia que a sustentava (0.0074 -> 0.0060 -> 0.00115)
    foi medida com n_paths diferente em cada ponto, entao os residuos nao eram
    comparaveis.

    O vies do estimador de faixa NAO cai com dx: ele e' funcao da razao dx/eps
    (draft.md Sec 4.5). Logo refinar dx aqui e' gastar tempo sem comprar exatidao.
    O orcamento vai para N, que compra precisao de verdade:
      dx=eps=0.01, n_paths=40000 -> vies +0.0084, desvio entre sementes 0.0017;
      6 sementes testadas, pior |diff| = 0.0113, todas dentro de 0.02.
    Janela 0.02 = ciente-do-vies: cobre vies + ruido com folga e AINDA rejeita
    sinal trocado (0.080) e fator 2 (0.030 e 0.024). Aperta-la exigiria um motor
    sem faixa-eps (walk-on-stars, Passo 3.6), nao um dx menor.
    """
    ball = _XYBall(robin_coefficient=1.0)
    x0 = np.array([0.3, 0.2, 0.1])
    res = solve_point_robin(x0, ball, np.random.default_rng(1),
                            n_paths=40000, dx=0.01, eps=0.01, max_steps=40000)
    assert res.frac_truncated < 0.1, f"truncado demais: {res.frac_truncated}"
    assert abs(res.estimate - 0.06) < 0.02, f"estimate={res.estimate}"


def test_error_bar_honesty():
    """
    I2 — a tese 'barra de erro nativa, o metodo se autovalida'. Sobre varias
    sementes, |erro| medio ~ std_err medio (razao em [0.4, 2.5]), como
    test_wos.py::test_std_error_predicts_actual_error. Denuncia vies
    determinístico que 1/sqrt(N) nao ve -- teria pego o bug de sinal no dia 1.
    """
    ball = _XYBall(robin_coefficient=1.0)
    x0 = np.array([0.3, 0.2, 0.1]); truth = 0.06
    actual, reported = [], []
    for seed in range(6):
        # regime CONVERGIDO (max_steps grande): senao o truncamento vira um vies
        # deterministico e o teste "de honestidade" mediria o proprio truncamento.
        res = solve_point_robin(x0, ball, np.random.default_rng(seed),
                                n_paths=3000, dx=0.03, eps=0.03, max_steps=40000)
        assert res.frac_truncated < 0.1
        actual.append(abs(res.estimate - truth)); reported.append(res.std_error)
    ratio = np.mean(actual) / np.mean(reported)
    assert 0.4 < ratio < 2.5, f"ratio erro/std_err = {ratio:.2f}"


def test_reproducibility():
    """Mesma semente deve dar resultado bit-identico. Inegociavel (invariante #4)."""
    ball = RobinBall()
    x0 = np.array([0.3, 0.2, 0.1])
    r1 = solve_point_robin(x0, ball, np.random.default_rng(7), n_paths=200, dx=0.05, max_steps=500)
    r2 = solve_point_robin(x0, ball, np.random.default_rng(7), n_paths=200, dx=0.05, max_steps=500)
    assert r1.estimate == r2.estimate
    assert np.array_equal(r1.contributions, r2.contributions)


def test_zero_datum_gives_zero_estimate():
    """
    Se o dado de Robin e' zero em toda a fronteira, a contribuicao acumulada
    e' exatamente 0 qualquer que seja o local time -- testa o plumbing do
    estimador (soma de +e^{-cL} f dL) isolando f.
    """
    class _ZeroRobinBall(RobinBall):
        def robin_f(self, p):
            return 0.0

    ball = _ZeroRobinBall()
    x0 = np.array([0.3, 0.2, 0.1])
    res = solve_point_robin(x0, ball, np.random.default_rng(1), n_paths=50, dx=0.1, max_steps=300)
    assert res.estimate == 0.0


def test_constant_solution_recovered():
    """
    Solucao constante u == K e' harmonica com du/dn = 0, logo o dado de Robin
    COERCIVO e' f = +c K em toda a fronteira. Pela identidade de normalizacao
    do estimador, pathwise:  +integral e^{-cL} f dL = c K integral e^{-cL} dL = K,
    pois integral_0^inf c e^{-cL} dL = 1. Isso fixa o SINAL e a NORMALIZACAO do
    fator e^{-cL} com variancia ~zero (cada caminho recupera K quase
    deterministicamente, ao contrario do teste de 4*std_error, que e' ruidoso).
    Se o expoente ou o sinal global estiverem errados, este teste quebra na hora.
    """
    class _ConstRobinBall(RobinBall):
        K = 7.0
        def robin_f(self, p):
            return +self.robin_coefficient * self.K

    ball = _ConstRobinBall(robin_coefficient=1.0)
    x0 = np.array([0.3, 0.2, 0.1])
    res = solve_point_robin(x0, ball, np.random.default_rng(0),
                            n_paths=200, dx=0.05, max_steps=2000)
    # Tolerancia ABSOLUTA (nao 4*std_error): a variancia e' ~0, o residuo e' o
    # vies de truncamento 1 - e^{-c L_max}, pequeno mas nao estocastico.
    assert abs(res.estimate - _ConstRobinBall.K) < 0.05


def test_reproduces_zhou_cai_solution_within_error_bars():
    """
    Validacao central do Passo 2: o motor refletido reproduz a solucao fechada
    de Zhou-Cai num ponto interior, dentro de 4 erros-padrao.

    ATENCAO (calibracao): dx/eps/max_steps/n_paths abaixo sao pontos de partida.
    O vies de discretizacao (dx finito) e' sistematico; escolha n_paths de modo
    que esse vies fique DENTRO da barra de erro (mesma filosofia de test_wos:
    nao super-resolver N alem do piso de vies). Se, apos calibrar, a estimativa
    nao cair dentro de k*std_error, isso e' um ACHADO do Passo 2 (ver nota de
    sinal/convergencia do fator e^{cL} no spec) -- registre-o e ajuste o sinal
    do desconto conforme a forma bem-posta antes de fechar a task.
    """
    ball = RobinBall(robin_coefficient=1.0)
    x0 = np.array([0.3, 0.2, 0.1])
    exact = RobinBall.exact(x0)
    # eps=dx (faixa fina = largura da normalizacao): reduz o vies O(eps) do
    # estimador de local time no dx grosso tratavel aqui. Com eps=3*dx (razao do
    # artigo) o vies so encolhe no dx minusculo do artigo (5e-4); a eps=dx a
    # estimativa ja cai a ~1.5% da verdade. A faixa e a normalizacao continuam
    # casadas (limiar `r<=eps`, tau ~1/eps) -- so escolhemos a faixa mais fina.
    res = solve_point_robin(x0, ball, np.random.default_rng(2024),
                            n_paths=1000, dx=0.03, eps=0.03, max_steps=4000)
    assert abs(res.estimate - exact) < 4 * res.std_error


def test_default_eps_e_dx_sobre_rho_cal():
    from geowalk.reflected import solve_point_robin, _RHO_CAL
    from geowalk.sphere import RobinBallXY
    import numpy as np
    assert _RHO_CAL == 0.62
    dom = RobinBallXY(robin_coefficient=1.0)
    x0 = np.array([0.3, 0.2, 0.1]); dx = 0.02
    a = solve_point_robin(x0, dom, np.random.default_rng(0), n_paths=200, dx=dx)                  # eps=None
    b = solve_point_robin(x0, dom, np.random.default_rng(0), n_paths=200, dx=dx, eps=dx/_RHO_CAL)
    assert a.estimate == b.estimate    # o default e' dx/_RHO_CAL (bit a bit)


def test_robin_ball_xyz_grau3():
    # gate de grau 3 (fechamento da margem): harmonica u=xyz, verdade + harmonicidade
    from geowalk.sphere import RobinBallXYZ
    b = RobinBallXYZ(robin_coefficient=1.0)
    x0 = np.array([0.3, 0.2, 0.1])
    assert b.exact(x0) == np.float64(0.006)
    # harmonicidade por diferenca finita (laplaciano ~ 0)
    h = 1e-4
    lap = sum((b.exact(x0 + e) + b.exact(x0 - e) - 2 * b.exact(x0)) / h**2
              for e in (np.array([h, 0, 0]), np.array([0, h, 0]), np.array([0, 0, h])))
    assert abs(lap) < 1e-3
    # robin_f = grad(u).n + c u; grad(xyz)=(yz,xz,xy)
    p = np.array([[0.6, 0.8, 0.0]])
    n = b.outward_normal(p)
    grad = np.stack([p[..., 1]*p[..., 2], p[..., 0]*p[..., 2], p[..., 0]*p[..., 1]], axis=-1)
    expected = np.sum(grad * n, axis=-1) + 1.0 * b.exact(p)
    assert np.allclose(b.robin_f(p), expected)
