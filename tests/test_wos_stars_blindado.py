"""Portões do Robin BLINDADO — `solve_point_robin_exact(..., blindagem=σ)`.

Resolve `Δu − σ·u = 0` com `∂u/∂n + c·u = f` na bola: a equação do RESOLVENTE, que
é o que uma transformada de Laplace no tempo produz (`σ = s`; `σ = s^α` no caso
subdifusivo).

⚠️⚠️ **NÃO é construção nossa.** É a transcrição do Apêndice A.2 de `Walk on Stars`
(Sawhney, Miller, Gkioulekas & Crane, ACM TOG 42(4), 2023) — Eqs. (30)–(42) —, e o
`Walkin' Robin` (Miller, Sawhney, Crane & Gkioulekas, ACM TOG 43(4):41, 2024), p.
41:5, declara que a equação integral de fronteira *«extends directly to the screened
Poisson equation […] the only modification […] is to replace the Green's function and
Poisson kernel with their screened counterparts»*. ⇒ **o que estes portões conferem é
a nossa TRANSCRIÇÃO**, não uma descoberta.

⚠️ A sonda `docs/experiments/robin_blindado_sonda.py` e os portões dela ficam onde
estão, como registo: ela errava por usar `Q` em `r = R` em toda perna, e foi esse
diagnóstico que levou ao apêndice certo.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from geowalk.wos_stars import (_g_blindado, _q_blindado, _star_radius,
                               solve_point_robin_exact)

from docs.experiments.robin_blindado_sonda import u_fechada  # noqa: E402

X0 = np.array([0.3, 0.2, 0.1])
R0 = float(np.linalg.norm(X0))


class _ConstRobinBlindada:
    """`∂u/∂n + c·u = f` com `f` CONSTANTE — o dado para o qual há verdade fechada."""

    def __init__(self, c: float, f: float = 1.0):
        self.robin_coefficient = float(c)
        self.f = float(f)

    def robin_f(self, p):
        p = np.asarray(p, float)
        return np.full(p.shape[:-1], self.f) if p.ndim > 1 else self.f


def test_blindagem_zero_e_BIT_A_BIT_o_motor_de_hoje():
    """MORDE: `blindagem = 0` não pode mover um bit, nem consumir um sorteio a mais.

    ⚠️⚠️ **É o portão mais importante deste ficheiro.** O motor harmónico é o oráculo
    de quatro frentes (Kelvin, grafo, elipsoide, geodésia do `mapgravy`); uma mudança
    que o deslocasse invalidaria números já publicados. O `σ = 0` percorre as MESMAS
    expressões — `Q = 1` e `g = 1 − r/R` são exactos ali — e **não sorteia** para a
    roleta da blindagem, que é o que mantém a sequência do RNG intacta.
    """
    dom = _ConstRobinBlindada(0.5, 2.0 * 0.5)
    a = solve_point_robin_exact(X0, dom, np.random.default_rng(7), n_paths=500)
    b = solve_point_robin_exact(X0, dom, np.random.default_rng(7), n_paths=500,
                                blindagem=0.0)
    assert np.array_equal(a.contributions, b.contributions)
    assert a.estimate == b.estimate and a.std_error == b.std_error


def test_as_DUAS_REDUCOES_do_apendice_batem_a_precisao_da_MAQUINA():
    """MORDE a transcrição das Eqs. (36) e (42), por duas identidades.

    **(i) `Q^{σ,B}(r = R) = R√σ/sinh(R√σ)`** — o peso de sobrevivência da saída
    COMPLETA da bola, que é o do `screened.py`. A álgebra:

        Q(R) = e^{−X}[(X+1) + X·coth X − 1] = X·e^{−X}(1 + coth X) = X/sinh X

    ⚠️⚠️ **E é por isto que a sonda errava:** ela usava este valor em TODA perna,
    quando a perna que pousa na fronteira tem `r < R`.

    **(ii) `σ → 0` dá `Q → 1` e `g → 1 − r/R`**, a harmónica da Eq. (26) — é esta
    redução que faz do motor de hoje o caso `σ = 0` e não um motor à parte.
    """
    for R in (2.0, 4.8187):
        for sq in (0.7071, 1.4142, 2.8284, 10.0):
            X = sq * R
            assert abs(_q_blindado(R, R, sq) - X / math.sinh(X)) < 1e-12, (R, sq)
    for r, R in ((0.5, 2.0), (1.3, 2.0), (3.0, 4.8187)):
        assert abs(_q_blindado(r, R, 1e-9) - 1.0) < 1e-12, (r, R)
        assert abs(_g_blindado(r, R, 1e-9) - (1.0 - r / R)) < 1e-9, (r, R)


def test_a_forma_ESTAVEL_nao_transborda_onde_a_razao_directa_transborda():
    """MORDE: `sinh(a)/sinh(A)` directo transborda a `A ≳ 710`; a nossa forma não.

    ⚠️ Não é zelo: o `σ` desta frente é o parâmetro de Laplace, e quem varrer `s` para
    inverter a transformada chega a `√σ·R` grande depressa. A forma directa devolveria
    `nan` (`inf/inf`) **em silêncio**.
    """
    #: a razao directa nem chega a dar `inf`: o `math.sinh` LANCA. Melhor assim --
    #: um `OverflowError` e' barulhento, e um `nan` silencioso seria o defeito.
    with pytest.raises(OverflowError):
        math.sinh(800.0)
    g = _g_blindado(1.0, 400.0, 2.0)          # a = 798, A = 800
    assert 0.0 < g < 1.0 and math.isfinite(g), g
    q = _q_blindado(1.0, 400.0, 2.0)
    assert 0.0 < q <= 1.0 and math.isfinite(q), q


@pytest.mark.parametrize("c", [0.5, 1.0])
def test_a_REFLETANCIA_fica_em_zero_um_sem_o_RECORTE_na_faixa_declarada(c):
    """MORDE, e substitui uma SUPOSIÇÃO por uma medida.

    A prova de que o recorte de `ρ` é inerte em `c ≤ ½` (spec §5A) é **harmónica**:
    com `σ > 0` os dois termos de `ρ = Q(r) − (c·r/cosθ)·g_σ(r)` encolhem e a garantia
    não se transporta. ⇒ varre-se a faixa declarada e exige-se `ρ ∈ [0,1]` **antes** do
    recorte. Se ela sair fora, o recorte passa a enviesar e isto tem de se saber.

    ⚠️⚠️ **O `cosθ` NÃO é livre, e a primeira versão deste portão varreu-o como se
    fosse — reprovando em `σ = 0`, onde a garantia É provada.** Na bola unitária, com
    `|p| = 1`, `|x| = a` e `|p − x| = r`, tem-se `p·x = (1 + a² − r²)/2`, logo

        cosθ = n_p·(p − x)/r = (1 − a² + r²) / (2r)

    e daí `r/cosθ = 2r²/(1 − a² + r²) ≤ 2` para todo `a < 1` — que é exactamente a
    cota `r/cosθ ≤ 2` do §5A, a razão de `c ≤ ½` ser livre de recorte. ⇒ varrer `cosθ`
    à solta testa geometria que não existe. **Um portão que reprova o caso provado está
    errado antes de a fórmula estar** (§0.3f do `mapgravy`: a ferramenta a falhar, lida
    como resultado).
    ⚠️ O `r` percorre só a faixa alcançável, `|1 − a| ≤ r ≤ min(R, 1 + a)`.
    """
    for sg in (0.0, 0.5, 2.0, 8.0):
        sq = math.sqrt(sg)
        for a in (0.05, 0.4, 0.8, 0.95):
            R = _star_radius(a, c, 1e-3)
            d, r_max = abs(1.0 - a), min(R, 1.0 + a)
            if r_max <= d:
                continue
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                r = d + frac * (r_max - d)
                if r <= 0.0:
                    continue
                cos_th = (1.0 - a * a + r * r) / (2.0 * r)
                #: a cota do §5A, que e' o que torna `c <= 1/2` livre de recorte
                assert r / cos_th <= 2.0 + 1e-12, (a, r, r / cos_th)
                rho = _q_blindado(r, R, sq) - (c * r / cos_th) * _g_blindado(r, R, sq)
                assert -1e-12 <= rho <= 1.0 + 1e-12, (sg, a, frac, cos_th, rho)


def _media_de_tres_sementes(c: float, sg: float, n_paths: int):
    """`(média, barra da média)` sobre três sementes — a regra 1 do §4.1.

    ⚠️ A média entre sementes **separa viés de flutuação**, que é o que a regra 2 pede;
    uma semente só não distingue as duas.
    """
    est, var = [], []
    for semente in (20261003, 7, 99):
        res = solve_point_robin_exact(X0, _ConstRobinBlindada(c, 1.0),
                                      np.random.default_rng(semente),
                                      n_paths=n_paths, blindagem=sg)
        assert res.frac_truncated == 0.0, (c, sg, res.frac_truncated)
        est.append(res.estimate)
        var.append(res.std_error ** 2)
    return float(np.mean(est)), math.sqrt(sum(var)) / len(var)


def test_o_motor_BLINDADO_reproduz_a_VERDADE_FECHADA_num_ponto():
    """MORDE no laço RÁPIDO: um `(σ, c)` contra o oráculo analítico, três sementes.

    ⚠️ **Partido da varredura de propósito, e a razão é a do §0.3b 5a-bis do
    `mapgravy`:** a varredura inteira custa `16 s` e teria de ir para o `_SLOW`, onde
    só corre na suíte completa. Uma transcrição partida apareceria então a cada `22
    min` em vez de a cada `22 s`. ⇒ este ponto compra **detecção precoce**; a
    varredura, a certificação.
    """
    #: ⚠️⚠️ **`σ = 8`, `c = 1` e `N = 6000` são escolhidos por MEDIDA, não por gosto.**
    #: (a) `c = 1` e não `c = ½`: com `c ≤ ½` o raio de estrela é `R = 2 ≥ 1 + a`, logo
    #: o ramo da CALOTA **nunca** é percorrido e a roleta da blindagem fica inerte —
    #: medido, desligá-la não move um dígito ali. Com `c = 1` ela vale `5,3σ` e `7,7σ`.
    #: (b) `N = 6000` e não `3000`: a `3000` o desvio da sabotagem cai a `~4,7σ`, ao pé
    #: do limiar de `4σ`, e passava por sorte. A `6000` fica em `~6,6σ`.
    sg, c = 8.0, 1.0
    media, barra = _media_de_tres_sementes(c, sg, 6000)
    ver = u_fechada(R0, sg, c, 1.0)
    assert abs(media - ver) < 4.0 * barra, (media, ver, barra)


def test_o_motor_BLINDADO_VARRE_sigma_e_c_contra_a_verdade_fechada():
    """MORDE: o oráculo é analítico, e a regra 1 do §4.1 exige mais de uma semente.

    `u(r) = A·sinh(√σ·r)/(√σ·r)` com
    `A = f√σ/(√σ·cosh√σ − sinh√σ + c·sinh√σ)` — conferida num solve radial
    independente a `2e-7` (`tests/test_robin_blindado.py`).

    ⚠️ **A tolerância é a barra NATIVA, e isso é legítimo AQUI** e não no motor de
    tira: este estimador não tem o viés `O(ε)` do §1.3 (não há faixa), e a média entre
    sementes separa viés de flutuação — que é o que a regra 2 do §4.1 pede. Medido a
    `N = 8000` × 3 sementes: a pior média fica a `~1,5σ`.
    """
    for c in (0.5, 1.0):
        for sg in (0.5, 2.0, 8.0):
            ver = u_fechada(R0, sg, c, 1.0)
            media, barra = _media_de_tres_sementes(c, sg, 8000)
            assert abs(media - ver) < 4.0 * barra, (c, sg, media, ver, barra)


def test_a_blindagem_e_REPRODUTIVEL_e_recusa_sigma_negativo():
    """MORDE a invariante 4 do §2 no ramo novo, e o contrato da entrada."""
    dom = _ConstRobinBlindada(0.5, 1.0)
    a = solve_point_robin_exact(X0, dom, np.random.default_rng(3), n_paths=400,
                                blindagem=2.0)
    b = solve_point_robin_exact(X0, dom, np.random.default_rng(3), n_paths=400,
                                blindagem=2.0)
    assert np.array_equal(a.contributions, b.contributions)
    with pytest.raises(ValueError, match="blindagem"):
        solve_point_robin_exact(X0, dom, np.random.default_rng(0), n_paths=10,
                                blindagem=-1.0)
