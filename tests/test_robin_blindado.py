"""Portões da SONDA de Robin BLINDADO — `docs/experiments/robin_blindado_sonda.py`.

⚠️⚠️ **Isto NÃO é um módulo: é um resultado NEGATIVO com diagnóstico, e os portões
existem para o travar.** O painel do `geowalk` tem M1 (blindagem) com Dirichlet e
M5 (Robin) com Laplace; juntá-los é o que a frente de RMN do `mapgravy` pede, e a
sonda mediu **quanto custa** antes de se escrever solver nenhum.

O que fica travado aqui, e porquê cada peça:

1. a **verdade fechada** do problema blindado+Robin na bola, contra um solve
   radial por diferenças finitas que não usa `sinh` nenhum — sem isto não há
   oráculo, e a invariante 6 do §2 exige verdade fechada;
2. a **Green BLINDADA da bola** reduz-se à harmónica em `σ → 0`. É esta redução
   que licencia a substituição de um factor em vez de um motor novo. ↩️ ⚠️ Ela
   **não é nossa**: é a Eq. (36) do Apêndice A.2 de `Walk on Stars` (Sawhney,
   Miller, Gkioulekas & Crane, ACM TOG 42(4), 2023), e o portão continua a valer
   como conferência da nossa transcrição dela;
3. o **controlo**: em `s = 0` o protótipo tem de reproduzir o motor que já
   existe. ⚠️ Foi este controlo que apanhou o meu primeiro erro — avaliar na
   ORIGEM, onde o `_sample_cap_point` devolve `None` por desenho;
4. o **negativo medido**, que é o resultado da sonda: a rota do peso de
   sobrevivência enviesa, e a razão é nomeável.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from geowalk.wos_stars import _star_radius

from docs.experiments.robin_blindado_sonda import (  # noqa: E402
    _amostra_calota_blindada, _fator_de_green, sonda, u_fechada, u_radial_fd)

X0 = np.array([0.3, 0.2, 0.1])
R0 = float(np.linalg.norm(X0))


def test_a_verdade_fechada_bate_com_um_SOLVE_RADIAL_independente():
    """MORDE: a forma fechada contra diferenças finitas, sem Monte Carlo.

    As duas rotas não partilham uma linha de álgebra — a fechada é `sinh`, a
    outra é um sistema tridiagonal no raio. Um erro de sinal ou de factor na
    primeira não se reproduz na segunda.
    """
    pior = 0.0
    for c in (0.5, 1.0):
        for s in (0.0, 0.5, 2.0, 8.0):
            a, b = u_fechada(R0, s, c), u_radial_fd(R0, s, c, n=1500)
            pior = max(pior, abs(a / b - 1.0))
    assert pior < 1e-4, pior


def test_a_GREEN_BLINDADA_da_bola_reduz_se_a_HARMONICA_em_sigma_zero():
    """MORDE: é esta redução que licencia trocar um factor em vez do motor.

    `sinh(σ(R−r))/sinh(σR) → 1 − r/R`, e o `Λ_σ` tende ao `Λ` harmónico. Se a
    redução falhasse, a blindagem não seria uma generalização do que existe —
    seria outra coisa com o mesmo nome.
    """
    R = 2.0
    for r in (0.3, 0.8, 1.5, 1.99):
        harm = 1.0 - r / R
        for sg in (1e-3, 1e-4):
            assert abs(_fator_de_green(r, R, sg) - harm) < 1e-5 * max(harm, 1e-3)
    #: e o `Λ` integrado: o blindado contra a forma harmónica fechada.
    #: ⚠️⚠️ **A σ pequeno isto NÃO se aperta, e a razão é CANCELAMENTO, não a
    #: redução.** `Λ_σ` é uma diferença `cosh − cosh` de dois números ≈ 1 para
    #: dar `~1e-10`: em `σ = 1e-5` perdem-se onze dígitos e o acordo fica em
    #: `1,6e-6` (medido). Em `σ = 1e-3` o cancelamento é `~1e-7` e o erro de
    #: TRUNCAMENTO da redução é `O((σR)²) ≈ 4e-6`, que é o que se está a medir.
    #: ⇒ quem implementar isto a sério precisa da EXPANSÃO para `σR` pequeno,
    #: como o `_peso_de_sobrevivencia` já faz. Fica escrito aqui e lá.
    a = R0
    d, r_max = 1.0 - a, min(R, 1.0 + a)
    lam_harm = (1.0 / (2.0 * a)) * ((r_max - d) - (r_max**2 - d**2) / (2.0 * R))
    _z, lam_sg = _amostra_calota_blindada(X0, R, 1e-3, np.random.default_rng(0))
    assert abs(lam_sg / lam_harm - 1.0) < 1e-5, (lam_sg, lam_harm)


def test_em_s_igual_a_zero_o_prototipo_REPRODUZ_o_motor_harmonico():
    """MORDE: o controlo. Em `s = 0` o peso é `1` e a sonda É o `wos_stars`.

    ⚠️⚠️ **E foi este portão que apanhou o meu erro, não a física:** a primeira
    corrida avaliava na ORIGEM, onde `_sample_cap_point` devolve `None` por
    desenho (`r_max <= d`, calota de medida nula) — e para a caminhada que
    COMEÇA lá isso deixa de ser nulo. Dava `1,49` onde a verdade é `2,0`, e eu
    quase li o resultado como «a rota barata falha». É o §0.3f do `mapgravy`:
    a ferramenta a falhar, lida como resultado.
    """
    for c, ver in ((0.5, 2.0), (1.0, 1.0)):
        est, barra, trunc = sonda(X0, 0.0, c, 1.0, np.random.default_rng(20261003),
                                  n_paths=4000, variante="C")
        assert abs(est - ver) < 4.0 * barra, (c, est, ver, barra)
        assert trunc == 0.0, trunc


def test_a_ROTA_DO_PESO_DE_SOBREVIVENCIA_e_NEGATIVA_e_a_causa_e_nomeada():
    """MORDE o resultado da sonda — e ele é um NEGATIVO, com diagnóstico.

    Em `s = 8`, `c = 1` (σR ≈ 13,6, logo `σR/sinh(σR) ≈ 3e-5`):

    - o termo de camada simples do PRIMEIRO passo vale `~0,50` da verdade. Isso
      NÃO é ajuste: sai em forma fechada, `Λ_σ/u → 1/2` em σ grande;
    - a sonda inteira dá o MESMO `~0,50` ⇒ **a recursão acrescenta zero**.

    ⇒ o que falha **não é a Green blindada** — é o DESCONTO DE TEMPO da perna
    que pousa na fronteira antes da esfera da bola: `σR/sinh(σR)` desconta uma
    saída COMPLETA da bola de raio `R`, quando a perna percorre apenas `r < R`.
    Em `c = 1` o raio da estrela é `4,82` e o percurso típico é `~0,6`: o peso
    mata a reflexão que carrega metade da resposta.

    ↩️⚠️ **«A frente avança quando ele cair» era o que esta docstring dizia, e é
    FALSO — a frente avançou e este portão NÃO caiu.** O conserto foi para o motor
    (`wos_stars.solve_point_robin_exact(..., blindagem=σ)`, pelas Eqs. (30)–(42) do
    Apêndice A.2 de `Walk on Stars`), e a SONDA ficou como estava, de propósito: ela é
    o registo do erro. ⇒ este portão trava o comportamento da sonda, que continua
    negativo e continua a ser verdade sobre ela. Quem quiser o motor certo mede-o em
    `tests/test_wos_stars_blindado.py`.
    ⚠️ **A lição de desenho:** um portão que trava um negativo tem de dizer de QUE
    artefacto o negativo é. «Quando alguém consertar, isto reprova» só vale se o
    conserto tiver de passar por aqui — e não tinha.
    """
    s, c, f = 8.0, 1.0, 1.0
    sg = math.sqrt(s)
    R = _star_radius(R0, c, 1e-3)
    ver = u_fechada(R0, s, c, f)
    _z, lam = _amostra_calota_blindada(X0, R, sg, np.random.default_rng(0))
    #: o primeiro termo e' metade da verdade, em forma fechada
    assert 0.48 < lam * f / ver < 0.52, (lam * f / ver, "o 1/2 assintotico caiu")
    #: e a caminhada inteira nao acrescenta nada a ele
    est, _b, _t = sonda(X0, s, c, f, np.random.default_rng(20261003),
                        n_paths=4000, variante="C")
    assert abs(est - lam * f) < 0.02 * ver, (est, lam * f, "a recursao reapareceu")
    #: a rota INGENUA (Green harmonica + peso) erra por mais de 5x no mesmo ponto
    ingenua, _b2, _t2 = sonda(X0, s, c, f, np.random.default_rng(20261003),
                              n_paths=4000, variante="A")
    assert ingenua / ver > 3.0, (ingenua / ver, "a variante A deixou de enviesar")
