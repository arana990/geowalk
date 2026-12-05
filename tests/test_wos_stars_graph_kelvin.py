"""
Gate de REDUCAO em f=0 (promovido do spike P9, Task 4 do
`programa_metodos_estocasticos_trajetoria.md`) -- e o ACHADO DE DE-RISKING.

Com o esferoide degenerado a esfera (flattening=0), o motor de bola inscrita
ANDANDO NO GRAFO (interseccao `ray_graph_t`, coeficiente de Robin c(p) callable)
embrulhado por Kelvin (`KelvinNormalNeumannExactGraph`) DEVERIA recuperar o
mesmo dipolo exterior fechado que o motor EXATO recupera no geowalk
(`test_kelvin_exato_recupera_dipolo_theta0`, rel<0.05).

ACHADO ORIGINAL (Task 4 do spike, `star_radius` FIXO=2.0 no caminho grafo):
  Motor EXATO   (geowalk, Approach 1) : rel = +0.6%   -> recupera a verdade.
  Motor INSCRITO(spike,   Approach 2) : rel = -17.8%  -> VIES SISTEMATICO (c=1/R=1>1/2,
    fora do regime clamp-free; ver o report do spike).

ATUALIZACAO (raio de estrela ADAPTATIVO, `_star_radius_graph`, Task 5 do spike --
`geowalk.wos_stars_graph`): o vies de c=1 RECUPERA. Medido (6 sementes x 5000
caminhadas, mesmo x0/datum): rel=-0.09%, rms=2.09%*|verdade|, bias/se_media=
-0.10 sigma -- dentro do ruido, nao vies sistematico. Portanto o gate abaixo
NAO e' xfail: recupera a verdade dentro da tolerancia MEDIDA (nao afrouxada
por adivinhacao).

CONTADOR DE CLAMP (aviso do consultor do spike: o bound clamp-free 2*rho da
bola pode ser violado numa fronteira curva). Medido nas MESMAS 6 sementes x
5000: n_clamped por semente = [16,4,18,11,16,16] -- SEMPRE > 0 (nunca zero),
taxa ~0.02-0.03% dos eventos de fronteira. Isolado (ver
`test_clamp_e_pre_existente_nao_e_bug_do_grafo` no spike e o report): NAO e'
um bug da fiacao c(p)/grafo -- o MESMO fenomeno, na MESMA ordem de grandeza,
ocorre no caminho FLOAT puro (bola, sem grafo) com o MESMO c=1, e (numa taxa
menor mas tambem > 0) no proprio motor EXATO de referencia
(`geowalk.wos_stars`). Causa raiz: o eps-floor de `_star_radius`
(`geowalk/wos_stars.py`, fora do escopo deste modulo) quando o caminhante
pousa quase EXATAMENTE na fronteira (a=|x|->1 por drift de ponto flutuante) e
o proximo sorteio de direcao e' RASANTE (cos_th~0) -- um evento de medida
quase-nula, nao um vies sistematico (nao move o rms/vies medidos acima). Por
isso NAO forcamos `n_clamped==0` (seria falso): o gate de clamp abaixo fica
`xfail(strict)`, documentando a barra pedida e o numero real.

x0 e' EXTERIOR (|x0|>R=1): mesmo x0 do gate exato do geowalk.

Migrado de `mapmag/spike_estrelado/test_motor_grafo.py` (Task 4 da SDD do
geowalk) -- mesma aritmetica, mesmos numeros: `resolve_grafo(dom, x0, rng,
n_paths=N, motor=M)` vira `KelvinNormalNeumannExactGraph(dom).solve(x0, rng,
n_paths=N, motor=M)`, `DominioGrafoDipolo` vira `_DipoleGraphNeumannInterior`
(ja' expoe `.graph`/`.enclosing_ball_radius`/`.c_sup` desde a Task 1 do
geowalk, sem precisar do embrulho fino do spike).
"""
import math

import numpy as np
import pytest

from geowalk.exterior import (KelvinNormalNeumannExactGraph,
                              _DipoleGraphNeumannInterior)
from geowalk.wos_stars_graph import (solve_point_robin_inscribed,
                                     solve_point_robin_inscribed_batched)


@pytest.mark.slow
def test_f_zero_bate_a_verdade():
    dom0 = _DipoleGraphNeumannInterior(flattening=0.0)   # grafo degenera na esfera (c=1/R=1)
    x0 = np.array([1.7, 0.3, -0.2])                      # EXTERIOR (|x0|~1.74 > R=1)
    verdade = dom0.exact_exterior(x0)                     # dipolo (x0.d)/|x0|^3 = 0.32392
    k = KelvinNormalNeumannExactGraph(dom0)
    ests = np.array([k.solve(x0, np.random.default_rng(s), n_paths=5_000).estimate
                     for s in range(6)])                  # >=5 sementes (usa 6)
    rms = float(np.sqrt(np.mean((ests - verdade) ** 2)))
    # barra MEDIDA (nao adivinhada): rms real a 6x5000 = 0.00676 (2.09%*|verdade|);
    # 0.045*|verdade|=0.01458 e' ~2.2x isso -- margem para o ruido de so' 6 sementes
    # x 5000 caminhadas.
    assert rms < 0.045 * abs(verdade), (rms, verdade, ests)


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason=(
    "n_clamped > 0 em TODAS as sementes medidas (f=0, ~0.02-0.03% dos eventos de "
    "fronteira) -- nao e' um bug da fiacao c(p)/grafo (o mesmo fenomeno ocorre no "
    "caminho float puro e, numa taxa menor, no proprio motor exato de referencia): "
    "e' o eps-floor de `_star_radius` (geowalk/wos_stars.py, fora do escopo) em "
    "pousos quase-exatos na fronteira + sorteio rasante. Ver docstring do modulo. "
    "NAO forcado a 0."))
def test_clamp_e_zero_em_f_zero():
    dom0 = _DipoleGraphNeumannInterior(flattening=0.0)
    x0 = np.array([1.7, 0.3, -0.2])
    k = KelvinNormalNeumannExactGraph(dom0)
    n_clamped_total = sum(
        k.solve(x0, np.random.default_rng(s), n_paths=5_000).n_clamped
        for s in range(6))
    assert n_clamped_total == 0, n_clamped_total


def test_reproducivel_bit_a_bit_no_grafo():
    # invariante 4 (§2 do CLAUDE.md do geowalk): mesma semente => bit-a-bit.
    # (a fiacao c(p) callable + ray_graph_t + Kelvin e' deterministica.)
    dom0 = _DipoleGraphNeumannInterior(flattening=0.0)
    x0 = np.array([1.7, 0.3, -0.2])
    k = KelvinNormalNeumannExactGraph(dom0)
    a = k.solve(x0, np.random.default_rng(11), n_paths=500)
    b = k.solve(x0, np.random.default_rng(11), n_paths=500)
    assert np.array_equal(a.contributions, b.contributions)
    assert a.estimate == b.estimate


# ===========================================================================
# BATCHED (Task 2 do spike, motor-batched-grafo, promovido) -- gates de
# `solve_point_robin_inscribed_batched` (geowalk.wos_stars_graph).
# Reprodutibilidade (invariante 4, rapida): roda aqui. Verdade fechada +
# cruzamento com o escalar: MC pesado, marcados `slow`.
# ===========================================================================


def test_batched_reprodutivel():
    # mesma semente => mesmo resultado (nao bit-identico ao ESCALAR -- RNG em
    # outra ordem, ver docstring do batched -- mas reprodutivel nele mesmo).
    # Direto no motor (sem o embrulho de Kelvin): y0 interior ao grafo.
    dom = _DipoleGraphNeumannInterior(flattening=0.00335)
    y0 = np.array([0.3, 0.1, -0.05])
    a = solve_point_robin_inscribed_batched(y0, dom, np.random.default_rng(7),
                                            n_paths=2000)
    b = solve_point_robin_inscribed_batched(y0, dom, np.random.default_rng(7),
                                            n_paths=2000)
    assert np.array_equal(a.contributions, b.contributions)
    assert a.estimate == b.estimate


@pytest.mark.slow
def test_batched_recupera_dipolo_f0():
    """Espelha `test_f_zero_bate_a_verdade` (escalar, acima) para o motor
    batched injetado em `KelvinNormalNeumannExactGraph.solve(motor=...)`.
    Mesma tolerancia (0.045*|verdade|, 6 sementes)."""
    dom = _DipoleGraphNeumannInterior(flattening=0.0)
    x0 = np.array([1.7, 0.3, -0.2])
    verdade = dom.exact_exterior(x0)
    k = KelvinNormalNeumannExactGraph(dom)
    ests = [k.solve(x0, np.random.default_rng(s), n_paths=8000,
                    motor=solve_point_robin_inscribed_batched).estimate
            for s in range(6)]
    rms = float(np.sqrt(np.mean((np.array(ests) - verdade) ** 2)))
    assert rms < 0.045 * abs(verdade), (rms, verdade, ests)


@pytest.mark.slow
def test_batched_cruza_o_escalar():
    """Cruzamento estatistico batched vs escalar (ambos contra a mesma
    verdade fechada, f>0 curvo): |media_b - media_s| < 3*sqrt(se_b^2+se_s^2)."""
    dom = _DipoleGraphNeumannInterior(flattening=0.00335)
    x0 = np.array([1.7, 0.3, -0.2])
    k = KelvinNormalNeumannExactGraph(dom)
    e_b = np.array([k.solve(x0, np.random.default_rng(s), n_paths=4000,
                            motor=solve_point_robin_inscribed_batched).estimate
                    for s in range(6)])
    e_s = np.array([k.solve(x0, np.random.default_rng(s), n_paths=4000,
                            motor=solve_point_robin_inscribed).estimate
                    for s in range(6)])
    seb = e_b.std(ddof=1) / math.sqrt(6)
    ses = e_s.std(ddof=1) / math.sqrt(6)
    assert abs(e_b.mean() - e_s.mean()) < 3 * math.sqrt(seb ** 2 + ses ** 2), (
        e_b.mean(), e_s.mean(), seb, ses)
