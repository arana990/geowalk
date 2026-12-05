"""
Motor de Robin EXATO do Approach 2 (P9): bola-inscrita (valor medio) no interior
+ reflexao de fronteira EXATA por raio (SEM faixa-epsilon de tempo local).

Diferenca para o motor de tira (`geowalk/reflected.py`): NAO aproxima o tempo
local por ocupacao de uma faixa de largura epsilon -- aquele estimador tem vies
O(epsilon) que depende da razao dx/eps e precisa da calibracao `_RHO_CAL`
(CLAUDE.md do geowalk, §1.1). Aqui a fronteira entra por uma reflexao exata do
tipo walk-on-stars, sem faixa e sem calibracao.

Diferenca para o motor exato da bola (`geowalk/wos_stars.py`, Approach 1): aquele
usa a estrela de raio grande com amostragem da CALOTA proporcional a Green da bola
(`_sample_cap_point`) -- forma fechada que so vale porque a fronteira e' a esfera.
Este NAO usa a calota: no interior salta na BOLA INSCRITA (raio = distancia a
fronteira), que nao cruza ∂D, logo o passo e' exatamente harmonico pelo valor medio
e nenhum termo de fronteira acumula ali; a fronteira entra so no evento de reflexao.
E' isto que generaliza para dominios estrelados (grafo sobre a esfera), onde a
calota nao tem forma fechada mas o valor medio na bola inscrita vale sempre.

DERIVACAO da reflexao (Miller/Sawhney/Crane/Gkioulekas 2024, "Walkin' Robin", Eq.6-9;
convencao de sinal do geowalk: mu:=c, h:=-f, ver docstring de wos_stars.py). Para o
laplaciano harmonico a BIE (Eq.6) sobre a fronteira ∂St da estrela e', reescrevendo
os dois integrais de fronteira com o kernel de Poisson P^B como densidade de amostra:

    alpha(x) u(x) = integral_{∂St} P^B(x,z) * Psi(z) dz,
        Psi = u(z)                                   em ∂St_B (parte esferica), e
        Psi = rho_mu * u(z) + ((1-rho_mu)/c) * f(z)  em ∂St_R (parte na fronteira),

onde rho_mu(x,z) = 1 - (c*r/cos_th)*(1 - r/R) e' a REFLETANCIA (Eq.9), r=|z-x|,
cos_th = n_z·(z-x)/r, R o raio da estrela. A amostragem por DIRECAO (v uniforme na
esfera; hemisferio para dentro quando x ∈ ∂D, o que embute o alpha) importa-amostra
P^B, entao a estimativa de uma amostra de u(x) e' Psi no ponto sorteado:

  - raio bate a parte esferica (r>R): passo interior, continua (Psi = u).
  - raio bate a fronteira em p (r<=R): ACUMULA o termo de dado ((1-rho_mu)/c)*f(p)
    [em ∂St_R vale (1-rho_mu)/c = r/cos_th*(1-r/R) = G^B/P^B, exatamente o peso de
    camada simples de wos_stars, mas avaliado no ponto do RAIO em vez da calota], e
    faz ROLETA RUSSA para continuar (sobrevive com prob rho_mu, absorve com 1-rho_mu).
    Cancela rho_mu mantendo throughput 1. Absorver termina a caminhada.

Prova da constante (gate `test_solucao_constante_exata`): u==k => f=c*k; cada batida
acumula ((1-rho)/c)(ck) = (1-rho)k e a caminhada sobrevive com rho, entao a soma
esperada e' k. Sinal e escala do peso ficam presos por esse gate.

Regime: c<=1/2 na bola unitaria e' CLAMP-FREE (r/cos_th<=2 => (c*r/cos_th)(1-r/R)
∈[0,1] para R=2), como em wos_stars.py; o clamp de rho e' so a rede. O headline do
P9 e' c=1/2. O caso c>1/2 (ex.: o embrulho de Kelvin fixa c*rho=1, i.e. c=1/R=1 na
esfera) e' COBERTO pelo raio de estrela ADAPTATIVO de `_star_radius` (o mesmo de
wos_stars.py, ver R ADAPTATIVO abaixo), validado por `test_f_zero_bate_a_verdade`.

CONCERN DE VARIANCIA (MEDIDO, scratchpad 16 sementes): o estimador e'
NAO-ENVIESADO -- inclinacao 1/sqrt(N) verdadeira -0.452, media -> 0.06 sem piso --
mas de CAUDA PESADA. O peso de fronteira (1-rho)/c = (r/cos_th)(1-r/R) carrega um
1/cos_th que dispara em batidas RASANTES (raio quase tangente a ∂D): amostrar a
fronteira por DIRECAO (~P^B) em vez de por AREA (~G^B, a calota de wos_stars) faz
E[X^2] pesado. wos_stars separa o termo de dado (calota ~G^B, SEM 1/cos_th) da
roleta justamente p/ evitar isso; aqui, sem a calota (Approach 2), o dado vem no
peso da reflexao e herda o 1/cos_th. Efeito medido: rms@40k tipico ~0.0033, mas
sorteios de 6 sementes chegam a ~0.0069 (cauda). Robustez -> 8 sementes (gates).
Reducao de variancia futura = um amostrador de AREA de fronteira na bola B(x,R)
(a generalizacao da calota; NAO previsto no contrato ray-cast-only da Task 2).

CONTRATO do dominio (o de `sphere.RobinBallXY`): `dist_to_boundary`, `outward_normal`,
`robin_f`, `robin_coefficient` (FLOAT na bola OU campo callable c(p) no grafo, Task 4 --
avaliado no ponto de reflexao). A interseccao
raio-fronteira e' injetada por `ray_intersect` (default: reta-esfera da bola unitaria,
o caso da Task 1; a Task 2 fornece `ray_graph_t` para o grafo, injetado na Task 4).

PONTO DE EXTENSAO (grafo): o contrato-grafo COMPLETO -- `.graph`, `.c_sup`,
`.enclosing_ball_radius` e o `robin_coefficient` callable que a versao `_batched`
exige -- e' cumprido por `exterior._GraphNeumannInterior`/`_DipoleGraphNeumannInterior`.
Esses sao os `_`-privados que os clientes DEVEM subclassar para novos dados de grafo
(ex.: `mapmag.topografia.InteriorGrafoIGRF`); o sublinhado marca "nao-estavel entre
versoes", NAO "interno proibido". Um contrato-grafo publico e' trabalho futuro.

NOTA de kwarg (assimetria conhecida): o motor escalar usa `eps_abs`; `_batched` usa
`eps`. Ambos sao injetaveis pelo mesmo `KelvinNormalNeumannExactGraph.solve(motor=...)`
(que repassa `**kw`), entao passar `eps_abs=` ao batched levanta TypeError. Nenhum
caminho embarcado dispara isso (o adaptador PVCSolver usa o motor escalar default); a
paridade de nome fica como limpeza futura, fora do move byte-a-byte.

Reprodutibilidade: `rng` explicito; mesma semente => resultado bit-a-bit identico.

RESSALVA DE ESCOPO (certificado do raio da estrela): `_star_radius_graph` supoe
dominio CONVEXO -- a bola englobante `R_c` (`enclosing_ball_radius`) so' cobre o
grafo em toda direcao porque o esferoide oblato e' convexo (raio geocentrico
limitado, sem reentrancia). Topografia real (montanhas -> vales que criam
"covinhas"/reentrancias na fronteira) NAO e' convexa: o certificado exigiria um
bound de curvatura DE DOIS LADOS (superior E inferior, nao so' o R_c englobante
de cima), ainda nao derivado nem implementado aqui.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from geowalk.wos import _sample_on_unit_sphere_batch
from geowalk.wos_stars import (WoStarsResult, _ray_unit_sphere_t,
                               _sample_unit_vector, _star_radius)

from geowalk.ray_graph import ray_graph_t_batch


def _star_radius_graph(d: float, c: float, R_c: float, eps: float) -> float:
    """
    Raio R da estrela St(x,R) no grafo CURVO (esferoide oblato), Task 5.

    Certificado pela bola tangente ENGLOBANTE de raio R_c (>= raio real do
    grafo em qualquer direcao, `domain.enclosing_ball_radius`): troca o gap
    p/ a esfera unitaria de `_star_radius` (1-a^2) pelo gap analogo p/ a bola
    de raio R_c, q2 = d*(2*R_c-d) (d = `dist_to_boundary(x)`).

    Reducao (deve bater `_star_radius` bit a bit): R_c=1, d=1-a =>
    q2=(1-a)(1+a)=1-a^2, formula identica -- gate test_star_radius_graph.py.

    Conservador numa direcao so': subestimar d ou superestimar R_c so' encolhe
    R (mais passos ate' a fronteira, nunca vies) -- e' bola TANGENTE por fora,
    entao cosT na refletancia fica intocado (curvatura so' entra via R_c/R).
    """
    q2 = max(0.0, d * (2.0 * R_c - d))
    ct = c * R_c
    if ct <= 0.5:
        return 2.0 * R_c
    R = 3.0 * ct * np.sqrt(3.0 * q2) / (2.0 * ct - 1.0) ** 1.5
    return max(eps, R)


def _star_radius_graph_batch(d: np.ndarray, c_sup: float, R_c: float,
                              eps: float) -> np.ndarray:
    """`_star_radius_graph` vetorizado sobre `d` (Task 2 do batched, motor_inscrito).

    `c_sup` e `R_c` sao constantes DO DOMINIO (nao variam por ponto -- o raio da
    estrela usa o SUP do campo c, nao c avaliado no ponto; ver a docstring do
    escalar acima), entao so' o branch `ct<=0.5` fica um `if` escalar comum; o
    resto e' a mesma formula aplicada em lote a `d`. Reduz bit-a-bit a
    `_star_radius_batch` (geowalk/wos_stars.py) quando R_c=1.0 (mesma prova do
    escalar: `_star_radius_graph(d,c,1,eps) == _star_radius(a,c,eps)` p/ d=1-a)."""
    d = np.asarray(d, dtype=float)
    q2 = np.maximum(0.0, d * (2.0 * R_c - d))
    ct = c_sup * R_c
    if ct <= 0.5:
        return np.full(d.shape, 2.0 * R_c)
    R = 3.0 * ct * np.sqrt(3.0 * q2) / (2.0 * ct - 1.0) ** 1.5
    return np.maximum(eps, R)


def _ray_unit_ball(x: np.ndarray, v: np.ndarray, domain) -> float:
    """Interseccao raio-fronteira para a BOLA UNITARIA (o caso da Task 1): menor
    t>0 com |x + t v| = 1. E' o caso degenerado (f=0) do `ray_graph_t` da Task 2.
    `domain` e' ignorado aqui (a geometria e' a esfera unitaria)."""
    return _ray_unit_sphere_t(x, v)


def solve_point_robin_inscribed(
    x0,
    domain,
    rng: np.random.Generator,
    n_paths: int = 10_000,
    max_steps: int = 10_000,
    eps_abs: float = 1e-3,
    star_radius: float = 2.0,
    ray_intersect: Optional[Callable] = None,
) -> WoStarsResult:
    """
    Estima u(x0) do PVC de Robin coercivo (Laplace u=0, du/dn + c u = f) por
    n_paths caminhadas: bola inscrita no interior + reflexao de Robin exata.

    Parameters
    ----------
    x0 : array (3,)            ponto de avaliacao, estritamente dentro de D.
    domain :                   contrato `dist_to_boundary`, `outward_normal`,
                               `robin_f`, `robin_coefficient` (float).
    rng : numpy.random.Generator   gerador explicito (semente fixa => reproduzivel).
    n_paths, max_steps :       numero de caminhadas / rede contra nao-terminacao.
    eps_abs :                  limiar de troca interior->fronteira. NAO e' uma
                               faixa de tempo local: o passo de fronteira e' exato
                               para qualquer x (BIE com alpha=1), entao eps_abs so
                               controla quando parar de dar saltos inscritos grandes
                               e comecar a refletir -- variancia/custo, nao vies.
    star_radius :              raio R da estrela na reflexao (Eq.9). R=2 e'
                               clamp-free para c<=1/2 na bola unitaria.
    ray_intersect :            f(x, v, domain) -> t>0 com x+t v na fronteira.
                               Default: reta-esfera da bola unitaria (Task 1).

    Returns
    -------
    WoStarsResult (estimate, std_error, n_paths, contributions, frac_truncated).
    """
    if ray_intersect is None:
        ray_intersect = _ray_unit_ball
    # c pode ser FLOAT (bola, Task 1: c constante) ou CAMPO callable c(p) (grafo,
    # Task 4: c(p)=(n_grafo(p).p^)/|p|). No caso callable avalia-se c NO PONTO DE
    # REFLEXAO p (a batida na fronteira), onde entra na refletancia/roleta. O
    # caminho float fica BIT-A-BIT inalterado (guarda por callable).
    c_field = domain.robin_coefficient
    c_is_field = callable(c_field)
    c = None if c_is_field else float(c_field)
    x0 = np.asarray(x0, dtype=float)
    R = float(star_radius)
    contribs = np.empty(n_paths)
    n_trunc = 0
    n_boundary = 0    # eventos de fronteira (batidas na parte St_R), p/ contador de clamp
    n_clamped = 0      # quantos desses tiveram rho BRUTO fora de [0,1] (clamp mudou o valor)

    for i in range(n_paths):
        x = x0.copy()
        on_boundary = False
        acc = 0.0
        truncated = True
        for _step in range(max_steps):
            d = float(domain.dist_to_boundary(x))
            if (not on_boundary) and d > eps_abs:
                # INTERIOR: salto na bola inscrita ∂B(x,d) -- exatamente harmonico
                # (valor medio); a bola nao cruza ∂D, nenhum termo de fronteira.
                x = x + d * _sample_unit_vector(rng)
                continue
            # EVENTO DE FRONTEIRA: passo de estrela de raio R com reflexao exata.
            # R ADAPTATIVO (experimento task-4-report.md "adaptive star radius"):
            # R = _star_radius(a,c,eps) igual ao wos_stars.py, em vez do R FIXO do
            # construtor -- mesma formula que mantem rho em [0,1] sem clamp (c<=1/2
            # ainda da R=2.0, bit-a-bit igual ao antigo).
            a = float(np.linalg.norm(x))
            if c_is_field:
                # GRAFO (Task 4): nao ha c escalar global, so' o campo c(p). Palpite
                # de R usa c NO PONTO DE FRONTEIRA MAIS PROXIMO de x (domain.project),
                # nao no ponto de reflexao (ainda desconhecido antes do raio ser
                # lancado). Em f=0 o campo do grafo e' a CONSTANTE 1/R (esfera),
                # entao qualquer avaliacao da o valor certo; em f>0 e' uma estimativa
                # LOCAL razoavel (sup_c rigoroso fica para a medicao da Task 5) --
                # troca-se para o c exato no ponto de reflexao logo abaixo.
                c_eff = float(c_field(domain.project(x)))
                # Task 5: fronteira CURVA (f>0) usa a bola englobante R_c (>1
                # na esfera unitaria) e o sup do campo c -- ver
                # _star_radius_graph. R_c==1.0 preserva o caminho de bola
                # (esfera, f=0) BIT A BIT: `getattr` com default 1.0/c_eff faz
                # dominios sem os atributos novos (ex.: bola pura) cair aqui.
                R_c = getattr(domain, "enclosing_ball_radius", 1.0)
                c_sup = getattr(domain, "c_sup", c_eff)
                if R_c == 1.0:
                    R = _star_radius(a, c_eff, eps_abs)
                else:
                    R = _star_radius_graph(max(d, 0.0), c_sup, R_c, eps_abs)
            else:
                R = _star_radius(a, c, eps_abs)
            # sorteia v (hemisferio para dentro se na fronteira). NAO retenta
            # em v quase TANGENTE: um `except RuntimeError: resample` aqui
            # seria rejection sampling enviesado -- descartaria exatamente as
            # direcoes RASANTES (cos_th~0), que sao as que carregam o peso
            # pesado (1/cos_th)*robin_f(p) em f>0 (ver CONCERN DE VARIANCIA
            # no cabecalho do modulo), vieando a leitura de nao-viesamento.
            # `ray_graph_t` (`geowalk.ray_graph`) foi corrigido na
            # raiz para nao lancar em raio rasante -- devolve o cruzamento
            # correto (bracket [0,t_hi] garantido pela geometria estrelada,
            # nao por busca) mesmo quando a excursao interior fica mais fina
            # que a resolucao de ponto flutuante. Chama direto, sem guarda.
            v = _sample_unit_vector(rng)
            if on_boundary and float(domain.outward_normal(x) @ v) > 0.0:
                v = -v
            r = float(ray_intersect(x, v, domain))
            if r <= R:
                p = x + r * v                       # ponto do raio na fronteira (∂St_R)
                n_p = np.asarray(domain.outward_normal(p), dtype=float)
                cos_th = float(n_p @ (p - x)) / r
                if c_is_field:
                    c = float(c_field(p))           # c(p) local (grafo, Task 4)
                one_minus_rho_raw = (c * r / cos_th) * (1.0 - r / R)   # = 1 - rho_mu (Eq.9)
                one_minus_rho = min(1.0, max(0.0, one_minus_rho_raw))  # clamp: rede (no-op c<=1/2)
                n_boundary += 1
                if one_minus_rho != one_minus_rho_raw:   # clamp de fato mudou o valor
                    n_clamped += 1
                acc += (one_minus_rho / c) * float(domain.robin_f(p))   # termo de dado
                if rng.random() < one_minus_rho:    # roleta russa: absorve -> termina
                    truncated = False
                    break
                x = p                               # sobrevive: reflete, segue na fronteira
                on_boundary = True
            else:
                x = x + R * v                       # bate a parte esferica: passo interior
                on_boundary = False
        if truncated:
            n_trunc += 1
        contribs[i] = acc

    est = float(contribs.mean())
    err = float(contribs.std(ddof=1) / np.sqrt(n_paths))
    result = WoStarsResult(est, err, n_paths, contribs, n_trunc / n_paths)
    # contador de clamp (Task 4, item 2): instrumenta o aviso do consultor de que o
    # bound clamp-free (2*rho) da bola pode ser violado numa fronteira curva em f>0.
    # WoStarsResult (geowalk, import-only) nao tem esses campos -- anexados como
    # atributos dinamicos (dataclass sem __slots__, seguro) em vez de subclassear.
    result.n_clamped = n_clamped
    result.frac_clamped = (n_clamped / n_boundary) if n_boundary else 0.0
    return result


# ===========================================================================
# VERSAO EM LOTE (avanca os N caminhos juntos em arrays (N,3)) -- Task 2 do
# motor-batched-grafo. Mesma matematica de solve_point_robin_inscribed, so
# mascarada; espelha a ESTRUTURA de controle de
# `wos_stars.py::solve_point_robin_exact_batched` (X=(N,3), mascaras
# on_boundary/done, laco ate done.all() ou max_steps, passo em lote sobre o
# subconjunto ATIVO), e a MATEMATICA POR EVENTO do escalar acima.
#
# Especifico do GRAFO (diferente do escalar, que aceita `ray_intersect`
# pluggable p/ tambem servir a bola pura via `_ray_unit_ball`): a interseccao
# raio-fronteira e' SEMPRE `ray_graph_t_batch` (Task 1 do spike), tal como o
# motor exato em lote da bola (wos_stars.py) hardcoda `_ray_unit_sphere_t_batch`
# -- sem injecao, porque o motor batched inteiro so' existe para o caso grafo
# (domain com `.graph`, `.enclosing_ball_radius`, `.c_sup`,
# `.robin_coefficient` CALLAVEL -- o contrato de `DominioGrafoDipolo`).
# CONTRATO: `domain.dist_to_boundary`, `outward_normal`, `robin_coefficient`,
# `robin_f` batch-capaveis ((M,3)->(M,)), como as classes de graph_sphere.py
# ja fornecem (broadcasting por `axis=-1`).
#
# NAO bit-identica ao escalar (RNG consumido em outra ordem -- amostra v em
# LOTE por grupo ativo, em vez de um por caminhada -- exatamente como o
# batched da bola). Reproduzivel (mesma semente => mesmo resultado) e validada
# por CRUZAMENTO estatistico contra o escalar (test_batched_cruza_o_escalar,
# spike_estrelado/test_motor_grafo.py) + verdade fechada (recupera o dipolo).


def solve_point_robin_inscribed_batched(
    x0,
    domain,
    rng: np.random.Generator,
    n_paths: int = 10_000,
    eps: float = 1e-3,
    max_steps: int = 10_000,
) -> WoStarsResult:
    """
    Igual a `solve_point_robin_inscribed`, avancando os n_paths caminhos EM
    LOTE (ver o cabecalho da secao acima p/ a estrutura e o contrato).

    Cada "passo" do laco cobre o subconjunto ATIVO (~done) inteiro, dividido
    em dois grupos -- a MESMA divisao if/else do escalar, agora por mascara:

      - INTERIOR (~on_boundary e d>eps): salto na bola inscrita ∂B(x,d),
        harmonico exato, SEM termo de fronteira (a bola nao cruza ∂D).
      - ESTRELA (on_boundary OU d<=eps): raio de estrela R = `_star_radius_
        graph_batch` (c_sup DO DOMINIO, nao c(p) -- mesma escolha do escalar
        p/ o palpite de R), direcao em lote (hemisferio p/ dentro se na
        fronteira), `ray_graph_t_batch`; `r<=R` pousa na fronteira (acumula
        o termo de dado com c(p) LOCAL avaliado no ponto de reflexao, roleta
        russa em lote) vs `r>R` bate a calota (passo interior, sem termo).
    """
    x0 = np.asarray(x0, dtype=float)
    R_c = float(getattr(domain, "enclosing_ball_radius", 1.0))
    c_sup = float(domain.c_sup)
    graph = domain.graph

    X = np.tile(x0, (n_paths, 1))
    acc = np.zeros(n_paths)
    on_boundary = np.zeros(n_paths, dtype=bool)
    done = np.zeros(n_paths, dtype=bool)
    n_boundary = 0
    n_clamped = 0

    for _step in range(max_steps):
        if done.all():
            break
        idx = np.nonzero(~done)[0]
        Xa = X[idx]
        oba = on_boundary[idx]
        d = np.asarray(domain.dist_to_boundary(Xa), dtype=float)

        interior = (~oba) & (d > eps)

        # INTERIOR: salto na bola inscrita ∂B(x,d) -- exatamente harmonico
        # (valor medio); nenhum termo de fronteira acumula ali.
        if interior.any():
            ii = idx[interior]
            Vi = _sample_on_unit_sphere_batch(rng, ii.size, 3)
            X[ii] = Xa[interior] + d[interior, None] * Vi

        star = ~interior
        if not star.any():
            continue

        si = idx[star]
        Xs = Xa[star]
        obs = oba[star]
        ds = np.maximum(d[star], 0.0)

        # EVENTO DE ESTRELA: R adaptativo (palpite conservador via c_sup, o
        # SUP do campo -- nao c(p), so' conhecido apos o raio pousar).
        R = _star_radius_graph_batch(ds, c_sup, R_c, eps)

        # sorteia v (hemisferio p/ dentro se na fronteira). Sem retentativa em
        # v rasante -- `ray_graph_t_batch` ja e' seguro nesse regime (Task 1).
        Vs = _sample_on_unit_sphere_batch(rng, si.size, 3)
        flip = obs & (np.einsum("ij,ij->i", np.asarray(domain.outward_normal(Xs)), Vs) > 0.0)
        if flip.any():
            Vs[flip] = -Vs[flip]

        r = ray_graph_t_batch(Xs, Vs, graph)
        lands = r <= R

        istep = ~lands                    # bate a parte esferica: passo interior
        if istep.any():
            ii2 = si[istep]
            X[ii2] = Xs[istep] + R[istep, None] * Vs[istep]
            on_boundary[ii2] = False

        if lands.any():                   # pouso na fronteira: reflexao + roleta
            li = si[lands]
            Xl, Vl, rl, Rl = Xs[lands], Vs[lands], r[lands], R[lands]
            P = Xl + rl[:, None] * Vl
            n_p = np.asarray(domain.outward_normal(P), dtype=float)
            cos_th = np.einsum("ij,ij->i", n_p, P - Xl) / rl
            c_p = np.asarray(domain.robin_coefficient(P), dtype=float)   # c(p) LOCAL
            one_minus_rho_raw = (c_p * rl / cos_th) * (1.0 - rl / Rl)    # = 1 - rho_mu
            one_minus_rho = np.clip(one_minus_rho_raw, 0.0, 1.0)         # clamp: rede
            n_boundary += int(li.size)
            n_clamped += int(np.sum(one_minus_rho != one_minus_rho_raw))
            f_p = np.asarray(domain.robin_f(P), dtype=float)
            acc[li] += (one_minus_rho / c_p) * f_p                       # termo de dado

            absorb = rng.random(li.size) < one_minus_rho                 # roleta russa
            done[li[absorb]] = True
            surv = ~absorb
            if surv.any():
                si2 = li[surv]
                X[si2] = P[surv]
                on_boundary[si2] = True

    frac_truncated = float((~done).sum()) / n_paths
    est = float(acc.mean())
    err = float(acc.std(ddof=1) / np.sqrt(n_paths))
    result = WoStarsResult(est, err, n_paths, acc.copy(), frac_truncated)
    result.n_clamped = n_clamped
    result.frac_clamped = (n_clamped / n_boundary) if n_boundary else 0.0
    return result
