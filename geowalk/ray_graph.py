"""
Interseccao raio-grafo para dominios estrelados (Task 2 do spike P9).

Geometria pura: nenhum Monte Carlo, nenhum rng. Consome so' `graph.rho(xhat)`
(protocolo `GraphOverSphere`/`EllipsoidGraph` do geowalk, apenas importado,
nunca alterado). Produz o primitivo que a Task 4 injeta em
`solve_point_robin_inscribed(..., ray_intersect=...)`: dado o dominio
estrelado {r = rho(x^)}, sem overhang (|grad_S rho|/rho limitado), a funcao

    g(t) = |x + t v| - rho( hat(x + t v) )

troca de sinal exatamente uma vez para t>0 (interior: g<0; fora do raio de
alcance do grafo: g>0) -- e' a mesma logica de unicidade que
`_ray_unit_sphere_t` usa no caso degenerado da esfera (f=0).
"""
from __future__ import annotations

import numpy as np


def ray_graph_t(x: np.ndarray, v: np.ndarray, graph) -> float:
    """
    Menor t>0 com |x + t v| = graph.rho(hat(x + t v)).

    x : ponto de partida, interior a `graph` OU (motor de fronteira) JA no
        grafo -- `v` aponta para dentro nesse caso (contrato do chamador).
    v : direcao unitaria.
    graph : objeto com `.rho(xhat) -> float`.

    Bracket GARANTIDO pela geometria estrelada, nao por busca: por contrato
    do chamador, x e' interior a `graph` OU esta' exatamente nele com `v`
    apontando pra dentro -- nos dois casos g(0)<=0 MATEMATICAMENTE (nao e'
    um fato a confirmar, e' a hipotese do dominio estrelado sem overhang
    citada no cabecalho do modulo). t_lo=0 e' portanto um bracket valido por
    construcao; o unico jeito de g(0) sair positivo e' ruido de ponto
    flutuante (ex.: x reconstruido como `xhat*rho(xhat)` ganha ~1 ULP pra
    fora) -- por isso CLAMPA em vez de caçar um t_lo "confirmado" por uma
    busca dedicada (a versao anterior fazia essa busca e podia RAISAR: em
    raios RASANTES/quase-tangentes a` fronteira, a excursao real para dentro
    e' mais fina que a resolucao de ponto flutuante, entao a busca nunca
    encontrava um g negativo -- um bug de bracketing numerico, nao um "sem
    raiz" de verdade, e o chamador (motor_inscrito.py) reamostrava a direcao
    pra contornar, o que VIESA a integral ao descartar exatamente as
    direcoes rasantes que carregam o peso 1/cos_th pesado). Sem essa busca,
    o bracket [0, t_hi] abaixo ainda contem o cruzamento (unico, por
    hipotese de dominio sem overhang) mesmo quando ele fica achatado perto
    de zero: a bisseccao converge para ele de qualquer jeito (ou, no caso
    degenerado em que a excursao interior e' inteiramente menor que a
    resolucao de fp, converge para um t proximo de zero -- fisicamente
    correto, um passo de reflexao quase nulo, nao um vies).
    """
    x = np.asarray(x, dtype=float)
    v = np.asarray(v, dtype=float)

    def g(t: float) -> float:
        p = x + t * v
        r = float(np.linalg.norm(p))
        phat = p / r if r > 0.0 else p
        return r - float(graph.rho(phat))

    t_lo, g_lo = 0.0, min(g(0.0), 0.0)

    # t_hi: expande por dobra ate' achar g>0 (o raio sai do alcance do grafo).
    t_hi = 1.0
    g_hi = g(t_hi)
    n_expand = 0
    while g_hi <= 0.0:
        t_lo, g_lo = t_hi, g_hi
        t_hi *= 2.0
        g_hi = g(t_hi)
        n_expand += 1
        if n_expand > 100:
            # Impossivel para um ponto interior de um dominio estrelado sem
            # overhang (cruza a fronteira exatamente uma vez) -- se g nunca
            # fica positivo ate' aqui e' bug real (dominio ilimitado, rho
            # quebrado, etc.), nao mais um caso rasante (esse ja' e'
            # coberto pelo bracket [0, t_hi] acima).
            raise RuntimeError(
                f"ray_graph_t: falhou o bracket (x={x}, v={v}) -- dominio "
                f"sem overhang deveria cruzar zero uma vez"
            )

    # bisseccao a 1e-12 em t.
    while t_hi - t_lo > 1e-12:
        t_mid = 0.5 * (t_lo + t_hi)
        g_mid = g(t_mid)
        if g_mid <= 0.0:
            t_lo, g_lo = t_mid, g_mid
        else:
            t_hi, g_hi = t_mid, g_mid

    return 0.5 * (t_lo + t_hi)


def ray_graph_t_batch(X: np.ndarray, V: np.ndarray, graph) -> np.ndarray:
    """
    `ray_graph_t` em lote: menor t>0 por linha com |X+tV| = graph.rho(hat(X+tV)).

    X, V : `(M,3)`, `V` unitario. Mesmo contrato do escalar (interior OU na
    fronteira com `V` pra dentro): bracket `[0, t_hi]` garantido pela geometria
    estrelada, so' o crescimento de `t_hi` e a bisseccao viram operacoes
    mascaradas sobre todas as linhas de uma vez -- a MATEMATICA e' identica
    linha a linha ao escalar, so' o layout dos loops muda (mascara em vez de
    early-exit por linha).
    """
    X = np.asarray(X, dtype=float)
    V = np.asarray(V, dtype=float)
    M = X.shape[0]

    def g(t: np.ndarray) -> np.ndarray:
        P = X + t[:, None] * V
        r = np.linalg.norm(P, axis=1)
        Phat = np.where(r[:, None] > 0.0, P / np.where(r[:, None] > 0.0, r[:, None], 1.0), P)
        return r - graph.rho(Phat)

    t_lo = np.zeros(M)
    g_lo = np.minimum(g(t_lo), 0.0)

    # t_hi: dobra mascarada ate' g_hi>0 em TODA linha (mesma logica do escalar,
    # so' que cada linha para de dobrar assim que cruza -- via mascara).
    t_hi = np.ones(M)
    g_hi = g(t_hi)
    n_expand = 0
    while True:
        grow = g_hi <= 0.0
        if not np.any(grow):
            break
        t_lo = np.where(grow, t_hi, t_lo)
        g_lo = np.where(grow, g_hi, g_lo)
        t_hi = np.where(grow, t_hi * 2.0, t_hi)
        g_hi = g(t_hi)
        n_expand += 1
        if n_expand > 100:
            raise RuntimeError(
                "ray_graph_t_batch: falhou o bracket em "
                f"{int(np.sum(grow))} linha(s) -- dominio sem overhang "
                "deveria cruzar zero uma vez"
            )

    # bisseccao vetorizada, iteracoes FIXAS (60 >> 1e-12 relativo ao t_hi
    # inicial de qualquer linha razoavel -- 2^-60 ~ 1e-18 do intervalo).
    for _ in range(60):
        t_mid = 0.5 * (t_lo + t_hi)
        g_mid = g(t_mid)
        neg = g_mid <= 0.0
        t_lo = np.where(neg, t_mid, t_lo)
        g_lo = np.where(neg, g_mid, g_lo)
        t_hi = np.where(neg, t_hi, t_mid)
        g_hi = np.where(neg, g_hi, g_mid)

    return 0.5 * (t_lo + t_hi)
