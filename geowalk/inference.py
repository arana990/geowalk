"""Camada de inferência I1 (mínima): Random-Walk Metropolis + posterior em grade.

Kernel reusável, agnóstico de domínio (numpy só, `Generator` explícito): recebe
um `log_target` callable e amostra dele. Usado pela inversão sintética I1-lite
(ver tests/test_inference.py e docs/.../2026-08-03-i1-lite-pseudo-marginal-design.md).

Bookkeeping pseudo-marginal: `metropolis` GUARDA o valor de `log_target` do estado
atual (avalia uma vez por estado aceito). Para alvo determinístico é Metropolis
padrão; para alvo RUIDOSO (uma verossimilhança estimada por Monte Carlo, como o
forward do `screened.py`), congela a estimativa do estado atual e reavalia só a
proposta — a mecânica que faz a cadeia mirar uma distribuição bem-definida. No
plug-in (u estimado dentro de uma verossimilhança não-linear) essa distribuição é
VIESADA, e o viés → 0 quando o ruído do forward → 0; é isso que o I1-lite MEDE.
"""
from __future__ import annotations

import numpy as np


def metropolis(log_target, x0, n_steps: int, step_size: float, rng):
    """Random-walk Metropolis. Retorna (chain [n_steps, dim], accept_rate).

    log_target : callable(x: np.ndarray) -> float (log densidade não-normalizada)
    x0         : estado inicial (escalar ou array)
    step_size  : desvio da proposta gaussiana isotrópica
    rng        : numpy.random.Generator explícito
    """
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    dim = x.size
    lp = float(log_target(x))          # valor do estado atual, congelado até aceitar
    chain = np.empty((n_steps, dim), dtype=float)
    n_acc = 0
    for i in range(n_steps):
        prop = x + step_size * rng.standard_normal(dim)
        lp_prop = float(log_target(prop))
        if np.log(rng.random()) < lp_prop - lp:
            x, lp = prop, lp_prop
            n_acc += 1
        chain[i] = x
    return chain, n_acc / n_steps


def mala(target_grad, x0, n_steps: int, step_size: float, rng, adjust: bool = True):
    """Langevin com proposta por gradiente. `target_grad(x)->(log_pi, grad_log_pi)`.

    Proposta: x' = x + (h/2)·∇logπ(x) + √h·ξ, ξ~N(0,I), h=step_size.
    - adjust=True (MALA): correção de Metropolis–Hastings da proposta ASSIMÉTRICA
      (exata para QUALQUER proposta — o gradiente só afeta a eficiência, não o
      alvo; com gradiente ruidoso, a variância/aceitação piora mas o alvo se mantém).
    - adjust=False (ULA, não-ajustado): aceita sempre; alvo VIESADO pela
      discretização (passo finito) E pelo gradiente ruidoso — o preço de dispensar
      a correção.

    Retorna (chain [n_steps, dim], accept_rate).
    """
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    dim = x.size
    h = step_size
    lp, g = target_grad(x)
    chain = np.empty((n_steps, dim), dtype=float)
    n_acc = 0
    for i in range(n_steps):
        mu = x + 0.5 * h * g
        prop = mu + np.sqrt(h) * rng.standard_normal(dim)
        lp_p, g_p = target_grad(prop)
        if adjust:
            mu_p = prop + 0.5 * h * g_p
            log_q_ratio = (-np.sum((x - mu_p) ** 2) + np.sum((prop - mu) ** 2)) / (2.0 * h)
            accept = np.log(rng.random()) < (lp_p - lp) + log_q_ratio
        else:
            accept = np.isfinite(lp_p)          # ULA: aceita dentro do suporte
        if accept:
            x, lp, g = prop, lp_p, g_p
            n_acc += 1
        chain[i] = x
    return chain, n_acc / n_steps


def metropolis_sign_corrected(target, x0, n_steps: int, step_size: float, rng):
    """Pseudo-marginal com correção de sinal (Lyne et al. 2015), para
    verossimilhanças estimadas que podem ser NEGATIVAS (ex.: roleta russa).

    `target(x)` retorna (log_abs, sign): log de |L̂(x)·prior(x)| e o sinal de L̂
    (+1/−1/0). A cadeia usa log_abs na aceitação (freezing pseudo-marginal do
    estado atual — avalia uma vez por estado aceito) e guarda o sinal. As
    esperanças da posterior são corrigidas por sinal (ver `sign_weighted_mean`):
        E_post[f] = Σ f·s / Σ s.
    A variância explode quando a fração de negativos cresce (o problema de sinal).

    Retorna (chain [n_steps, dim], signs [n_steps], accept_rate).
    """
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    dim = x.size
    la, s = target(x)
    chain = np.empty((n_steps, dim), dtype=float)
    signs = np.empty(n_steps, dtype=float)
    n_acc = 0
    for i in range(n_steps):
        prop = x + step_size * rng.standard_normal(dim)
        la_p, s_p = target(prop)
        if np.log(rng.random()) < la_p - la:
            x, la, s = prop, la_p, s_p
            n_acc += 1
        chain[i] = x
        signs[i] = s
    return chain, signs, n_acc / n_steps


def sign_weighted_mean(values, signs):
    """E_post[f] = Σ f·s / Σ s — a correção de sinal do PM (Lyne et al.). NaN se
    Σ s = 0 (sinal totalmente cancelado: a cadeia não estima nada útil)."""
    signs = np.asarray(signs, dtype=float)
    denom = float(np.sum(signs))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(np.asarray(values, dtype=float) * signs) / denom)


def _trapz(y, x):
    """Regra do trapézio (evita depender do nome np.trapz/np.trapezoid)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))


def posterior_grid_1d(log_target, grid):
    """Posterior 1-D exata por quadratura: retorna (mean, std, density_normalizada).

    Para o 'gold' da inversão (forward analítico), com o qual as cadeias comparam.
    """
    grid = np.asarray(grid, dtype=float)
    lg = np.array([float(log_target(np.array([g]))) for g in grid])
    lg -= lg.max()
    w = np.exp(lg)
    Z = _trapz(w, grid)
    w = w / Z
    mean = _trapz(grid * w, grid)
    var = _trapz((grid - mean) ** 2 * w, grid)
    return mean, float(np.sqrt(var)), w
