"""M3b — covariância entre ESTIMADORES de um campo determinístico, por
trajetórias acopladas (números aleatórios comuns / CRN).

Camada de orquestração sobre o WoS (`wos.py`) — sem solver novo, sem motor
alterado. Reusa o protocolo `Domain` (dist_to_boundary/project) e a mecânica de
salto; a novidade é só travar o `rng` ENTRE passeios e aplicar estatística
(`np.cov`).

O que "covariância" significa aqui (a armadilha do módulo)
----------------------------------------------------------
O campo `u` é DETERMINÍSTICO: `u(x_a)` e `u(x_b)` são números, e a covariância de
dois números é zero. Não há campo aleatório. O que M3b estima é a covariância
entre os ESTIMADORES de Monte Carlo `Û(x_a), Û(x_b)` — variáveis aleatórias
porque são funções do `rng`. Com aleatoriedade INDEPENDENTE essa covariância é
nula; com aleatoriedade ACOPLADA (a mesma corrente de direções alimenta todos os
passeios) os estimadores ficam correlacionados e a covariância deixa de ser nula.
É esse objeto NUMÉRICO, induzido pelo acoplamento, que se mede aqui.

**M3b NÃO é M3a.** M3a *amostra* um meio aleatório ao longo da trajetória (o
campo é estocástico; a covariância é uma propriedade física da lei do campo).
M3b *acopla* passeios sobre um campo FIXO e extrai a covariância entre os
estimadores. Mecanismos distintos, sem implementação compartilhada. NUNCA vender
o resultado daqui como "covariância do potencial" — isso seria M3a.

Verdade fechada (extensão harmônica de produtos)
------------------------------------------------
Para dois funcionais de fronteira g_a, g_b lidos no MESMO ponto de saída X_τ de
um passeio partindo de x (i.e. pontos de partida coincidentes → passeios
idênticos sob CRN),

    S_ab(x) = h[g_a·g_b](x) − h[g_a](x)·h[g_b](x),

onde h[·] é a extensão harmônica na bola (Δv=0, v=· na esfera). Instâncias:
g_a=x₁, g_b=x₁² em x=(0.5,0,0) → 0.10 exato; diagonal g=x₁ no centro → 1/3.

Convenção de fator N (confundir é erro de fator N)
--------------------------------------------------
`cov` é a covariância POR-TRAJETÓRIA S (= `np.cov`, ddof=1, não-enviesada). A
covariância entre os ESTIMADORES é Σ = S/N (`estimator_cov`); a variância de um
contraste a^T Û é a^T S a / N (`contrast_variance`).

O risco honesto (§2 do design): S é uma covariância AMOSTRAL — sua própria
variância escala como (momentos de 4ª ordem)/N. Para contribuições rugosas S é
ruidoso; `cov_bootstrap` mede essa barra reamostrando as N linhas (não re-roda
passeios). Não há barra nativa "de graça" para a covariância como há para a média.

Ver docs/superpowers/specs/2026-08-02-m3b-coupled-paths-design.md (leitura A).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geowalk.wos import _sample_on_unit_sphere_batch


@dataclass
class CovarianceResult:
    """Covariância entre os estimadores acoplados de K funcionais lineares."""

    cov: np.ndarray            # S (K,K): covariância POR-TRAJETÓRIA (ddof=1)
    means: np.ndarray          # (K,): estimativas u_i = E[C_i]
    n_paths: int
    contributions: np.ndarray  # (N,K): contribuições acopladas (p/ bootstrap/diagnóstico)

    @property
    def estimator_cov(self) -> np.ndarray:
        """Σ = S / N — a covariância entre os ESTIMADORES (o que se propaga)."""
        return self.cov / self.n_paths

    def contrast_variance(self, a) -> float:
        """Var[a^T Û] = a^T S a / N para um contraste linear a."""
        a = np.asarray(a, dtype=float)
        return float(a @ self.cov @ a) / self.n_paths

    def __repr__(self) -> str:
        return (f"CovarianceResult(K={self.cov.shape[0]}, "
                f"n_paths={self.n_paths}, means={np.array2string(self.means, precision=4)})")


def _coupled_walk(starts: np.ndarray, domain, rng, n_paths: int,
                  eps: float, max_steps: int) -> np.ndarray:
    """K passeios em passo travado (CRN de direção) por trajetória.

    Em cada passo sorteia-se UMA direção unitária por trajetória, compartilhada
    entre os K passeios ativos daquela trajetória; cada passeio escala pelo seu
    próprio raio da maior esfera vazia. Passeios de partidas idênticas ficam
    bit-idênticos (correlação 1); à medida que as partidas divergem, decorrelacionam
    mas seguem positivamente correlacionados. Quem já parou ignora as direções seguintes.

    Retorna os pontos de saída, forma (n_paths, K, dim).
    """
    K, dim = starts.shape
    x = np.tile(starts, (n_paths, 1, 1))          # (N, K, dim)
    done = np.zeros((n_paths, K), dtype=bool)
    exit_pts = np.zeros((n_paths, K, dim))
    for _ in range(max_steps):
        r = domain.dist_to_boundary(x)            # (N, K)
        newly = (~done) & (r <= eps)
        if newly.any():
            exit_pts[newly] = domain.project(x[newly])
            done |= newly
        if done.all():
            break
        # UMA direção por trajetória, reusada pelos K passeios ativos (o CRN).
        xi = _sample_on_unit_sphere_batch(rng, n_paths, dim)   # (N, dim)
        step = r[..., None] * xi[:, None, :]      # (N, K, dim)
        move = ~done
        x[move] = x[move] + step[move]
    else:
        rem = ~done                                # não convergiu: lê na projeção
        if rem.any():
            exit_pts[rem] = domain.project(x[rem])
    return exit_pts


def solve_covariance(points, domain, rng, functionals,
                     n_paths: int = 10_000, eps: float = 1e-4,
                     max_steps: int = 10_000) -> CovarianceResult:
    """Cov entre os ESTIMADORES de K funcionais de um campo DETERMINÍSTICO,
    induzida por CRN. NÃO é covariância de um campo aleatório (isso é M3a).

    Parameters
    ----------
    points : array (dim,) ou (K, dim)
        Ponto(s) de partida. Um único ponto → todos os K passeios partem dele e,
        sob CRN, são idênticos: é o modo "passeio único, K leituras de fronteira"
        (verdade fechada limpa). K pontos → um passeio por ponto sob direções
        compartilhadas (a matriz multi-ponto Cov[Û(x_i), Û(x_j)]).
    domain : Domain
        Mesmo protocolo do WoS (`dist_to_boundary`, `project`). Nenhum tipo novo.
    rng : numpy.random.Generator
        Gerador explícito (mesma semente ⇒ resultado bit-idêntico).
    functionals : lista de K callables
        Cada `func(P)` lê um LOTE de pontos de fronteira, forma (M, dim), e devolve
        (M,) — idioma de último eixo `p[..., k]` do resto do pacote. No modo de
        passeio único, os K funcionais leem o MESMO X_τ (g_a, g_b, ...).
    n_paths, eps, max_steps
        Como no WoS.

    Returns
    -------
    CovarianceResult
        `cov` = S por-trajetória (ddof=1); `estimator_cov` = S/N.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points[None, :]
    K = len(functionals)
    if points.shape[0] == 1 and K > 1:
        starts = np.repeat(points, K, axis=0)     # partida compartilhada → CRN idêntico
    elif points.shape[0] == K:
        starts = points
    else:
        raise ValueError(
            f"points tem {points.shape[0]} linha(s) mas há {K} funcionais; "
            "passe um ponto de partida compartilhado ou um por funcional")

    exit_pts = _coupled_walk(starts, domain, rng, n_paths, eps, max_steps)
    C = np.empty((n_paths, K))
    for i, func in enumerate(functionals):
        C[:, i] = np.asarray(func(exit_pts[:, i, :]), dtype=float)

    S = np.atleast_2d(np.cov(C, rowvar=False, ddof=1))
    means = C.mean(axis=0)
    return CovarianceResult(S, means, n_paths, C)


def cov_bootstrap(result: CovarianceResult, rng, B: int = 1000) -> np.ndarray:
    """Barra (std) da covariância POR-TRAJETÓRIA por bootstrap das N linhas.

    Reamostra as N trajetórias (colunas acopladas juntas) B vezes e recalcula
    `np.cov`; devolve o desvio-padrão entre réplicas, forma (K,K). É a única barra
    honesta para S — a variância de S escala como (4º momento)/N e não vem de graça
    como a barra da média. NÃO re-roda passeios (barato). Para a barra de Σ=S/N,
    divida por N; para a de um contraste a^T S a / N, propague a^T (·) a.
    """
    C = result.contributions
    N, K = C.shape
    covs = np.empty((B, K, K))
    for b in range(B):
        idx = rng.integers(0, N, N)
        covs[b] = np.atleast_2d(np.cov(C[idx], rowvar=False, ddof=1))
    return covs.std(axis=0, ddof=1)
