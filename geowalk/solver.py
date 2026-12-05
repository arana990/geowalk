"""
Interface abstrata PVCSolver (Passo 4).

Todo solver do Problema de Valor de Contorno implementa o MESMO contrato,
definido pelo ESTIMANDO (valores nos pontos pedidos, reprodutivel, com incerteza
opcional), nao pela mecanica (caminhos, malha, rede). E' o aparato que a
invariante #3 pede: metodos futuros (colocacao de referencia, Galerkin neural,
transporte otimo) plugam aqui e herdam a validacao/comparacao.

Principios (da analise de design):
- LOTE de pontos: `points` e' (M, dim); M=1 e' o caso pontual. Metodos
  amortizados (colocacao, neural) ajustam uma vez e avaliam todos os pontos --
  uma interface pontual fossilizaria contra isso e distorceria a comparacao.
- Esforco no CONSTRUTOR (n_paths, dx, ...), nao em `solve`. `n_evaluations` e'
  DIAGNOSTICO interno, nao moeda comum entre metodos.
- `std_errors` OPCIONAL (None para metodos classicos sem barra nativa).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np

from geowalk.exterior import (KelvinDirichletExterior,
                                       KelvinNormalNeumannExact,
                                       KelvinNormalNeumannExactGraph,
                                       KelvinObliqueNeumann)
from geowalk.reflected import solve_point_robin
from geowalk.wos import solve_point
from geowalk.wos_stars_graph import solve_point_robin_inscribed


@dataclass
class Estimate:
    """Resultado de um solver do PVC em M pontos (contrato comum)."""

    values: np.ndarray                 # (M,) valor estimado em cada ponto
    std_errors: Optional[np.ndarray]   # (M,) incerteza nativa; None se nao houver
    n_evaluations: int                 # custo interno TOTAL (diagnostico, NAO moeda comum)
    info: dict = field(default_factory=dict)   # diagnosticos especificos do metodo


class PVCSolver(Protocol):
    """Contrato: resolver o PVC nos pontos pedidos, reprodutivel."""

    def solve(self, points: np.ndarray, rng: np.random.Generator) -> Estimate:
        """points: (M, dim) (M=1 e' pontual). Retorna Estimate com values (M,)."""


def _as_points(points: np.ndarray) -> np.ndarray:
    """Normaliza (dim,) -> (1, dim); mantem (M, dim)."""
    return np.atleast_2d(np.asarray(points, dtype=float))


class BrownianDirichlet:
    """Solver browniano do Dirichlet interior (walk-on-spheres)."""

    def __init__(self, domain, n_paths: int = 10_000, eps: float = 1e-4,
                 max_steps: int = 10_000):
        self.domain = domain
        self.n_paths = n_paths
        self.eps = eps
        self.max_steps = max_steps

    def solve(self, points: np.ndarray, rng: np.random.Generator) -> Estimate:
        pts = _as_points(points)
        vals, ses, nev = [], [], 0
        for x0 in pts:
            res = solve_point(x0, self.domain, rng, n_paths=self.n_paths,
                              eps=self.eps, max_steps=self.max_steps)
            vals.append(res.estimate)
            ses.append(res.std_error)
            nev += res.n_paths
        return Estimate(np.array(vals), np.array(ses), nev, info={})


class BrownianRobin:
    """Solver browniano do Robin interior (reflexao normal/obliqua + local time)."""

    def __init__(self, domain, n_paths: int = 10_000, dx: float = 1e-2,
                 eps=None, max_steps: int = 100_000):
        self.domain = domain
        self.n_paths = n_paths
        self.dx = dx
        self.eps = eps
        self.max_steps = max_steps

    def solve(self, points: np.ndarray, rng: np.random.Generator) -> Estimate:
        pts = _as_points(points)
        vals, ses, nev, fracs = [], [], 0, []
        for x0 in pts:
            res = solve_point_robin(x0, self.domain, rng, n_paths=self.n_paths,
                                    dx=self.dx, eps=self.eps, max_steps=self.max_steps)
            vals.append(res.estimate)
            ses.append(res.std_error)
            nev += res.n_paths
            fracs.append(res.frac_truncated)
        info = {"frac_truncated_max": float(max(fracs)),
                "frac_truncated_mean": float(np.mean(fracs))}
        return Estimate(np.array(vals), np.array(ses), nev, info=info)


class WoStarsRobin:
    """Adaptador PVCSolver do motor de reflexao exata (walk-on-stars). Primeiro
    consumidor de mecanismo genuinamente diferente da interface -- envolve
    wos_stars.solve_point_robin_exact INTOCADO."""

    def __init__(self, domain, n_paths: int = 10000, eps: float = 1e-3,
                 max_steps: int = 10000):
        self.domain = domain
        self.n_paths = n_paths
        self.eps = eps
        self.max_steps = max_steps

    def solve(self, points: np.ndarray, rng: np.random.Generator) -> Estimate:
        from geowalk.wos_stars import solve_point_robin_exact
        pts = _as_points(points)
        vals, ses, nev, fts = [], [], 0, []
        for p in pts:
            res = solve_point_robin_exact(p, self.domain, rng, n_paths=self.n_paths,
                                          eps=self.eps, max_steps=self.max_steps)
            vals.append(res.estimate)
            ses.append(res.std_error)
            nev += res.n_paths
            fts.append(res.frac_truncated)
        info = {"frac_truncated_max": float(max(fts)),
                "frac_truncated_mean": float(np.mean(fts))}
        return Estimate(np.array(vals), np.array(ses), nev, info=info)


class KelvinExteriorDirichlet:
    """Solver browniano do Dirichlet EXTERIOR via Kelvin (Passo 3.5a)."""

    def __init__(self, interior_domain, radius: float = 1.0, n_paths: int = 10_000,
                 eps: float = 1e-4, max_steps: int = 10_000):
        self._k = KelvinDirichletExterior(interior_domain, radius)
        self.n_paths = n_paths
        self.eps = eps
        self.max_steps = max_steps

    def solve(self, points: np.ndarray, rng: np.random.Generator) -> Estimate:
        pts = _as_points(points)
        vals, ses, nev = [], [], 0
        for x0 in pts:
            res = self._k.solve(x0, rng, n_paths=self.n_paths, eps=self.eps,
                                max_steps=self.max_steps)
            vals.append(res.estimate)
            ses.append(res.std_error)
            nev += res.n_paths
        return Estimate(np.array(vals), np.array(ses), nev, info={})


class KelvinExteriorOblique:
    """Solver browniano do Neumann obliquo c=0 EXTERIOR via Kelvin (Passo 3.5b)."""

    def __init__(self, interior_domain, radius: float = 1.0, n_paths: int = 10_000,
                 dx: float = 1e-2, eps=None, max_steps: int = 100_000):
        self._k = KelvinObliqueNeumann(interior_domain, radius)
        self.n_paths = n_paths
        self.dx = dx
        self.eps = eps
        self.max_steps = max_steps

    def solve(self, points: np.ndarray, rng: np.random.Generator) -> Estimate:
        pts = _as_points(points)
        vals, ses, nev, fracs = [], [], 0, []
        for x0 in pts:
            res = self._k.solve(x0, rng, n_paths=self.n_paths, dx=self.dx,
                                eps=self.eps, max_steps=self.max_steps)
            vals.append(res.estimate)
            ses.append(res.std_error)
            nev += res.n_paths
            fracs.append(res.frac_truncated)
        info = {"frac_truncated_max": float(max(fracs)),
                "frac_truncated_mean": float(np.mean(fracs))}
        return Estimate(np.array(vals), np.array(ses), nev, info=info)


class KelvinExteriorNeumannExact:
    """Solver do Neumann NORMAL c=0 EXTERIOR pelo motor EXATO (walk-on-stars) via
    Kelvin. Sem faixa-eps -> sem vies O(eps). So theta=0 (reflexao normal)."""

    def __init__(self, interior_domain, radius: float = 1.0, n_paths: int = 10_000,
                 eps: float = 1e-3, max_steps: int = 10_000):
        self._k = KelvinNormalNeumannExact(interior_domain, radius)
        self.n_paths = n_paths
        self.eps = eps
        self.max_steps = max_steps

    def solve(self, points: np.ndarray, rng: np.random.Generator) -> Estimate:
        pts = _as_points(points)
        vals, ses, nev, fts, ctb = [], [], 0, [], []
        for x0 in pts:
            res = self._k.solve(x0, rng, n_paths=self.n_paths, eps=self.eps,
                                max_steps=self.max_steps)
            vals.append(res.estimate)
            ses.append(res.std_error)
            nev += res.n_paths
            fts.append(res.frac_truncated)
            ctb.append(res.contributions)
        # "contributions" (M, n_paths): as contribuicoes POR TRAJETORIA, que o motor
        # ja calcula e que este adaptador antes descartava. Sao o insumo de comparacoes
        # PAREADAS: como o fluxo do rng em wos_stars NAO depende do dado de contorno
        # (roleta e sorteios dependem so de c e da geometria), duas rodadas com a mesma
        # semente percorrem as MESMAS trajetorias -> a barra da DIFERENCA e'
        # std(contribs_A - contribs_B)/sqrt(N), MUITO menor que as barras individuais.
        # Sem isto nao se distingue "curva plana" de "ruido demais para ver" (I1 do
        # parecer, experiments/neff_sweep.py). Referencia ao array que ja existe --
        # nao ha copia nem custo; info e' o saco de diagnosticos do metodo.
        info = {"frac_truncated_max": float(max(fts)),
                "frac_truncated_mean": float(np.mean(fts)),
                "contributions": np.asarray(ctb)}
        return Estimate(np.array(vals), np.array(ses), nev, info=info)


class KelvinExteriorNeumannExactGraph:
    """Solver do Neumann NORMAL c=0 EXTERIOR pelo motor de GRAFO (bola inscrita
    sobre o esferoide oblato, `wos_stars_graph.solve_point_robin_inscribed`) via
    Kelvin. Espelha `KelvinExteriorNeumannExact` (:179) byte a byte na
    estrutura -- mesmo lote-sobre-pontos, mesma construcao de Estimate, mesma
    coleta de `contributions` p/ comparacao PAREADA -- trocando so' o motor
    exato da bola pelo motor de grafo (`KelvinNormalNeumannExactGraph`,
    geowalk.exterior), que ja' devolve WoStarsResult com barra nativa
    (std_error) igual ao motor exato.

    `motor` : motor interior injetavel, repassado a KelvinNormalNeumannExactGraph.
    None (default) usa o escalar `solve_point_robin_inscribed`, que aceita
    `ray_intersect` pluggable; `solve_point_robin_inscribed_batched` avanca os
    caminhos em lote (~5,5x mais rapido na geometria de marco, medido em
    2026-08-08). O limiar `eps_abs` deste construtor chega ao motor com o nome
    que ELE usa (`eps_abs` no escalar, `eps` no lote) -- mesma grandeza.
    """

    def __init__(self, interior_domain, radius: Optional[float] = None, n_paths: int = 10_000,
                 eps_abs: float = 1e-3, max_steps: int = 10_000, motor=None):
        self._k = KelvinNormalNeumannExactGraph(interior_domain, radius)
        self.n_paths = n_paths
        self.eps_abs = eps_abs
        self.max_steps = max_steps
        self.motor = motor          # None => o default do motor de grafo (escalar)

    def solve(self, points: np.ndarray, rng: np.random.Generator) -> Estimate:
        pts = _as_points(points)
        # O limiar de troca interior->fronteira tem NOMES diferentes nos dois motores
        # (`eps_abs` no escalar, `eps` no de lote) para a MESMA grandeza. Le-se da
        # assinatura em vez de comparar identidade de funcao: comparar identidade
        # passaria o nome errado, calado, para qualquer terceiro motor.
        alvo = self.motor if self.motor is not None else solve_point_robin_inscribed
        nome = "eps_abs" if "eps_abs" in inspect.signature(alvo).parameters else "eps"
        kw = {nome: self.eps_abs, "max_steps": self.max_steps}
        if self.motor is not None:
            kw["motor"] = self.motor
        vals, ses, nev, fts, ctb = [], [], 0, [], []
        for x0 in pts:
            res = self._k.solve(x0, rng, n_paths=self.n_paths, **kw)
            vals.append(res.estimate)
            ses.append(res.std_error)
            nev += res.n_paths
            fts.append(res.frac_truncated)
            ctb.append(res.contributions)
        # mesma nota de KelvinExteriorNeumannExact (:201): "contributions" e o
        # insumo de comparacoes PAREADAS entre metodos com a MESMA semente.
        info = {"frac_truncated_max": float(max(fts)),
                "frac_truncated_mean": float(np.mean(fts)),
                "contributions": np.asarray(ctb)}
        return Estimate(np.array(vals), np.array(ses), nev, info=info)


def validate_against_truth(solver: PVCSolver, points: np.ndarray,
                           truths: np.ndarray, rng: np.random.Generator,
                           k: float = 4.0, tol_abs=None) -> dict:
    """
    Roda um solver nos pontos e compara com a verdade fechada. Aparato de
    validacao compartilhado (invariante #3) e esqueleto do benchmark do Colorado.
    Metrica comum = erro-contra-verdade (vies/RMS); a barra nativa entra como
    honestidade (cobertura |erro| < k*std_error, por ponto). Metodos sem barra
    (std_errors=None) exigem tol_abs.
    """
    pts = _as_points(points)
    truths = np.asarray(truths, dtype=float)
    est = solver.solve(pts, rng)
    diffs = est.values - truths
    errors = np.abs(diffs)
    if est.std_errors is None:
        if tol_abs is None:
            raise ValueError("solver sem barra de erro nativa: forneca tol_abs")
        ok = errors < tol_abs
    else:
        ok = errors < k * est.std_errors
    return {"ok": ok,
            "rms": float(np.sqrt(np.mean(diffs ** 2))),
            "bias": float(np.mean(diffs)),
            "estimate": est}
