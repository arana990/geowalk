"""Observáveis de trajetória: ocupação como quantidade de primeira classe (M4, v0.2).

Funcionais do caminho browniano de x até a saída, expostos como observáveis
nomeados em vez de PVCs com o dado abusado como peso. Fecha a correção C24 do
programa (o tempo local existia só como subproduto interno). NÃO é solver novo:
cada observável reusa um motor já validado.

  occupation_volumetric  E^x[∫_0^τ φ(X_s) ds]              -> screened.py (M1)
  local_time_boundary    E^x[∫_0^τ e^{-∫c dL} ψ(X_s) dL]   -> reflected.py (Robin)

As sensibilidades do M4 (Bismut–Elworthy–Li, Malliavin) são v0.7, fora daqui.

Contrato dos pesos φ, ψ: callables com broadcasting no último eixo (idioma
`x[..., k]` do sphere.py), de modo a valerem tanto para um ponto (3,) — motor
escalar do screened — quanto para um lote (M, 3) — motor em lote do robin.
`region_indicator` constrói um peso desses a partir de um predicado.

Ver docs/superpowers/specs/2026-08-02-m4-occupation-observables-design.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geowalk.screened import solve_point_screened
from geowalk.reflected import solve_point_robin


@dataclass
class ObservableResult:
    """Estimativa de um observável de trajetória num único ponto."""

    estimate: float
    std_error: float
    n_paths: int
    contributions: np.ndarray

    def __repr__(self) -> str:
        return (f"ObservableResult(estimate={self.estimate:.6f}, "
                f"std_error={self.std_error:.2e}, n_paths={self.n_paths})")


def region_indicator(pred):
    """Peso de região: retorna um callable x -> 1.0 dentro de A, 0.0 fora.

    `pred` é um predicado com broadcasting no último eixo, p.ex.
    `lambda x: x[..., 2] > 0`. O callable resultante vale escalar e em lote.
    """
    def phi(x):
        return np.where(pred(x), 1.0, 0.0)
    return phi


class _ZeroBoundary:
    """Adapta uma geometria (dist/project) ao protocolo WoS com fronteira nula."""

    def __init__(self, geom):
        self._g = geom

    def dist_to_boundary(self, x):
        return self._g.dist_to_boundary(x)

    def project(self, x):
        return self._g.project(x)

    def boundary_value(self, p):
        return 0.0


class _LocalTimeDomain:
    """Adapta uma geometria de reflexão ao protocolo de Robin com robin_f=ψ, c fixo."""

    def __init__(self, geom, psi, c):
        self._g = geom
        self._psi = psi
        self.robin_coefficient = float(c)

    def dist_to_boundary(self, x):
        return self._g.dist_to_boundary(x)

    def project(self, x):
        return self._g.project(x)

    def reflect(self, x):
        return self._g.reflect(x)

    def reflection_normal_component(self, p):
        return self._g.reflection_normal_component(p)

    def robin_f(self, p):
        return self._psi(p)


def occupation_volumetric(x0, domain, rng, phi,
                          n_paths: int = 10_000, eps: float = 1e-4,
                          r_cap=None, max_steps: int = 10_000) -> ObservableResult:
    """E^x[∫_0^τ φ(X_s) ds], o tempo de ocupação (residência) ponderado por φ.

    Resolve Δw = -φ, w=0 em ∂Ω, via screened (M1) com fronteira nula, V=0, f=-φ;
    a estimativa devolvida é +E[∫φ ds]. `domain` expõe o protocolo WoS
    (dist_to_boundary, project). φ ≥ 0 tipicamente (indicador de região, densidade);
    `r_cap` é o botão de viés herdado do M1 (exato para φ, V constantes).
    """
    adapter = _ZeroBoundary(domain)
    r = solve_point_screened(
        x0, adapter, rng, V=lambda x: 0.0, f=lambda x: -phi(x),
        n_paths=n_paths, eps=eps, r_cap=r_cap, max_steps=max_steps,
    )
    return ObservableResult(r.estimate, r.std_error, r.n_paths, r.contributions)


def local_time_boundary(x0, domain, rng, psi, c,
                        n_paths: int = 10_000, dx: float = 1e-2,
                        eps=None, max_steps: int = 100_000) -> ObservableResult:
    """E^x[∫_0^τ e^{-∫c dL} ψ(X_s) dL_s], o local time de fronteira (descontado).

    c > 0 OBRIGATÓRIO: o desconto e^{-∫c dL} é o que torna o observável finito
    (L_∞=∞ em domínio compacto). Resolve via reflected (Robin) com
    robin_coefficient=c, robin_f=ψ. `domain` expõe o protocolo de reflexão
    (dist_to_boundary, project, reflect, reflection_normal_component). Herda o
    viés de faixa dx/eps (~0,5% calibrado) — NÃO reportar como acurácia exata.
    """
    if not c > 0:
        raise ValueError("local_time_boundary exige c > 0 (o desconto torna o "
                         "observável finito; L_∞=∞ em domínio compacto)")
    adapter = _LocalTimeDomain(domain, psi, c)
    r = solve_point_robin(
        x0, adapter, rng, n_paths=n_paths, dx=dx, eps=eps, max_steps=max_steps,
    )
    return ObservableResult(r.estimate, r.std_error, r.n_paths, r.contributions)
