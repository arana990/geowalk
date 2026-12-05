"""Helmholtz / coeficiente complexo (Δu = V·u + f, V∈ℂ) — M1 expoente complexo (v0.3).

Generaliza screened.py para V complexo: V=-k² dá Helmholtz oscilatório (campo de
onda, P3); V complexo dá meio com perda / magnetotelúrica (skin effect k²=iωμσ,
P11). O peso de sobrevivência é a MESMA fórmula, σ=√V complexo:

    w = √V·R / sinh(√V·R)        (para V=-k²: w = kR/sin(kR), oscilatório)

RESSALVA VIVA — variância: w diverge quando |√V|·R → nπ (meia onda por passo). É
físico (autovalor de Dirichlet: o PVC de Helmholtz é mal-posto na ressonância do
domínio, nenhum método funciona), não falha do método. Regime tratável:
sub-ressonante (k·diâmetro < π, ou uma profundidade pelicular), com r_cap mantendo
|√V|R pequeno por passo. A variância cresce com a frequência — MEDIDA, não mascarada.
Sem redução de variância avançada nesta versão (C23, pós-v0.3).

Módulo SEPARADO do screened.py de propósito (fronteira de honestidade: decaimento
limitado vs oscilatório variância-sensível). Ver
docs/superpowers/specs/2026-08-02-m1-complex-helmholtz-design.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geowalk.wos import _sample_on_unit_sphere


@dataclass
class HelmholtzResult:
    """Estimativa complexa do PVC de Helmholtz/complexo num único ponto."""

    estimate: complex
    std_error: float          # sqrt(E|u-ū|²)/sqrt(N): variância total complexa
    n_paths: int
    contributions: np.ndarray  # complex

    def __repr__(self) -> str:
        return (f"HelmholtzResult(estimate={self.estimate:.6f}, "
                f"std_error={self.std_error:.2e}, n_paths={self.n_paths})")


def _weight_complex(Vk: complex, R: float) -> complex:
    """√V·R/sinh(√V·R) com √V complexo; limite √V→0 é 1. Diverge em √V·R = inπ."""
    a = np.sqrt(complex(Vk)) * R
    if abs(a) < 1e-8:
        return 1.0 + 0j
    return a / np.sinh(a)


def solve_point_helmholtz(x0, domain, rng, V, f=None,
                          n_paths: int = 10_000, eps: float = 1e-4,
                          r_cap=None, max_steps: int = 10_000) -> HelmholtzResult:
    """Estima u(x0) para Δu = V·u + f (V complexo), por WoS com peso complexo.

    Parameters iguais a screened.solve_point_screened, EXCETO que V (e portanto a
    estimativa, a fonte e as contribuições) são complexos. `boundary_value` do
    domínio deve retornar complexo. `r_cap` controla o viés de passo E a
    estabilidade perto da ressonância (mantém |√V|R pequeno por passo).
    """
    x0 = np.asarray(x0, dtype=float)
    assert x0.shape[0] == 3, "helmholtz.py is 3D-only"
    contributions = np.empty(n_paths, dtype=complex)

    # ponytail: laço duplicado de screened.solve_point_screened de propósito --
    # dtype complexo e a ressalva de variância são preocupações distintas do
    # caminho real (decaimento). Manter os dois separados protege a validação do
    # motor de produção. Os helpers (esfera, Green) são reusados.
    for i in range(n_paths):
        x = x0.copy()
        survival = 1.0 + 0j
        source_acc = 0.0 + 0j
        for _ in range(max_steps):
            R = domain.dist_to_boundary(x)
            if R <= eps:
                p = domain.project(x)
                contributions[i] = survival * complex(domain.boundary_value(p)) - source_acc
                break
            if r_cap is not None and R > r_cap:
                R = r_cap
            Vk = complex(V(x))
            if f is not None:
                u = rng.random()
                r = R * u ** (1.0 / 3.0)
                y = x + r * _sample_on_unit_sphere(rng, 3)
                green_vol = (R * R / 3.0) * (R / r - 1.0)   # Green de Laplace da bola
                source_acc += survival * green_vol * complex(f(y))
            survival *= _weight_complex(Vk, R)
            x = x + R * _sample_on_unit_sphere(rng, 3)
        else:
            p = domain.project(x)
            contributions[i] = survival * complex(domain.boundary_value(p)) - source_acc

    mean = complex(contributions.mean())
    std_err = float(np.std(contributions, ddof=1) / np.sqrt(n_paths))
    return HelmholtzResult(mean, std_err, n_paths, contributions)


def solve_point_helmholtz_cv(x0, domain, rng, V, V0, u0_x0,
                             n_paths: int = 10_000, eps: float = 1e-4,
                             r_cap=None, max_steps: int = 10_000) -> HelmholtzResult:
    """Como solve_point_helmholtz, com REDUÇÃO DE VARIÂNCIA por variável de controle.

    Primeira técnica de VR do M1 complexo (C23). Controle: o problema de coeficiente
    CONSTANTE V0, cuja solução u0(x0) é conhecida em forma fechada (bola/camadas). Nos
    mesmos passeios, acumula o peso da referência W0; como W0 percorre o mesmo caminho,
    captura de graça a variância de contagem-de-passos, e o resíduo depende só de
    V(x)-V0. Estimador: û_cv = X̄ − β(X̄0 − u0_x0), β ótimo complexo.

    HONESTO: homogêneo (f=0); reduz a variância no regime de CONTRASTE FRACO (V≈V0).
    NÃO resolve a ressonância nem o contraste forte em alta frequência (fase geral).

    Parameters
    ----------
    V0 : complex
        Coeficiente constante de referência (p.ex. V(x0)).
    u0_x0 : complex
        Valor exato da solução de referência em x0 (= E[X0]).
    """
    x0 = np.asarray(x0, dtype=float)
    assert x0.shape[0] == 3, "helmholtz.py is 3D-only"
    V0 = complex(V0)
    X = np.empty(n_paths, dtype=complex)     # g·W   (problema V(x))
    X0 = np.empty(n_paths, dtype=complex)    # g·W0  (referência V0)

    for i in range(n_paths):
        x = x0.copy()
        survival = 1.0 + 0j
        survival0 = 1.0 + 0j
        for _ in range(max_steps):
            R = domain.dist_to_boundary(x)
            if R <= eps:
                g = complex(domain.boundary_value(domain.project(x)))
                X[i] = survival * g
                X0[i] = survival0 * g
                break
            if r_cap is not None and R > r_cap:
                R = r_cap
            survival *= _weight_complex(complex(V(x)), R)
            survival0 *= _weight_complex(V0, R)
            x = x + R * _sample_on_unit_sphere(rng, 3)
        else:
            g = complex(domain.boundary_value(domain.project(x)))
            X[i] = survival * g
            X0[i] = survival0 * g

    Xbar = X.mean()
    X0bar = X0.mean()
    dX0 = X0 - X0bar
    denom = float(np.sum(np.abs(dX0) ** 2))
    beta = complex(np.sum(np.conj(dX0) * (X - Xbar)) / denom) if denom > 0 else 0.0 + 0j
    contributions = X - beta * (X0 - u0_x0)
    estimate = complex(contributions.mean())
    std_err = float(np.std(contributions, ddof=1) / np.sqrt(n_paths))
    return HelmholtzResult(estimate, std_err, n_paths, contributions)
