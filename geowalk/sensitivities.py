"""Spatial gradient ∇u(x) of the interior Dirichlet-Laplace BVP by
Bismut–Elworthy–Li (BEL) on the FIRST walk-on-spheres sphere.

M4 of the program (programa_metodos_estocasticos_trajetoria.md), sensitivity
part, first cut: the SPATIAL GRADIENT only. Parameter sensitivity ∂_θ u is
deferred to a later stage (spec Fork A / §2.3).

Why this works (the maths, spec §2.1–2.2)
------------------------------------------
The value engine (geowalk.wos) estimates u(x)=E^x[g(X_τ)] (Kakutani). We want
∇u(x) WITHOUT meshing and WITHOUT differentiating the datum g. BEL moves the
derivative off the (possibly rough) datum onto a smooth, deterministic
stochastic weight — the Malliavin integration-by-parts weight.

Specialise BEL to the first WoS sphere, where the weight is closed-form and
coincides with what WoS already samples. For u harmonic, the Poisson kernel of
the ball B(x,R) gives, for ANY fixed R ≤ R0 (d=3):

    u(x)      = E_ω[ u(x + R ω) ]
    ∇u(x) = (d/R) · E_ω[ u(x + R ω) · ω ],   ω uniform on S^{d-1}.

(Check with u = a·x: E[(a·ω)ω] = a/d, so the right side returns a.) The weight
H = (d/R) ω is exactly ∇_x log of the (uniform-on-sphere) first-jump density —
the SCORE of the first step; this is Elworthy–Li for exiting one ball.

Choose R = R0 = dist(x, ∂Ω), the real radius of the first WoS sphere. It is
deterministic given x (so plugging it in is legitimate) and, since H ∝ 1/R, it
MINIMISES variance. Using u(x + R0 ω0) = E[g(X_τ) | ω0] (Markov):

    ∇u(x) = (3/R0) · E[ g(X_τ) · ω0 ]

where ω0 is the first jump direction and X_τ the exit point of the SAME WoS
walk. So one pass of walks returns u(x) AND ∇u(x): run the ordinary walks; per
walk record ω0 and g(X_τ). Then û = mean(g) and ∇u = (3/R0)·mean(g·ω0). This is
not a new solver or a new trajectory — it re-weights each walk's contribution by
the Malliavin weight (3/R0)·ω0. It is BEL in its cheapest form.

Free control variate (spec §2.2). Since E[ω0]=0, for any constant c
∇u(x)=(3/R0)·E[(g(X_τ)−c)·ω0]: the constant part of g contributes nothing to a
gradient. Subtracting c=û(x) (the value estimate itself) cuts variance with no
bias. On by default.

Honest regime (spec Fork C / §7). The weight 3/R0 DIVERGES as x→∂Ω (R0→0), so
Var ~ R0^{-2}: this is an INTERIOR estimator, high-variance against the wall.
The native error bar measures MC noise only, never a common bias (CLAUDE.md §1).

See docs/superpowers/specs/2026-08-02-m4-sensitivities-design.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geowalk.wos import Domain, _sample_on_unit_sphere


@dataclass
class GradientResult:
    """Outcome of a ∇u(x0) estimate at a single point (BEL on the first sphere)."""

    estimate: np.ndarray        # ∇u(x0), shape (3,)
    std_error: np.ndarray       # per-component standard error, shape (3,)
    n_paths: int                # independent sample units (walk-pairs if antithetic)
    value_estimate: float       # û(x0) from the same pass — free
    contributions: np.ndarray   # (n_paths, 3): (3/R0)(g(Xτ)−c) ω0 per walk

    def __repr__(self) -> str:
        e = self.estimate
        return (f"GradientResult(estimate=[{e[0]:.4f}, {e[1]:.4f}, {e[2]:.4f}], "
                f"n_paths={self.n_paths})")


def _walk_to_exit(x, domain: Domain, rng, eps: float, max_steps: int) -> float:
    """One plain WoS walk from x to the boundary; return g(X_τ).

    Identical in law to geowalk.wos.solve_point's inner loop — the gradient piece
    is a re-weight layer over M0, not a new engine (spec §5, ponytail: no refactor
    of wos.py).
    """
    x = np.asarray(x, dtype=float).copy()
    for _ in range(max_steps):
        r = domain.dist_to_boundary(x)
        if r <= eps:
            return float(domain.boundary_value(domain.project(x)))
        x = x + r * _sample_on_unit_sphere(rng, 3)
    # Safety cap hit: read the datum at the projection anyway (as wos.py does).
    return float(domain.boundary_value(domain.project(x)))


@dataclass
class ParamSensitivityResult:
    """Sensibilidade ∂u/∂V0 do screened-Poisson homogêneo (killing constante), por
    score/Malliavin. `value` (=û) sai de graça da mesma passada."""

    value: float                 # û(x0)
    sensitivity: float           # ∂u/∂V0 (x0)
    value_std_error: float
    sensitivity_std_error: float
    n_paths: int

    def __repr__(self) -> str:
        return (f"ParamSensitivityResult(u={self.value:.5f}, "
                f"du/dV0={self.sensitivity:.5f}, n_paths={self.n_paths})")


def _score_step_V0(a: float, V0: float) -> float:
    """∂ln w/∂V0 de um passo do screened: (1 − a·coth(a))/(2V0), a=√V0·R.
    Forma sem cancelamento (o par 1/(2V0) se cancela); limite a→0 é −R²/6."""
    if a < 1e-3:
        return -(a * a / 3.0) / (2.0 * V0)     # 1 − a coth a ≈ −a²/3
    return (1.0 - a / np.tanh(a)) / (2.0 * V0)


def solve_parameter_sensitivity_V0(
    x0,
    domain: Domain,
    rng,
    V0: float,
    n_paths: int = 10_000,
    eps: float = 1e-4,
    r_cap=None,
    max_steps: int = 10_000,
) -> ParamSensitivityResult:
    """Sensibilidade a PARÂMETRO ∂u/∂V0 do screened-Poisson HOMOGÊNEO Δu=V0·u
    (killing CONSTANTE V0, dado g na fronteira), por score/Malliavin.

    u(x;V0)=E[g(X_τ)·W], W=∏_k w_k, w_k=√V0·R_k/sinh(√V0·R_k). Derivando o produto:
    ∂u/∂V0 = E[g(X_τ)·W·S], S=Σ_k ∂ln w_k/∂V0. Re-pesa as MESMAS caminhadas do
    screened pelo score acumulado S — uma passada dá (u, ∂u/∂V0). É a peça de
    sensibilidade a PARÂMETRO do M4 (a espacial ∇u está em solve_gradient); o
    mesmo padrão de re-peso, agora em V0 em vez do ponto de partida.

    Estimador de interior; o score S soma sobre os passos e infla a variância —
    ver a ressalva de variância do módulo. r_cap controla o viés de passo (como no
    M1). V0 > 0.
    """
    x0 = np.asarray(x0, dtype=float)
    assert x0.shape[0] == 3, "3D-only"
    assert V0 > 0.0, "V0 > 0 (killing)"
    sig = np.sqrt(V0)
    uc = np.empty(n_paths, dtype=float)
    dc = np.empty(n_paths, dtype=float)
    for i in range(n_paths):
        x = x0.copy()
        W = 1.0
        S = 0.0
        for _ in range(max_steps):
            R = domain.dist_to_boundary(x)
            if R <= eps:
                g = float(domain.boundary_value(domain.project(x)))
                uc[i] = W * g
                dc[i] = W * g * S
                break
            if r_cap is not None and R > r_cap:
                R = r_cap
            a = sig * R
            W *= a / np.sinh(a)
            S += _score_step_V0(a, V0)
            x = x + R * _sample_on_unit_sphere(rng, 3)
        else:
            g = float(domain.boundary_value(domain.project(x)))
            uc[i] = W * g
            dc[i] = W * g * S
    u = float(uc.mean())
    du = float(dc.mean())
    use = float(uc.std(ddof=1) / np.sqrt(n_paths))
    dse = float(dc.std(ddof=1) / np.sqrt(n_paths))
    return ParamSensitivityResult(u, du, use, dse, n_paths)


@dataclass
class LogLinearSensitivityResult:
    """(u, ∇_a u) do forward K=exp(2 a·x), por score/Malliavin. Uma passada dá os dois."""
    value: float
    grad: np.ndarray          # ∂u/∂a_i, shape (3,)
    value_std_error: float
    grad_std_error: np.ndarray
    n_paths: int


def solve_param_sensitivity_loglinear(
    x0, a, rng, n_paths: int = 10_000, eps: float = 1e-4,
    r_cap=None, max_steps: int = 10_000,
) -> LogLinearSensitivityResult:
    """Sensibilidade ∇_a u(x0) para  ∇·(K∇u)=0,  K(x)=exp(2 a·x).

    Liouville: v=√K·u resolve Δv=|a|²·v com dado v(p)=exp(-a·p); u(x0)=v(x0)·exp(-a·x0).
    v̂ = E[exp(-a·X_τ)·W], W=∏ w_k, w_k=â_k/sinh(â_k), â_k=|a|·R_k (screened homogêneo
    de solve_parameter_sensitivity_V0 com V0=|a|², dado exponencial em vez de g≡1).
    ∂u/∂a_i = -x0_i·u + exp(-a·x0)·E[exp(-a·X_τ)·W·(-X_τ_i + 2a_i·S)],
    S=Σ_k ∂ln w_k/∂V0 = score do M4 acumulado (V0=|a|²). Re-pesa as MESMAS caminhadas.
    Estimador de INTERIOR; S infla a variância (herda a ressalva do M4).

    ponytail: geometria da BOLA UNITÁRIA embutida inline (R=1−‖x‖, p=x/‖x‖) — este
    é um helper específico do forward log-linear e todos os chamadores usam a bola
    unitária. Se algum dia precisar de raio≠1 ou outro domínio, injete um `domain`
    como no `solve_parameter_sensitivity_V0`; hoje seria custo sem uso (YAGNI).
    """
    x0 = np.asarray(x0, dtype=float)
    a = np.asarray(a, dtype=float)
    assert x0.shape[0] == 3 and a.shape[0] == 3, "3D-only"
    V0 = float(a @ a)
    assert V0 > 0.0, "|a|>0"
    sig = np.sqrt(V0)
    pref = float(np.exp(-np.dot(a, x0)))          # exp(-a·x0)
    uc = np.empty(n_paths)                        # v̂ por caminhada (× pref = u)
    gc = np.empty((n_paths, 3))                   # ∂v̂/∂a_i por caminhada
    for k in range(n_paths):
        x = x0.copy()
        W = 1.0
        S = 0.0
        for _ in range(max_steps):     # teto de segurança (as demais caminhadas do módulo)
            R = 1.0 - float(np.linalg.norm(x))    # bola unitária: dist à fronteira
            if R <= eps:
                break
            Rw = r_cap if (r_cap is not None and R > r_cap) else R
            av = sig * Rw
            W *= av / np.sinh(av)
            S += _score_step_V0(av, V0)
            x = x + Rw * _sample_on_unit_sphere(rng, 3)
        p = x / float(np.linalg.norm(x))  # projeção na fronteira (ou no teto, se estourou)
        cu = float(np.exp(-np.dot(a, p))) * W
        uc[k] = cu
        gc[k] = cu * (-p + 2.0 * a * S)
    vhat = uc.mean()
    u = pref * float(vhat)
    grad = -x0 * u + pref * gc.mean(axis=0)
    use = pref * float(uc.std(ddof=1) / np.sqrt(n_paths))
    gse = pref * gc.std(axis=0, ddof=1) / np.sqrt(n_paths)
    return LogLinearSensitivityResult(u, grad, use, gse, n_paths)


def solve_gradient(
    x0,
    domain: Domain,
    rng,
    n_paths: int = 10_000,
    eps: float = 1e-4,
    max_steps: int = 10_000,
    control_variate: bool = True,
    antithetic: bool = False,
) -> GradientResult:
    """Estimate ∇u(x0) for the interior Dirichlet-Laplace BVP by BEL on the 1st sphere.

    ∇u(x0) = (3/R0)·E[(g(X_τ)−c)·ω0], with R0 = dist(x0, ∂Ω), ω0 the first jump
    direction, c = û(x0) when control_variate is on (E[ω0]=0 ⇒ no bias). Reuses
    the SAME WoS walk as the value estimate, so value_estimate comes for free.

    Parameters
    ----------
    x0 : array, shape (3,)
        Evaluation point, strictly inside the domain. High variance if x0→∂Ω
        (weight ∝ 1/R0 — see the module docstring / spec Fork C).
    domain : Domain
        Exposes dist_to_boundary(x), project(x), boundary_value(p) (geowalk.wos
        protocol).
    rng : numpy.random.Generator
        Explicit generator (fixed seed ⇒ bit-for-bit reproducible).
    n_paths : int
        Independent sample units. With antithetic each unit is a walk PAIR, so
        2·n_paths walks run.
    eps, max_steps :
        As in geowalk.wos.solve_point.
    control_variate : bool
        Subtract c=û(x0) (spec §2.2). Free variance reduction; unbiased.
    antithetic : bool
        Pair ω0 and −ω0 on the first direction (spec Fork C). Cancels the even
        part of g; c cancels automatically, so control_variate is moot here.

    Returns
    -------
    GradientResult
    """
    x0 = np.asarray(x0, dtype=float)
    assert x0.shape[0] == 3, "sensitivities.py is 3D-only (first cut)"
    R0 = float(domain.dist_to_boundary(x0))

    if antithetic:
        omegas = np.empty((n_paths, 3))
        g_plus = np.empty(n_paths)
        g_minus = np.empty(n_paths)
        for j in range(n_paths):
            w = _sample_on_unit_sphere(rng, 3)
            omegas[j] = w
            g_plus[j] = _walk_to_exit(x0 + R0 * w, domain, rng, eps, max_steps)
            g_minus[j] = _walk_to_exit(x0 - R0 * w, domain, rng, eps, max_steps)
        value = float(np.concatenate([g_plus, g_minus]).mean())
        # Antithetic average: (3/R0)·½[(g₊−c)ω + (g₋−c)(−ω)] = (3/R0)·½(g₊−g₋)ω.
        # The constant c drops out identically, so no control-variate term needed.
        contributions = (3.0 / R0) * (0.5 * (g_plus - g_minus))[:, None] * omegas
    else:
        omegas = np.empty((n_paths, 3))
        g = np.empty(n_paths)
        for j in range(n_paths):
            w = _sample_on_unit_sphere(rng, 3)
            omegas[j] = w
            g[j] = _walk_to_exit(x0 + R0 * w, domain, rng, eps, max_steps)
        value = float(g.mean())
        c = value if control_variate else 0.0
        contributions = (3.0 / R0) * ((g - c)[:, None] * omegas)

    n = contributions.shape[0]
    estimate = contributions.mean(axis=0)
    std_error = contributions.std(axis=0, ddof=1) / np.sqrt(n)
    return GradientResult(estimate, std_error, n, value, contributions)
