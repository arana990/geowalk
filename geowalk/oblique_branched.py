"""
Estimador oblíquo RAMIFICADO (Passo 3.7, rota 7.3a) — ESTUDO DE VIABILIDADE.

Contexto (fechado por 2 passagens adversariais, docs/notas_obliquo_exato_*):
o motor exato normal (wos_stars) NÃO se estende ao oblíquo por caminhada única —
o termo tangencial `tanθ∮_C K_τ u` tem variação total INFINITA no polo de
fronteira. MAS `PV∮K_τ=0`, então o alvo DIFERENCIADO `tanθ∮_C K_τ (u−u(x))` tem
variância por-evento FINITA. O preço: avaliar `u` em DOIS pontos por evento ⇒ a
caminhada RAMIFICA. Se é sub- ou supercrítica no alvo `c=cosθ` (Kelvin do
exterior `c=0`) é o que este módulo MEDE — resultado incerto por design.

Identidade base (BIE-1, verificada por quadratura a 1e-9 na nota de derivação):

    α u(x) = ∮_{∂St_B} P u + ∮_C [P − (c/cosθ)G] u + (1/cosθ)∮_C G f
             + tanθ ∮_C K_τ (u − u(x)),          K_τ = ∂_τG + G·div_S τ.

Os três primeiros termos são o motor NORMAL (wos_stars) com `c→c/cosθ`,
`f→f/cosθ`; θ=0 recupera wos_stars bit-a-bit. O quarto é a obliquidade.

Escopo (ponytail, feasibility): bola unitária, θ constante, vento `w=ẑ`,
densidade tangencial `q∝1/r` (`p=−1`, dentro da janela `(−2,0)` da nota).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

from geowalk.oblique import ObliqueBall
from geowalk.wos_stars import (
    _sample_unit_vector, _ray_unit_sphere_t, _star_radius, _sample_cap_point)

# Piso δ da amostra tangencial: ∂_τG~1/r³ é a singularidade de Calderón-Zygmund
# cuja variação total diverge como ln(1/δ) (nota_obliquo_exato_derivacao §6.2). Uma
# amostra zt≈x dá r→0, peso →∞ e (r=0) ZeroDivisionError. Floor-ar r em δ é o
# MESMO cutoff da TV: torna o estimador bem-definido, com a dependência-δ conhecida.
# ponytail: floor fixo; se a dependencia-δ virar objeto de estudo, passar como arg.
_R_TANG_MIN = 1e-6


class ObliqueBallXY(ObliqueBall):
    """Verdade fechada oblíqua de BAIXA variância: u=xy resolve a BC oblíqua
    coerciva `f=∇u·ν+cu` por construção (u harmônica), logo u(x0)=0.06 em
    x0=(0.3,0.2,0.1) para TODO θ e TODO c. É o gate de validação do estimador
    ramificado (reusa τ/ν de ObliqueBall)."""

    @staticmethod
    def exact(x):
        x = np.asarray(x, dtype=float)
        return x[..., 0] * x[..., 1]

    def robin_f(self, p):
        p = np.asarray(p, dtype=float)
        grad = np.stack([p[..., 1], p[..., 0], np.zeros_like(p[..., 0])], axis=-1)
        return (np.sum(grad * self._nu(p), axis=-1)
                + self.robin_coefficient * self.exact(p))


def _ring_point(x, a, r, phi):
    """Ponto na esfera unitária a corda r de x, azimute phi (reusa a geometria
    de _sample_cap_point)."""
    xhat = x / a
    cos_psi = np.clip((1.0 + a * a - r * r) / (2.0 * a), -1.0, 1.0)
    sin_psi = np.sqrt(max(0.0, 1.0 - cos_psi * cos_psi))
    e1 = np.cross(xhat, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.cross(xhat, np.array([0.0, 1.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(xhat, e1)
    return cos_psi * xhat + sin_psi * (np.cos(phi) * e1 + np.sin(phi) * e2)


def _sample_cap_uniform_r(x, R, rng):
    """
    Amostra z na calota ∂D∩B(x,R) com r=|z−x| UNIFORME em [0,r_max] (⇒ densidade
    de ÁREA q_area ∝ 1/r, i.e. p=−1). Retorna (z, r, inv_q) onde
    inv_q = 1/q_area = 2π·r_max·r/a é o peso 1/densidade (dA=(r/a)dr dφ).

    Retorna (None, 0, 0) se a calota é vazia (R<=d).
    """
    a = float(np.linalg.norm(x))
    d = abs(1.0 - a)
    r_max = min(R, 1.0 + a)
    if r_max <= d:
        return None, 0.0, 0.0
    # r uniforme em [d, r_max] (r<d não alcança a esfera para x interior; para
    # x na fronteira d≈0 e o intervalo é [0,r_max], contendo o polo).
    r = d + (r_max - d) * rng.random()
    phi = 2.0 * np.pi * rng.random()
    z = _ring_point(x, a, r, phi)
    inv_q = 2.0 * np.pi * (r_max - d) * r / a     # 1/q_area, medida de área (r/a)dr dφ
    return z, r, inv_q


def _k_tau(x, z, wind, R):
    """
    Kernel tangencial K_τ = ∂_τG + G·div_S τ (formas fechadas, nota §3-4).
    ∂_τG = −τ(z)·(z−x)/(4πr³);  G=(1/4π)(1/r−1/R);  div_S τ = −cotψ, ψ=arccos(w·z).
    """
    diff = z - x
    r = float(np.linalg.norm(diff))
    wz = float(wind @ z)
    t = wind - wz * z                     # τ ∝ projeção do vento (z na esfera unit.)
    tn = np.linalg.norm(t)
    tau = t / tn if tn > 1e-12 else np.zeros(3)
    dtauG = -float(tau @ diff) / (4.0 * np.pi * r ** 3)
    G = (1.0 / (4.0 * np.pi)) * (1.0 / r - 1.0 / R)
    sin_psi = np.sqrt(max(1e-30, 1.0 - wz * wz))
    cot_psi = wz / sin_psi
    return dtauG + G * (-cot_psi)


@dataclass
class BranchStats:
    """Custo da árvore: nós (avaliações-u), eventos de reflexão, prole por nó."""
    n_nodes: int = 0
    n_events: int = 0
    max_depth: int = 0
    truncated_nodes: int = 0
    offspring: list = field(default_factory=list)   # #filhos por nó (para E[K])


@dataclass
class BranchedResult:
    estimate: float
    std_error: float
    n_paths: int
    contributions: np.ndarray
    stats: BranchStats
    mean_nodes_per_path: float = 0.0


def _walk(x0, domain, rng, c, tanθ, cosθ, wind, eps, max_steps,
          depth, max_depth, exact_diff, stats, prune_w):
    """
    UMA caminhada WoR de x0 estimando u(x0). Acumula:
      normal: (Λ/α)f(z)/cosθ por passo; roleta ρ com c/cosθ.
      tangencial: por passo, tanθ·K_τ(Z)·inv_q·(û(Z)−û(x))/α.
    A diferença û(Z)−û(x): se exact_diff, usa a verdade fechada (G2, sem
    recursão); senão RAMIFICA — avalia û(Z) e û(x) por sub-caminhadas (G3).
    Poda: filho tangencial só nasce com prob min(1,|W|/prune_w) (roleta de peso,
    não-viesada); prune_w<=0 desliga a poda.
    """
    stats.n_nodes += 1
    stats.max_depth = max(stats.max_depth, depth)
    x = np.asarray(x0, dtype=float).copy()
    acc = 0.0
    acc_tang = 0.0            # termo tangencial (obliquidade) SEPARADO -> δ_obl de baixa var
    on_boundary = False
    n_children = 0
    for _step in range(max_steps):
        a = float(np.linalg.norm(x))
        R = _star_radius(a, c, eps)
        alpha = 0.5 if on_boundary else 1.0
        # --- termo de dado (normal), amostragem ∝ G^B ---
        zc, Lam = _sample_cap_point(x, R, rng)
        if zc is not None:
            acc += (Lam / alpha) * float(domain.robin_f(zc)) / cosθ
        # --- termo tangencial (obliquidade) ---
        if tanθ != 0.0 and depth < max_depth:
            zt, r, inv_q = _sample_cap_uniform_r(x, R, rng)
            if zt is not None and r > _R_TANG_MIN:   # δ-cutoff da singularidade CZ 1/r³
                K = _k_tau(x, zt, wind, R)
                W = tanθ * K * inv_q / alpha
                if exact_diff:
                    diff = float(domain.exact(zt)) - float(domain.exact(x))
                    acc_tang += W * diff
                else:
                    p_spawn = 1.0
                    if prune_w > 0.0:
                        p_spawn = min(1.0, abs(W) / prune_w)
                    if p_spawn > 0.0 and rng.random() < p_spawn:
                        n_children += 1
                        # RECOMBINA a estimativa FULL do filho (normal+tangencial):
                        # descartar acc_tang do filho truncava a correção oblíqua em
                        # 1ª ordem (viés O(tan²θ)) e quebrava a equivalência ao master.
                        uZn, uZt = _walk(zt, domain, rng, c, tanθ, cosθ, wind, eps,
                                        max_steps, depth + 1, max_depth, exact_diff,
                                        stats, prune_w)
                        uXn, uXt = _walk(x, domain, rng, c, tanθ, cosθ, wind, eps,
                                        max_steps, depth + 1, max_depth, exact_diff,
                                        stats, prune_w)
                        acc_tang += (W / p_spawn) * ((uZn + uZt) - (uXn + uXt))
        # --- geometria WoR (idêntica ao motor normal) ---
        v = _sample_unit_vector(rng)
        if on_boundary and (x @ v) > 0.0:
            v = -v
        t_sph = _ray_unit_sphere_t(x, v)
        if t_sph <= R:
            p = x + t_sph * v
            r = t_sph
            cos_th = float(p @ (p - x)) / (np.linalg.norm(p) * r)
            rho = 1.0 - ((c / cosθ) * r / cos_th) * (1.0 - r / R)
            rho = min(1.0, max(0.0, rho))
            stats.n_events += 1
            if rng.random() > rho:
                stats.offspring.append(n_children)
                return acc, acc_tang
            x = p
            on_boundary = True
        else:
            x = x + R * v
            on_boundary = False
    stats.truncated_nodes += 1
    stats.offspring.append(n_children)
    return acc, acc_tang


def solve_point_oblique_branched(x0, domain, rng, n_paths=4000, eps=1e-3,
                                 max_steps=2000, max_depth=6, exact_diff=False,
                                 prune_w=0.0):
    """
    Estima u(x0) do PVC de Robin oblíquo coercivo (BC ∂u/∂ν+cu=f, ν a cosθ·n+sinθ·τ)
    por n_paths caminhadas ramificadas. `domain` deve expor `robin_coefficient`,
    `theta`, `_wind`, `robin_f`, `exact`. `max_depth` limita a árvore;
    `exact_diff=True` fecha a diferença com a verdade (gate G2, sem árvore);
    `prune_w>0` liga a roleta de peso (poda a árvore sem viés).
    """
    c = float(domain.robin_coefficient)
    theta = float(domain.theta)
    cosθ = float(np.cos(theta))
    tanθ = float(np.tan(theta))
    wind = np.asarray(domain._wind, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    contribs = np.empty(n_paths)
    tang = np.empty(n_paths)          # contribuição tangencial (δ_obl) por caminho
    stats = BranchStats()
    for i in range(n_paths):
        cn, ct = _walk(x0, domain, rng, c, tanθ, cosθ, wind, eps, max_steps,
                       0, max_depth, exact_diff, stats, prune_w)
        contribs[i] = cn + ct         # estimativa full = normal + tangencial
        tang[i] = ct
    est = float(contribs.mean())
    se = float(contribs.std(ddof=1) / np.sqrt(n_paths))
    res = BranchedResult(est, se, n_paths, contribs, stats,
                         stats.n_nodes / n_paths)
    # δ_obl DIRETO (baixa variância): o termo tangencial isolado no MESMO caminho,
    # sem diferenciar duas rodadas ruidosas. Anexado como atributos.
    res.delta_obl = float(tang.mean())
    res.delta_obl_se = float(tang.std(ddof=1) / np.sqrt(n_paths))
    return res
