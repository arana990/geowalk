"""
Sintese de harmonicos esfericos EXTERIORES -- gerador de verdade fechada.

PURO (invariante #1 do CLAUDE.md): nao ha GM, raio da Terra, mGal nem nT aqui.
O modulo produz o campo adimensional

    F(x) = sum_{n=1..nmax} (R/r)^{n+1} W_n(colat, lon)
    W_n  = sum_{m=0..n} (C_nm cos(m lon) + S_nm sin(m lon)) Pbar_nm(cos colat)

e a sua derivada radial. Quem der SIGNIFICADO fisico a F (potencial magnetico
com C=g, S=h e escala R; potencial perturbador com escala GM/R; etc.) e' a
camada de dominio -- este modulo so sabe que F e' harmonica fora da esfera |x|=R
e decai no infinito.

POR QUE ELE EXISTE. O `sphere.py` ja tem verdades fechadas de grau UNICO
(monopolo, dipolo, u=xy). Elas nao exercitam o motor num campo de VARIOS graus,
que e' o regime dos modelos geofisicos reais (GGM na gravimetria, CHAOS/IGRF no
geomagnetismo). Esta e' a peca que falta para validar o motor contra um campo
multi-escala com verdade conhecida.

NORMALIZACAO -- LEIA ANTES DE TROCAR COEFICIENTES DE CONVENCAO.
Pbar_nm e' a associada de Legendre da recursao por coluna de Holmes &
Featherstone (2002), a MESMA do `mapgravy/geodesy/ggm.py`. A convencao e'
fixada pelo teorema da adicao

    sum_m (2 - delta_m0) Pbar_nm(t)^2 = 2n+1

isto e', o fator (2 - delta_m0) fica NA SOMA, nao absorvido no Pbar. Em
consequencia Pbar_11 = sqrt(3/2) sin(colat), e NAO sqrt(3) sin(colat) como na
convencao 4pi-normalizada que absorve o 2. As duas sao legitimas; misturar as
duas nao. O gate `test_teorema_da_adicao` trava esta escolha.

Coeficientes do geomagnetismo (CHAOS, IGRF) vem SEMI-NORMALIZADOS DE SCHMIDT --
uma TERCEIRA convencao. Nao existe conversor aqui de proposito: escrever um de
memoria e' plantar uma armadilha silenciosa (o resultado fica plausivel e errado
por um fator sqrt(2) nos termos m>0). Quando for ingerir dado real, DERIVE a
conversao para esta convencao e valide-a contra um valor publicado -- ex.:
sintetizar B_r de grau 1 do IGRF e conferir contra o momento de dipolo. Ate la,
use coeficientes SINTETICOS, onde a normalizacao e' so uma convencao interna.

O `-dF/dr` e' derivado analiticamente e conferido por DIFERENCA FINITA no gate
`test_derivada_radial_bate_diferenca_finita` -- a mesma armadilha de sinal/fator
que `test_general_r_bc_is_exact_by_finite_difference` pega no `exterior.py`.
Algebra de sinal em derivada radial e' exatamente onde este projeto ja errou
(o fator 1/cos(theta) do local time obliquo, a orientacao de `s` no PVCG).
"""

from __future__ import annotations

import numpy as np


def _spherical(points: np.ndarray):
    """(...,3) cartesiano -> (cos colat, lon, r). Vetorizado."""
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    r = np.linalg.norm(pts, axis=-1)
    t = np.clip(pts[:, 2] / r, -1.0, 1.0)          # cos(colat) = sin(lat)
    lon = np.arctan2(pts[:, 1], pts[:, 0])
    return t, lon, r


def legendre_bar(nmax: int, t: np.ndarray) -> np.ndarray:
    """
    Pbar_nm(t) TOTALMENTE NORMALIZADA, t = cos(colat). Retorna (npts, nmax+1,
    nmax+1), triangular inferior em (n,m).

    Recursao por coluna (Holmes & Featherstone 2002):
        Pbar_00 = 1
        Pbar_mm = u sqrt((2m+1)/(2m)) Pbar_{m-1,m-1},      u = sin(colat)
        Pbar_nm = a t Pbar_{n-1,m} - b Pbar_{n-2,m}
    Materializa tudo (O(npts*nmax^2) memoria) -- suficiente para verdade fechada
    a grau baixo/medio, que e' o uso aqui. Grau 2190 pediria a versao por coluna
    que nao materializa (ver mapgravy/geodesy/ggm.py).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    u = np.sqrt(np.maximum(1.0 - t * t, 0.0))       # sin(colat) >= 0

    sec = np.empty((nmax + 1, t.shape[0]))
    sec[0] = 1.0
    for m in range(1, nmax + 1):
        sec[m] = u * np.sqrt((2 * m + 1) / (2 * m)) * sec[m - 1]

    P = np.zeros((t.shape[0], nmax + 1, nmax + 1))
    for m in range(nmax + 1):
        prev2 = np.zeros_like(t)                    # Pbar_{m-1,m} = 0
        prev1 = sec[m]                              # Pbar_mm
        P[:, m, m] = prev1
        for n in range(m + 1, nmax + 1):
            a = np.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))
            b = np.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) /
                        ((2 * n - 3) * (n - m) * (n + m)))
            cur = a * t * prev1 - b * prev2
            P[:, n, m] = cur
            prev2, prev1 = prev1, cur
    return P


def synth(C: np.ndarray, S: np.ndarray, points: np.ndarray, nmax: int,
          radius: float = 1.0, kind: str = "potential") -> np.ndarray:
    """
    Sintetiza o campo exterior nos `points` cartesianos.

    kind='potential':
        F(x)     = sum_n (R/r)^{n+1} W_n
    kind='neg_dr':
        -dF/dr   = (1/R) sum_n (n+1) (R/r)^{n+2} W_n

    `neg_dr` e' o DADO DE CONTORNO do problema exterior de Neumann: no
    geomagnetismo e' B_r (pois B = -grad V), na gravimetria e' o analogo de
    delta_g. O sinal segue a normal EXTERNA (r crescente), consistente com o
    `exterior.py` (ver a nota de orientacao de `s` no CLAUDE.md do mapgravy).

    Retorna (M,) -- ou escalar se `points` for (3,).
    """
    if kind not in ("potential", "neg_dr"):
        raise ValueError(f"kind desconhecido: {kind!r}")

    single = np.asarray(points).ndim == 1
    t, lon, r = _spherical(points)
    R = float(radius)
    ratio = R / r                                   # (npts,)

    P = legendre_bar(nmax, t)                       # (npts, nmax+1, nmax+1)
    m_idx = np.arange(nmax + 1)
    cos_m = np.cos(m_idx[None, :] * lon[:, None])   # (npts, nmax+1)
    sin_m = np.sin(m_idx[None, :] * lon[:, None])

    acc = np.zeros_like(r)
    for n in range(1, nmax + 1):                    # n=0 nao existe no campo magnetico
        # W_n = sum_m (C cos + S sin) Pbar_nm
        Wn = np.einsum("pm,pm->p",
                       P[:, n, :n + 1],
                       C[n, :n + 1] * cos_m[:, :n + 1]
                       + S[n, :n + 1] * sin_m[:, :n + 1])
        if kind == "potential":
            acc += ratio ** (n + 1) * Wn
        else:
            acc += (n + 1) * ratio ** (n + 2) * Wn / R

    return float(acc[0]) if single else acc


def compila_datum(C, S, nmax: int, radius: float = 1.0, kind: str = "neg_dr"):
    """
    Devolve um avaliador RAPIDO de UM ponto, para uso como `datum` do motor.

    POR QUE EXISTE (medido, nao suposto). O motor exato (`wos_stars`) e' escalar
    por trajetoria: chama `robin_f(z)` com UM ponto dentro do laco de caminhada.
    Nesse regime o `synth` gasta ~482 us por chamada a nmax=13, contra 1,8 us por
    ponto quando chamado com 1000 pontos -- 267x de diferenca. O custo NAO e' a
    matematica, e' o despacho numpy: ~105 iteracoes do laco (n,m) operando em
    arrays de 1 elemento.

    A P8 fase A' bateu nisso: o estudo com IGRF grau 13 projetava ~6,4 h de CPU,
    dominadas por esse overhead.

    O QUE ELE FAZ. Pre-converte coeficientes, pesos radiais e os fatores da
    recursao para float/list de Python, e avalia em aritmetica escalar pura --
    sem numpy no caminho quente. Resultado identico ao `synth` (gate
    `test_datum_compilado_bate_o_synth`).

    Use quando o dado de contorno for avaliado ponto a ponto milhares de vezes.
    Para avaliar em lote, `synth` ja e' eficiente e continua sendo a via normal.
    """
    if kind not in ("potential", "neg_dr"):
        raise ValueError(f"kind desconhecido: {kind!r}")

    R = float(radius)
    C = np.asarray(C, dtype=float)
    S = np.asarray(S, dtype=float)

    # tudo em Python puro: indexar numpy no laco quente custa mais que a conta
    Cl = [[float(C[n, m]) for m in range(n + 1)] for n in range(nmax + 1)]
    Sl = [[float(S[n, m]) for m in range(n + 1)] for n in range(nmax + 1)]

    # fatores da recursao de coluna, independentes do ponto
    ab = {}
    for m in range(nmax + 1):
        for n in range(m + 1, nmax + 1):
            ab[(n, m)] = (
                float(np.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))),
                float(np.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) /
                              ((2 * n - 3) * (n - m) * (n + m)))),
            )
    sec_fac = [0.0] + [float(np.sqrt((2 * m + 1) / (2 * m)))
                       for m in range(1, nmax + 1)]

    from math import atan2, cos, sin, sqrt

    def datum(p):
        p = np.asarray(p, dtype=float)
        if p.ndim > 1:                      # lote: cai no caminho vetorizado
            return synth(C, S, p, nmax=nmax, radius=R, kind=kind)

        x, y, z = float(p[0]), float(p[1]), float(p[2])
        r = sqrt(x * x + y * y + z * z)
        t = z / r
        if t > 1.0:
            t = 1.0
        elif t < -1.0:
            t = -1.0
        u = sqrt(max(1.0 - t * t, 0.0))
        lon = atan2(y, x)
        ratio = R / r

        # pesos radiais por grau
        w = [0.0] * (nmax + 1)
        rn = ratio
        for n in range(1, nmax + 1):
            rn *= ratio                     # ratio^(n+1)
            w[n] = rn if kind == "potential" else (n + 1) * rn * ratio / R

        acc = 0.0
        sec = 1.0                           # Pbar_00
        for m in range(nmax + 1):
            if m > 0:
                sec *= u * sec_fac[m]
            cm, sm = cos(m * lon), sin(m * lon)
            prev2, prev1 = 0.0, sec
            for n in range(m, nmax + 1):
                if n > m:
                    a, b = ab[(n, m)]
                    prev2, prev1 = prev1, a * t * prev1 - b * prev2
                if n >= 1:
                    acc += w[n] * (Cl[n][m] * cm + Sl[n][m] * sm) * prev1
        return acc

    return datum
