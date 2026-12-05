"""
Motor de reflexão EXATA na bola via Walkin' Robin (walk-on-stars).

Resolve o PVC de Robin coercivo interior Laplace(u)=0, du/dn + c u = f (n externa,
c>0), estimando u(x0) por caminhadas de uma amostra. Diferente do motor refletido
(reflected.py), NÃO usa a faixa-ε de tempo local de Zhou-Cai: a reflexão entra por
integral de fronteira exata (camada simples com o Green da bola) + roleta russa —
eliminando o mecanismo de viés O(ε). Ver docs/superpowers/specs/2026-07-09-passo-
3.6-*.md e docs/notas_walkonstars_algoritmo.md.

Sinal (spec §3, DERIVADO por identidade de Green): mu := c, h := -f; o que se
ACUMULA por evento de fronteira é +G^B·f/(α·pdf). Portar +c ao pé da letra daria
ρ = 1 + cG/P > 1 (diverge) — a armadilha de Steklov do CLAUDE.md §1.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np

from geowalk.wos import _sample_on_unit_sphere_batch


def _sample_unit_vector(rng: np.random.Generator) -> np.ndarray:
    """Direção uniforme na esfera unitária de R^3."""
    w = rng.standard_normal(3)
    return w / np.linalg.norm(w)


def _ray_unit_sphere_t(x: np.ndarray, v: np.ndarray) -> float:
    """
    Menor t>0 com |x + t v| = 1, para x interior (|x|<1) e v unitário.

    Raiz de t² + 2(x·v)t + (|x|²−1) = 0; como |x|²−1<0 há exatamente uma raiz
    positiva. Vale também na fronteira (|x|=1) se v aponta para dentro (x·v<0).
    """
    b = float(x @ v)
    c0 = float(x @ x) - 1.0
    disc = b * b - c0
    return -b + np.sqrt(disc)


def _star_radius(a: float, c: float, eps: float) -> float:
    """
    Raio R da estrela St(x,R) na bola unitária (a=|x|).

    c<=1/2: regime clamp-free (spec §5A) — r/cosθ<=2 na bola ⇒ ρ∈[0,1] para
    qualquer R; escolhe R=2 (alcança toda a fronteira de qualquer interior).
    c>1/2 (spec §5B): teto pela restrição ρ>=0 (forma fechada, máximo interior
    em r*), piso ε. Válido para c=O(1) (nosso alvo: headline c=1/2, experimento
    c=1); R>d garantido nesse range (não estola). O clamp de ρ é a rede.
    """
    if c <= 0.5:
        return 2.0
    # a pode driftar para 1+~1e-16 após um pouso na fronteira; clamp evita
    # sqrt(negativo)=nan (o piso ε então é o raio correto na fronteira).
    one_minus_a2 = max(0.0, 1.0 - a * a)
    R = 3.0 * c * np.sqrt(3.0 * one_minus_a2) / (2.0 * c - 1.0) ** 1.5
    return max(eps, R)


def _g_blindado(r: float, R: float, sq: float) -> float:
    """`4π·r·G^{σ,B}(r)` — o factor da Green da bola. `σ = 0` dá `1 − r/R`.

    **Eq. (36)** do Apêndice A.2 de `Walk on Stars` (Sawhney, Miller, Gkioulekas &
    Crane, ACM TOG 42(4), 2023):

        G^{σ,B}_3D(x,y) = (1/4π)·sinh((R − r)√σ) / (r·sinh(R√σ))

    e `sinh(λX)/sinh(X) → λ` quando `X → 0`, logo em `σ = 0` isto é `1 − r/R`, a
    harmónica da **Eq. (26)**. ⚠️ `sq` é `√σ`, não `σ`: a notação do apêndice põe a
    raiz em toda parte, e trocá-las é um erro silencioso de escala.

    ⚠️ **Forma estável.** `sinh(a)/sinh(A) = e^{a−A}(1 − e^{−2a})/(1 − e^{−2A})` com
    `a ≤ A`: todos os expoentes ficam `≤ 0` e não há transbordo, enquanto a razão
    directa de dois `sinh` transborda a `A ≳ 710`.
    """
    if sq <= 0.0:
        return 1.0 - r / R
    a, A = sq * (R - r), sq * R
    if A < 1e-8:
        return 1.0 - r / R
    if a <= 0.0:
        return 0.0
    return (math.exp(a - A) * (1.0 - math.exp(-2.0 * a))
            / (1.0 - math.exp(-2.0 * A)))


def _q_blindado(r: float, R: float, sq: float) -> float:
    """`Q^{σ,B}_3D(r)` — a razão entre o kernel de Poisson blindado e o livre.

    **Eq. (42)** do mesmo apêndice, com `P^{σ,B} = Q^{σ,B}·P^{R³}` (Eq. 40):

        Q^{σ,B}_3D = e^{−r√σ}(r√σ + 1)
                     + (r√σ·cosh(r√σ) − sinh(r√σ))·e^{−R√σ}/sinh(R√σ)

    e o apêndice diz o que fazer com ele: *«we introduce a multiplicative weight of
    `Q^{σ,B}` in the solution estimate at every step»*, e *«the cumulative product of
    `Q^{σ,B}` can be used as a Russian roulette probability to terminate walks»* — é
    assim que ele entra aqui.

    ✅ **DUAS reduções que o portão confere, e a segunda é a razão de este ficheiro
    existir.** (i) `σ → 0` dá `Q → 1`, logo o motor harmónico é o caso `σ = 0`.
    (ii) **Em `r = R` ele COLAPSA para `R√σ/sinh(R√σ)`**, o peso de sobrevivência da
    saída COMPLETA da bola — o peso do `screened.py`. A álgebra:

        Q(R) = e^{−X}[(X+1) + X·coth X − 1] = X·e^{−X}(1 + coth X) = X/sinh X

    ⚠️⚠️ **E é exactamente aí que a sonda `robin_blindado_sonda.py` errava:** ela usava
    `X/sinh X` em TODA perna, isto é o valor de `Q` em `r = R`, quando a perna que pousa
    na fronteira tem `r < R`. O peso certo é `Q(r)`, e a diferença vale um factor `2` em
    `σ` grande (medido: `0,5018` contra a verdade).

    ⚠️ **Forma estável**, pelo mesmo motivo do `_g_blindado`: reescreve-se o segundo
    termo como `[(x−1)e^{x−2A} + (x+1)e^{−x−2A}]/(1 − e^{−2A})`, com `x ≤ A`.
    """
    if sq <= 0.0:
        return 1.0
    x, A = sq * r, sq * R
    if A < 1e-8:
        return 1.0
    #: primeiro termo: Q do espaco livre, Eq. (34)
    q = math.exp(-x) * (x + 1.0)
    #: segundo termo: a correccao de imagem da bola, estavel
    q += ((x - 1.0) * math.exp(x - 2.0 * A)
          + (x + 1.0) * math.exp(-x - 2.0 * A)) / (1.0 - math.exp(-2.0 * A))
    return q


def _sample_cap_point(x: np.ndarray, R: float, rng: np.random.Generator,
                      sq: float = 0.0):
    """
    Amostra um ponto z na calota ∂D∩B(x,R) (∂D = esfera unitária) com densidade
    radial ∝ G^B (spec §4 — variância finita; a uniforme daria E[X²]=∞).

    Retorna (z, Lam) com Lam = ∫_cap G^B dA = (1/2a)[(r_max−d) − (r_max²−d²)/(2R)],
    o fator determinístico do estimador (a contribuição é (Lam/α)·f(z)). Retorna
    (None, 0.0) se a calota é vazia (R <= d).

    ⚠️ **`sq = √σ > 0` troca a Green pela BLINDADA** (`_g_blindado`, Eq. 36): a
    densidade passa a `∝ sinh((R−r)√σ)` e o `Λ` integra-se também em forma fechada,

        Λ_σ = [cosh((R−d)√σ) − cosh((R−r_max)√σ)] / (2·a·√σ·sinh(R√σ))

    com a inversa da CDF por `acosh` onde a harmónica usa raiz quadrada. `sq = 0`
    percorre o caminho antigo **sem consumir RNG diferente** — bit a bit o de antes.
    """
    a = float(np.linalg.norm(x))
    d = 1.0 - a
    r_max = min(R, 1.0 + a)
    if r_max <= d:
        return None, 0.0
    if sq > 0.0:
        A, u_d, u_m = sq * R, sq * d, sq * r_max
        #: forma estavel de [cosh(A−u_d) − cosh(A−u_m)]/sinh(A) (expoentes <= 0)
        num = (math.exp(-u_d) + math.exp(u_d - 2.0 * A)
               - math.exp(-u_m) - math.exp(u_m - 2.0 * A))
        Lam = num / (2.0 * a * sq * (1.0 - math.exp(-2.0 * A)))
        #: inversa da CDF da pdf ∝ sinh(√σ(R−r)) em [d, r_max]
        ch_d, ch_m = math.cosh(A - u_d), math.cosh(A - u_m)
        alvo = ch_d - rng.random() * (ch_d - ch_m)
        r = R - math.acosh(max(1.0, alvo)) / sq
        r = min(max(r, d), r_max)
    else:
        Lam = (1.0 / (2.0 * a)) * ((r_max - d) - (r_max * r_max - d * d) / (2.0 * R))
        # amostra r com pdf ∝ (1 − r/R) em [d, r_max]  (dA=2π(r/a)dr ⇒ G^B·dA ∝ (1−r/R))
        Z = 2.0 * a * Lam                   # normalizador ∫(1−s/R)ds em [d,r_max]
        u = rng.random()
        r = R - np.sqrt((R - d) ** 2 - 2.0 * R * u * Z)   # inversa da CDF (raiz '−')
        r = min(max(r, d), r_max)           # guarda numérica
    # mapeia r → z: ponto no anel a ângulo psi de x̂, azimute uniforme
    xhat = x / a
    cos_psi = np.clip((1.0 + a * a - r * r) / (2.0 * a), -1.0, 1.0)
    sin_psi = np.sqrt(max(0.0, 1.0 - cos_psi * cos_psi))
    e1 = np.cross(xhat, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.cross(xhat, np.array([0.0, 1.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(xhat, e1)
    phi = 2.0 * np.pi * rng.random()
    z = cos_psi * xhat + sin_psi * (np.cos(phi) * e1 + np.sin(phi) * e2)
    return z, Lam


@dataclass
class WoStarsResult:
    """Resultado do motor exato. std_error é a barra NATIVA (aqui sem viés a
    esconder, no regime c<=1/2). frac_truncated = fração de caminhadas cortadas
    por max_steps (deve ser ~0; a roleta russa termina geometricamente)."""
    estimate: float
    std_error: float
    n_paths: int
    contributions: np.ndarray
    frac_truncated: float = 0.0


def solve_point_robin_exact(x0, domain, rng: np.random.Generator,
                            n_paths: int = 10000, eps: float = 1e-3,
                            max_steps: int = 10000,
                            blindagem: float = 0.0) -> WoStarsResult:
    """
    Estima u(x0) do PVC de Robin coercivo na bola por n_paths caminhadas exatas.

    Cada caminhada: passos WoS até a fronteira; a cada passo acumula o termo de
    camada simples +G^B·f/(α·pdf) = (Lam/α)·f(z) (z ~ ∝G^B na calota); ao pousar
    na fronteira, roleta russa com refletância ρ_μ (Eq. 9). Sem faixa-ε.

    DADO DE CONTORNO VETORIAL (K PVCs numa caminhada só). Se `domain.robin_f(z)`
    devolve um vetor (K,) em vez de um escalar, esta função resolve os K problemas
    SIMULTANEAMENTE e `estimate`/`std_error`/`contributions` saem com um eixo extra
    ((K,) e (n_paths,K)). É exato, não uma aproximação: a caminhada NÃO depende do
    dado -- o raio da estrela R, os sorteios e a roleta ρ dependem só da geometria e
    de c --, então os K problemas compartilham trajetórias e pontos de avaliação por
    construção. Vale quando K campos vivem no MESMO domínio (ex.: varrer um parâmetro
    do dado de contorno): custa uma caminhada + K produtos escalares, em vez de K
    caminhadas -- ~K× mais rápido, e o kNN/interpolação do campo roda uma vez só.

    **BLINDAGEM (`blindagem = σ ≥ 0`, 2026-10-03).** Com `σ > 0` resolve-se o PVC de
    Robin do **Poisson BLINDADO**, `Δu − σ·u = 0` com `∂u/∂n + c·u = f` — a equação do
    RESOLVENTE, que é o que uma transformada de Laplace no tempo produz (`σ = s`), e
    `σ = s^α` no caso subdifusivo. `σ = 0` é o caminho antigo, **bit a bit**: não há
    sorteio novo nem expressão nova nesse ramo (portão
    `test_blindagem_zero_e_bit_identica`).

    ⚠️⚠️ **NÃO é construção nossa — é a transcrição do Apêndice A.2 de `Walk on Stars`**
    (Sawhney, Miller, Gkioulekas & Crane, ACM TOG 42(4), 2023), que dá as Green e os
    kernels de Poisson blindados em forma fechada; e `Walkin' Robin` (Miller, Sawhney,
    Crane & Gkioulekas, ACM TOG 43(4):41, 2024), p. 41:5, diz que a equação integral de
    fronteira *«extends directly to the screened Poisson equation […] the only
    modification […] is to replace the Green's function and Poisson kernel with their
    screened counterparts»*. São exactamente os três sítios tocados:

    | sítio | harmónico | blindado |
    |---|---|---|
    | `Λ` e a amostragem da calota | `(1 − r/R)` | `_g_blindado`, Eq. (36) |
    | refletância de Robin | `1 − (c·r/cosθ)(1 − r/R)` | `Q(r) − (c·r/cosθ)·g_σ(r)` |
    | passo interior (chega a `∂B`) | peso `1` | roleta com `Q(R) = R√σ/sinh(R√σ)` |

    A refletância sai da MESMA identidade do caso harmónico, `ρ = (kernel)/(densidade)`:
    com `P^{σ,B} = Q^{σ,B}·P^{R³}` (Eq. 40) e `G^{σ,B}/P^{R³} = (r/cosθ)·g_σ(r)`, o
    multiplicador do passo é `Q(r) − c·(r/cosθ)·g_σ(r)`, que em `σ = 0` **é** a expressão
    de hoje. ⇒ uma fórmula, não duas.

    ⚠️ **O que a blindagem NÃO traz:** fonte interior `f ≠ 0`. Não é preciso para o
    resolvente — `Δm − s·m = −1` com Robin homogéneo reduz-se a `m = 1/s + v` com
    `Δv − s·v = 0` e `∂v/∂n + c·v = −c/s`, isto é dado de contorno CONSTANTE —, e quem
    precisar da fonte tem a Eq. (38), `|G^{σ,B}| = (1/σ)(1 − R√σ/sinh(R√σ))`, escrita aqui
    e não implementada. ⚠️ E a versão EM LOTE não recebeu blindagem: o alvo dela é a
    geodésia, que é harmónica; `blindagem` fica no caminho escalar, que é o oráculo.

    ⚠️ **O recorte de `ρ` deixa de ser provadamente inerte em `c ≤ ½`.** A prova do
    §5A é harmónica; com `σ > 0` os dois termos de `ρ` encolhem e a garantia não se
    transporta. O recorte continua lá como rede, e o portão MEDE que ele não morde na
    faixa testada (`σ ≤ 8`, `c ∈ {½, 1}`) em vez de a supor.

    Dois efeitos colaterais que são o ponto: (a) os K resultados são PAREADOS de forma
    perfeita, então std(contribs[:,i]-contribs[:,j])/√N é a barra da DIFERENÇA, muito
    menor que as individuais -- é o que distingue "curvas iguais" de "ruído demais
    para ver"; (b) o caminho escalar (K ausente) é preservado BIT A BIT -- ver o gate
    test_wos_stars.py::test_vetorial_reproduz_escalar_bit_a_bit.
    """
    c = float(domain.robin_coefficient)
    # Coercividade: c > 0 (cabecalho; c <= 0 e' outro problema, nao um caso limite).
    assert c > 0.0, (f"walk-on-stars: robin_coefficient c={c} deve ser > 0 "
                     "(forma coerciva du/dn + c u = f).")
    x0 = np.asarray(x0, dtype=float)
    if blindagem < 0.0:
        raise ValueError(f"blindagem (σ) tem de ser >= 0; veio {blindagem}")
    sq = math.sqrt(blindagem) if blindagem > 0.0 else 0.0
    #: ⚠️ dominio do `cosh` no amostrador: `A = √σ·R` acima de ~500 transborda em dupla
    #: precisao. Recusar e' mais honesto que devolver `inf` em silencio.
    if sq > 0.0 and sq * _star_radius(0.0, float(domain.robin_coefficient), eps) > 500.0:
        raise ValueError("blindagem alta demais: √σ·R > 500 transborda o cosh")
    contribs = [None] * n_paths     # lista: acomoda acc escalar OU vetor (K,)
    n_trunc = 0
    for i in range(n_paths):
        x = x0.copy()
        acc = 0.0
        on_boundary = False
        truncated = True
        for _step in range(max_steps):
            a = float(np.linalg.norm(x))
            # a origem (a=0) é evento de medida nula e já é tratada em
            # _sample_cap_point (r_max<=d ⇒ None); _star_radius não divide por a.
            R = _star_radius(a, c, eps)
            alpha = 0.5 if on_boundary else 1.0
            # termo de dado (camada simples, amostragem ∝ G^B)
            z, Lam = _sample_cap_point(x, R, rng, sq)
            if z is not None:
                # SEM float(): se robin_f devolve um vetor (K,), acc vira (K,) por
                # broadcasting do numpy e a caminhada resolve K PVCs de uma vez (ver
                # docstring). Para f escalar o resultado e' bit-a-bit o de antes --
                # float(x)*y e x*y sao a mesma multiplicacao IEEE em dupla precisao.
                acc = acc + (Lam / alpha) * domain.robin_f(z)
            # próximo ponto: direção uniforme (hemisfério para dentro se na fronteira)
            v = _sample_unit_vector(rng)
            if on_boundary and (x @ v) > 0.0:      # x/a·v>0; na fronteira a≈1, x≈normal
                v = -v
            t_sph = _ray_unit_sphere_t(x, v)
            if t_sph <= R:
                p = x + t_sph * v                  # pouso na fronteira (evento Robin)
                r = t_sph
                cos_th = float(p @ (p - x)) / (np.linalg.norm(p) * r)  # n_p·(p−x)/r
                #: ρ = (kernel)/(densidade): Q(r) − c·(r/cosθ)·g_σ(r). Em σ=0 isto
                #: É `1 − (c·r/cosθ)(1 − r/R)`, bit a bit (Q=1 e g=1−r/R exactos).
                rho = (_q_blindado(r, R, sq)
                       - (c * r / cos_th) * _g_blindado(r, R, sq))
                rho = min(1.0, max(0.0, rho))       # clamp (rede; no-op se c<=1/2)
                if rng.random() > rho:              # roleta russa: absorve
                    truncated = False
                    break
                x = p
                on_boundary = True
            else:
                #: passo interior (calota ∂B). Harmónico: peso 1. Blindado: o peso é
                #: `Q(R) = R√σ/sinh(R√σ)`, e o Apêndice A.2 manda usá-lo como roleta.
                #: ⚠️ O sorteio só acontece com σ>0 — é isso que mantém σ=0 bit a bit.
                if sq > 0.0 and rng.random() > _q_blindado(R, R, sq):
                    truncated = False
                    break
                x = x + R * v
                on_boundary = False
        if truncated:
            n_trunc += 1
        contribs[i] = acc
    contribs = np.asarray(contribs)          # (n_paths,) escalar | (n_paths,K) vetor
    est = contribs.mean(axis=0)
    err = contribs.std(axis=0, ddof=1) / np.sqrt(n_paths)
    if contribs.ndim == 1:                   # caminho ESCALAR: preserva tipo e bits
        est, err = float(est), float(err)
    return WoStarsResult(est, err, n_paths, contribs, n_trunc / n_paths)


# ===========================================================================
# VERSÃO EM LOTE (avança os N caminhos juntos em arrays (N,3))
# ===========================================================================
# Mesma matemática de solve_point_robin_exact, vetorizada. Duas fontes de ganho,
# medidas no fase_a do mapmag (grau 13): (i) o despacho numpy deixa de ser por
# ponto; (ii) o dado de contorno `robin_f` é avaliado UMA vez por passo sobre
# todos os pontos ativos — e a síntese harmônica EM LOTE é ~267× mais barata por
# ponto que a escalar (harmonics.compila_datum), que é o custo DOMINANTE do solve.
#
# NÃO é bit-idêntica ao escalar: a ordem de consumo do RNG muda (sorteio em lote),
# como no motor de faixa (reflected.solve_point_robin). Tem reprodutibilidade
# própria (mesma semente ⇒ mesmo resultado) e é validada por CRUZAMENTO contra o
# escalar (test_batched_bate_o_escalar) + verdade fechada (test_batched_xy_*).
#
# CONTRATO: `domain.robin_f` deve aceitar um lote (M,3) e devolver (M,) — dado
# ESCALAR por ponto. O caso vetor-K (K PVCs numa caminhada) fica no escalar, que
# preserva o gate bit-a-bit; aqui o alvo é o solve único e rápido do fase_a.


def _star_radius_batch(a: np.ndarray, c: float, eps: float) -> np.ndarray:
    """_star_radius vetorizado sobre a=|x| (mesma fórmula/branch por regime de c)."""
    if c <= 0.5:
        return np.full(a.shape, 2.0)
    one_minus_a2 = np.maximum(0.0, 1.0 - a * a)     # a pode driftar p/ 1+1e-16
    R = 3.0 * c * np.sqrt(3.0 * one_minus_a2) / (2.0 * c - 1.0) ** 1.5
    return np.maximum(eps, R)


def _ray_unit_sphere_t_batch(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """_ray_unit_sphere_t vetorizado: menor t>0 com |X + t V| = 1, por linha."""
    b = np.einsum("ij,ij->i", X, V)
    c0 = np.einsum("ij,ij->i", X, X) - 1.0
    disc = np.maximum(b * b - c0, 0.0)              # >=0 no interior e na fronteira
    return -b + np.sqrt(disc)


def _sample_cap_point_batch(X: np.ndarray, R: np.ndarray, rng: np.random.Generator):
    """
    _sample_cap_point vetorizado: para cada linha de X, amostra z na calota
    ∂D∩B(x,R) com densidade ∝ G^B. Retorna (Z (M,3), Lam (M,), valid (M,) bool).

    Sorteia u e phi para TODAS as linhas (ordem fixa u→phi), inclusive as de calota
    vazia — cujo Lam sai 0 e cujo z é descartado por `valid`. Empatar o número de
    sorteios entre linhas é o que dá reprodutibilidade em lote.
    """
    a = np.linalg.norm(X, axis=1)
    valid = a > 1e-12                               # origem: medida nula
    a_safe = np.where(valid, a, 1.0)
    d = 1.0 - a
    r_max = np.minimum(R, 1.0 + a)
    valid = valid & (r_max > d)
    Lam = (1.0 / (2.0 * a_safe)) * ((r_max - d) - (r_max * r_max - d * d) / (2.0 * R))

    u = rng.random(X.shape[0])                      # (1) sorteio de r
    Z_norm = 2.0 * a_safe * Lam
    r = R - np.sqrt(np.maximum((R - d) ** 2 - 2.0 * R * u * Z_norm, 0.0))
    r = np.clip(r, d, r_max)

    xhat = X / a_safe[:, None]
    cos_psi = np.clip((1.0 + a_safe * a_safe - r * r) / (2.0 * a_safe), -1.0, 1.0)
    sin_psi = np.sqrt(np.maximum(0.0, 1.0 - cos_psi * cos_psi))
    e1a = np.cross(xhat, np.array([1.0, 0.0, 0.0]))
    e1b = np.cross(xhat, np.array([0.0, 1.0, 0.0]))
    small = np.linalg.norm(e1a, axis=1) < 1e-8      # x̂ ∥ ê_x → usa ê_y (idem escalar)
    e1 = np.where(small[:, None], e1b, e1a)
    e1 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(xhat, e1)
    phi = 2.0 * np.pi * rng.random(X.shape[0])      # (2) sorteio do azimute
    Z = (cos_psi[:, None] * xhat
         + sin_psi[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))
    return Z, np.where(valid, Lam, 0.0), valid


def solve_point_robin_exact_batched(
    x0, domain, rng: np.random.Generator, n_paths: int = 10000,
    eps: float = 1e-3, max_steps: int = 10000) -> WoStarsResult:
    """
    Igual a solve_point_robin_exact, avançando os n_paths caminhos EM LOTE.

    Exige `domain.robin_f` batch-capável e ESCALAR por ponto ((M,3)→(M,)); ver a
    nota de contrato acima. Não bit-idêntica ao escalar (RNG em outra ordem), mas
    reprodutível e validada por cruzamento estatístico contra ele.
    """
    c = float(domain.robin_coefficient)
    # Coercividade: c > 0 (cabecalho; c <= 0 e' outro problema, nao um caso limite).
    assert c > 0.0, (f"walk-on-stars: robin_coefficient c={c} deve ser > 0 "
                     "(forma coerciva du/dn + c u = f).")
    x0 = np.asarray(x0, dtype=float)
    X = np.tile(x0, (n_paths, 1))
    acc = np.zeros(n_paths)
    on_boundary = np.zeros(n_paths, dtype=bool)
    done = np.zeros(n_paths, dtype=bool)            # absorvido pela roleta (terminou)

    for _step in range(max_steps):
        if done.all():
            break
        idx = np.nonzero(~done)[0]
        Xa = X[idx]
        a = np.linalg.norm(Xa, axis=1)
        R = _star_radius_batch(a, c, eps)
        alpha = np.where(on_boundary[idx], 0.5, 1.0)

        # termo de dado (camada simples, amostragem ∝ G^B) — robin_f em LOTE
        Z, Lam, valid = _sample_cap_point_batch(Xa, R, rng)
        if valid.any():
            vi = idx[valid]
            fz = np.asarray(domain.robin_f(Z[valid]), dtype=float)
            acc[vi] += (Lam[valid] / alpha[valid]) * fz

        # próxima direção (hemisfério para dentro se na fronteira)
        V = _sample_on_unit_sphere_batch(rng, idx.size, 3)
        flip = on_boundary[idx] & (np.einsum("ij,ij->i", Xa, V) > 0.0)
        if flip.any():
            V[flip] = -V[flip]

        t_sph = _ray_unit_sphere_t_batch(Xa, V)
        lands = t_sph <= R

        istep = ~lands                               # passo interior (calota ∂B), ρ=1
        if istep.any():
            ii = idx[istep]
            X[ii] = Xa[istep] + R[istep, None] * V[istep]
            on_boundary[ii] = False

        if lands.any():                              # pouso na fronteira: roleta russa
            li = idx[lands]
            Xl, Vl, tl, Rl = Xa[lands], V[lands], t_sph[lands], R[lands]
            P = Xl + tl[:, None] * Vl
            cos_th = np.einsum("ij,ij->i", P, P - Xl) / (np.linalg.norm(P, axis=1) * tl)
            rho = np.clip(1.0 - (c * tl / cos_th) * (1.0 - tl / Rl), 0.0, 1.0)
            absorb = rng.random(li.size) > rho
            done[li[absorb]] = True
            surv = ~absorb
            if surv.any():
                si = li[surv]
                X[si] = P[surv]
                on_boundary[si] = True

    frac_truncated = float((~done).sum()) / n_paths
    est = float(acc.mean())
    err = float(acc.std(ddof=1) / np.sqrt(n_paths))
    return WoStarsResult(est, err, n_paths, acc.copy(), frac_truncated)
