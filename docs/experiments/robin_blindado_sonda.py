"""SONDA: walk-on-stars com BLINDAGEM — a rota barata funciona?

O núcleo tem blindagem com Dirichlet (`screened.py`, peso `σR/sinh(σR)`) e Robin
com Laplace (`wos_stars.py`, camada simples exata + roleta russa), **nunca as duas
juntas**. Esta sonda mede se juntá-las custa pouco ou muito, ANTES de se escrever
módulo nenhum.

O PROBLEMA, na bola unitária:

    Δu − s·u = 0        no interior            (s ≥ 0, σ = √s)
    ∂u/∂n + c·u = f     na fronteira           (n externa, c > 0, f constante)

VERDADE FECHADA (derivada aqui, e conferida contra um solve radial independente):
a solução regular é `u = A·φ(r)` com `φ(r) = sinh(σr)/(σr)`, e a BC dá

    u(0) = A = f·σ / (σ·cosh σ − sinh σ + c·sinh σ)

Em `s → 0` isso tende a `f/c`, que é a solução constante do Robin harmónico — o
`test_constant_solution_exact` do `wos_stars`. ⇒ o limite serve de controlo.

A ROTA BARATA que se testa: manter a camada simples e a roleta HARMÓNICAS, e
multiplicar cada contribuição pelo peso de sobrevivência `w = σR/sinh(σR)` do
passo. Ela é justificada por um facto exacto — **numa bola o tempo de saída e o
PONTO de saída são independentes** (simetria de rotação), logo
`E[e^{−sτ}|X_τ = z] = σR/sinh(σR)` para todo `z` —, e por uma APROXIMAÇÃO que não
é exacta: o termo de camada simples é colhido num instante INTERMÉDIO do passo, e
a rota barata desconta-o como se fosse no início (variante A) ou no fim
(variante B).

A variante **C** nasceu depois de medir essas duas: Green BLINDADA da bola mais
o peso só nas pernas ANTERIORES.

↩️⚠️⚠️ **«Derivada aqui» era o que esta docstring dizia, e é FALSO — a `G_σ` é a
Eq. (36) do Apêndice A.2 de `Sawhney, Miller, Gkioulekas & Crane, Walk on Stars,
ACM TOG 42(4), 2023`**, idêntica termo a termo; rederivei um resultado de 2023.
⚠️ E o bloqueador que esta sonda diagnostica — o desconto da perna parcial — é o
`Q^{σ,B}` do mesmo apêndice, também fechado, que **depende de `r`** e que os
autores usam exactamente como peso por passo e como probabilidade de roleta
russa. ⇒ **o que falta a este ficheiro para virar módulo é transcrever as
Eqs. (30)–(39) daquele apêndice**, não investigar. A sonda fica porque a verdade
fechada, o oráculo independente e os portões continuam a valer — e porque foi o
diagnóstico dela que levou à literatura certa.

✅ **RESULTADO, medido (semente `20261003`, `N = 20 000`):** a Green blindada está
certa — em `σ → 0` ela É a harmónica, e as três variantes reproduzem o motor
existente em `s = 0` — e **a rota do peso é NEGATIVA**. Em `s = 8`, `c = 1` o termo
do primeiro passo vale `0,5017` da verdade (forma fechada: `Λ_σ/u → ½`) e a sonda
inteira dá `0,5018`: **a recursão acrescenta zero**. ⇒ o bloqueador é o **desconto
de tempo da perna parcial**, não a função de Green. Portões:
`tests/test_robin_blindado.py` (4, os três sabotados a morder).

Reprodução: `python3 docs/experiments/robin_blindado_sonda.py`
"""
from __future__ import annotations

import math
import sys

import numpy as np

from geowalk.wos_stars import (_sample_cap_point, _sample_unit_vector,
                               _ray_unit_sphere_t, _star_radius)


# ---------------------------------------------------------------------------
# 1. a verdade fechada, e um oráculo INDEPENDENTE dela
# ---------------------------------------------------------------------------
def u_fechada(r: float, s: float, c: float, f: float = 1.0) -> float:
    """`u(r)` da solução regular — ver o cabeçalho.

    ⚠️ `s = 0` é o limite harmónico `f/c`, CONSTANTE em `r`, tomado
    explicitamente: a expressão geral é `0/0` ali (numerador e denominador vão
    ambos a zero com σ). É também o controlo da sonda, porque nesse limite o
    protótipo tem de reproduzir o motor que já existe.
    """
    if s <= 0.0:
        return f / c
    sg = math.sqrt(s)
    A = f * sg / (sg * math.cosh(sg) - math.sinh(sg) + c * math.sinh(sg))
    if r <= 0.0:
        return A
    return A * math.sinh(sg * r) / (sg * r)


def u_radial_fd(r0: float, s: float, c: float, f: float = 1.0,
                n: int = 4000) -> float:
    """`u(r0)` por diferenças finitas no problema RADIAL — oráculo do oráculo.

    `(1/r²)(r²u′)′ − s·u = 0` em `(0,1)`, `u′(0) = 0` por simetria,
    `u′(1) + c·u(1) = f`. Não usa `sinh` em sítio nenhum, logo um erro de álgebra
    na forma fechada não se reproduz aqui.
    """
    h = 1.0 / n
    r = np.arange(n + 1) * h
    A = np.zeros((n + 1, n + 1))
    b = np.zeros(n + 1)
    #: na origem: u(r) ≈ u0 + Δu(0)r²/6 ⇒ Δu(0) = 6(u1 − u0)/h²
    A[0, 0] = -6.0 / h**2 - s
    A[0, 1] = 6.0 / h**2
    for i in range(1, n):
        rp, rm = r[i] + h / 2.0, r[i] - h / 2.0
        A[i, i - 1] = rm**2 / (h**2 * r[i] ** 2)
        A[i, i + 1] = rp**2 / (h**2 * r[i] ** 2)
        A[i, i] = -(rp**2 + rm**2) / (h**2 * r[i] ** 2) - s
    #: BC na fronteira, derivada de um lado a 2.ª ordem
    A[n, n - 2] = 1.0 / (2.0 * h)
    A[n, n - 1] = -4.0 / (2.0 * h)
    A[n, n] = 3.0 / (2.0 * h) + c
    b[n] = f
    u = np.linalg.solve(A, b)
    return float(np.interp(r0, r, u))


# ---------------------------------------------------------------------------
# 2. o protótipo: a caminhada do `wos_stars` com o peso de sobrevivência
# ---------------------------------------------------------------------------
def _peso_de_sobrevivencia(s: float, R: float) -> float:
    """`E[e^{−sτ}]` para a saída da bola de raio `R` — o peso do `screened.py`.

    ⚠️ Estável em `σR → 0`: `x/sinh(x) → 1`, e a divisão directa perde dígitos.
    """
    if s <= 0.0:
        return 1.0
    x = math.sqrt(s) * R
    if x < 1e-8:
        return 1.0 - x * x / 6.0
    return x / math.sinh(x)


def _amostra_calota_blindada(x: np.ndarray, R: float, sg: float, rng):
    """O `_sample_cap_point` com a Green BLINDADA da bola em vez da harmónica.

    A Green de Dirichlet de `Δ − σ²` na bola `B(0,R)` com a fonte no CENTRO sai
    em forma fechada (radial, duas exponenciais, uma condição de salto e
    `G(R) = 0`):

        G_σ(r) = sinh(σ(R − r)) / (4π·r·sinh(σR))

    ⚠️⚠️ **E em `σ → 0` ela É a harmónica**: `sinh(σ(R−r))/sinh(σR) → 1 − r/R`,
    logo `G_σ → (1/4πr)(1 − r/R) = (1/4π)(1/r − 1/R)`, que é o que o
    `_sample_cap_point` usa. ⇒ o factor `(1 − r/R)` do motor existente é o
    **caso particular** `σ = 0` de `sinh(σ(R−r))/sinh(σR)`, e é por isso que a
    blindagem entra como substituição de um factor e não como motor novo.

    Devolve `(z, Λ_σ)` com `Λ_σ = ∫_calota G_σ dA`, também fechado:

        Λ_σ = [cosh(σ(R−d)) − cosh(σ(R−r_max))] / (2·a·σ·sinh(σR))

    e `σ → 0` reproduz o `Λ` harmónico (conferido no limite, à mão e no portão).

    ⚠️⚠️ **RISCO NUMÉRICO MEDIDO: o `Λ_σ` cancela a `σR` pequeno.** Ele é uma
    diferença de dois `cosh` ambos `≈ 1` para dar `~10⁻¹⁰`; em `σ = 10⁻⁵`
    perdem-se onze dígitos e o acordo com a forma harmónica fica em `1,6×10⁻⁶`
    em vez de na precisão da máquina. Nesta sonda não incomoda (o alvo é
    `s = O(1)`), mas **um módulo precisa da expansão em série para `σR` pequeno**,
    como o `_peso_de_sobrevivencia` abaixo já faz para `x/sinh(x)`. Portão:
    `tests/test_robin_blindado.py::test_a_GREEN_BLINDADA_*`.
    """
    a = float(np.linalg.norm(x))
    d = 1.0 - a
    r_max = min(R, 1.0 + a)
    if r_max <= d:
        return None, 0.0
    shR = math.sinh(sg * R)
    ch_d = math.cosh(sg * (R - d))
    ch_m = math.cosh(sg * (R - r_max))
    Lam = (ch_d - ch_m) / (2.0 * a * sg * shR)
    #: amostra r com pdf ∝ sinh(σ(R−r)) em [d, r_max]; a CDF inverte-se em
    #: forma fechada por `acosh`, como a harmónica se inverte por raiz quadrada
    u = rng.random()
    alvo = ch_d - u * (ch_d - ch_m)
    r = R - math.acosh(max(1.0, alvo)) / sg
    r = min(max(r, d), r_max)
    xhat = x / a
    cos_psi = np.clip((1.0 + a * a - r * r) / (2.0 * a), -1.0, 1.0)
    sin_psi = math.sqrt(max(0.0, 1.0 - cos_psi * cos_psi))
    e1 = np.cross(xhat, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.cross(xhat, np.array([0.0, 1.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(xhat, e1)
    phi = 2.0 * np.pi * rng.random()
    z = cos_psi * xhat + sin_psi * (np.cos(phi) * e1 + np.sin(phi) * e2)
    return z, Lam


def _fator_de_green(r: float, R: float, sg: float) -> float:
    """`4π·r·G(r)` — o factor que a refletância e o `Λ` partilham.

    Harmónico (`σ = 0`): `1 − r/R`. Blindado: `sinh(σ(R−r))/sinh(σR)`.
    """
    if sg <= 0.0:
        return 1.0 - r / R
    return math.sinh(sg * (R - r)) / math.sinh(sg * R)


def sonda(x0, s: float, c: float, f: float, rng, n_paths: int = 20000,
          eps: float = 1e-3, max_steps: int = 10000, variante: str = "A"):
    """Média de `n_paths` caminhadas; `variante` em `{"A", "B"}` — ver cabeçalho.

    Devolve `(estimativa, barra, fracao_truncada)`. A caminhada é a do
    `solve_point_robin_exact`, passo por passo, com UMA linha acrescentada: o
    peso. Ficar fiel a ela é o ponto — se divergir, a sonda deixa de medir o que
    diz medir.
    """
    assert variante in ("A", "B", "C"), variante
    sg = math.sqrt(s) if s > 0.0 else 0.0
    x0 = np.asarray(x0, dtype=float)
    contribs = np.empty(n_paths)
    n_trunc = 0
    for i in range(n_paths):
        x = x0.copy()
        acc = 0.0
        surv = 1.0
        on_boundary = False
        truncated = True
        for _ in range(max_steps):
            a = float(np.linalg.norm(x))
            R = _star_radius(a, c, eps)
            alpha = 0.5 if on_boundary else 1.0
            w = _peso_de_sobrevivencia(s, R)
            if variante == "C" and sg > 0.0:
                z, Lam = _amostra_calota_blindada(x, R, sg, rng)
            else:
                z, Lam = _sample_cap_point(x, R, rng)
            if z is not None:
                #: na variante C o desconto DENTRO da excursão já vive na Green
                #: blindada; o `surv` desconta só o tempo dos passos ANTERIORES
                desconto = surv * w if variante == "B" else surv
                acc += desconto * (Lam / alpha) * f
            surv *= w
            v = _sample_unit_vector(rng)
            if on_boundary and (x @ v) > 0.0:
                v = -v
            t_sph = _ray_unit_sphere_t(x, v)
            if t_sph <= R:
                p = x + t_sph * v
                r = t_sph
                cos_th = float(p @ (p - x)) / (np.linalg.norm(p) * r)
                g = _fator_de_green(r, R, sg if variante == "C" else 0.0)
                rho = 1.0 - (c * r / cos_th) * g
                rho = min(1.0, max(0.0, rho))
                if rng.random() > rho:
                    truncated = False
                    break
                x = p
                on_boundary = True
            else:
                x = x + R * v
                on_boundary = False
        if truncated:
            n_trunc += 1
        contribs[i] = acc
    return (float(contribs.mean()),
            float(contribs.std(ddof=1) / math.sqrt(n_paths)),
            n_trunc / n_paths)


def main() -> int:
    f, c_list, s_list = 1.0, (0.5, 1.0), (0.0, 0.5, 2.0, 8.0)
    #: ⚠️⚠️ **NÃO a origem.** Em `a = |x| = 0` o `_sample_cap_point` devolve
    #: `None` por desenho (`r_max <= d`), porque ali a calota é um evento de
    #: medida nula — e para a caminhada que COMEÇA lá isso deixa de ser nulo:
    #: perde-se a contribuição dominante de todos os caminhos. Medido ao
    #: escrever esta sonda: dava `1,49` onde a verdade é `2,0`, no caso `s = 0`
    #: em que o protótipo é o motor existente — e eu quase li isso como «a rota
    #: barata falha». É o mesmo ponto que o `test_constant_solution_exact` usa.
    x0 = np.array([0.3, 0.2, 0.1])
    r0 = float(np.linalg.norm(x0))

    print(f"1. A FORMA FECHADA CONTRA O SOLVE RADIAL  (r = {r0:.5f}, sem Monte Carlo)")
    print(f"{'s':>6} {'c':>5} {'fechada':>11} {'FD radial':>11} {'rel':>9}")
    pior = 0.0
    for c in c_list:
        for s in s_list:
            a_, b_ = u_fechada(r0, s, c, f), u_radial_fd(r0, s, c, f)
            rel = abs(a_ / b_ - 1.0)
            pior = max(pior, rel)
            print(f"{s:6.2f} {c:5.2f} {a_:11.6f} {b_:11.6f} {rel:9.2e}")
    print(f"   pior desvio relativo: {pior:.2e}"
          f"  {'OK' if pior < 1e-4 else '*** DIVERGEM ***'}\n")

    print("2. A ROTA BARATA CONTRA A VERDADE  (N = 20 000, semente 20261003)")
    print(f"{'s':>6} {'c':>5} {'verdade':>10} {'A':>10} {'B':>10} "
          f"{'C':>10} {'barra_C':>8} {'A/ver':>8} {'B/ver':>8} "
          f"{'C/ver':>8} {'trunc':>7}")
    for c in c_list:
        for s in s_list:
            ver = u_fechada(r0, s, c, f)
            eA, bA, tA = sonda(x0, s, c, f,
                               np.random.default_rng(20261003), variante="A")
            eB, bB, _ = sonda(x0, s, c, f,
                              np.random.default_rng(20261003), variante="B")
            eC, bC, tC = sonda(x0, s, c, f,
                               np.random.default_rng(20261003), variante="C")
            print(f"{s:6.2f} {c:5.2f} {ver:10.5f} {eA:10.5f} {eB:10.5f} "
                  f"{eC:10.5f} {bC:8.5f} {eA/ver:8.4f} {eB/ver:8.4f} "
                  f"{eC/ver:8.4f} {tC:7.2%}")
    print("\n3. ONDE A VARIANTE C PERDE: o PRIMEIRO termo contra a RECURSÃO")
    print("   (Λ_σ é o termo de camada simples do passo inicial, SEM caminhada)")
    print(f"{'s':>6} {'c':>5} {'R':>7} {'Lam_s*f':>10} {'/verdade':>10} "
          f"{'C/verdade':>11} {'recursao':>10}")
    for c in c_list:
        for s in s_list:
            if s <= 0.0:
                continue
            sg = math.sqrt(s)
            R = _star_radius(r0, c, 1e-3)
            _z, Lam = _amostra_calota_blindada(x0, R, sg,
                                               np.random.default_rng(0))
            ver = u_fechada(r0, s, c, f)
            eC, _b, _t = sonda(x0, s, c, f,
                               np.random.default_rng(20261003), variante="C")
            print(f"{s:6.2f} {c:5.2f} {R:7.4f} {Lam*f:10.5f} {Lam*f/ver:10.4f} "
                  f"{eC/ver:11.4f} {(eC - Lam*f)/ver:10.4f}")
    print("   ⇒ a coluna `recursao` e' o que a caminhada acrescenta ao primeiro")
    print("     termo. Se ela vai a zero enquanto `/verdade` fica em ~0,5, o que")
    print("     falha nao e' a Green blindada -- e' o DESCONTO DE TEMPO da perna")
    print("     que pousa na fronteira antes da esfera da bola.")

    print("\nVEREDICTO: a Green BLINDADA esta' certa (a variante C e' a melhor das")
    print("tres em toda a linha, e em s=0 as tres reproduzem o motor existente), e")
    print("o que NAO esta' certo e' o DESCONTO DE TEMPO: `sigma*R/sinh(sigma*R)`")
    print("desconta uma saida COMPLETA da bola de raio R, quando a perna que pousa")
    print("na fronteira percorre so' r < R. Com c=1 o raio da estrela e' 4,82 e o")
    print("percurso tipico ~0,6: o peso mata a reflexao que carrega metade da")
    print("resposta. ⇒ o modulo exige o desconto CONDICIONADO ao ponto de chegada.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
