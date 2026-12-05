"""
Motor de movimento browniano refletido + boundary local time, para o problema
de Robin COERCIVO do Laplaciano (Passo 2 do roadmap; direcao de reflexao
generalizada no Passo 3 -- ver oblique.py).

Resolve

    (1/2) Laplace(u) = 0    em D
    du/dn + c u = f          em dD        (n = normal unitaria externa, c > 0)

pela representacao de Feynman-Kac da forma COERCIVA (a analise adversarial
docs/analise-fable5.md, C1/C2, mostrou que a BC com `-c u` cai num autovalor
de Steklov -- mal-posta -- e que a forma com `-` global na integral resolve o
problema ERRADO, com residuo 2cu). Para X o SRBM padrao `dX = dB - n dL`
(pull-back de Skorohod na direcao de reflexao do dominio) e Y_t = e^{-cL_t}u(X_t):

    dY = e^{-cL}[ grad(u).dB - (du/dn + c u) dL ] = e^{-cL}[ grad(u).dB - f dL ],

que telescopa para (L_infinito = infinito em dominio compacto, sem termo de
fronteira residual):

    u(x) = + E^x[ integral_0^inf  e^{ - integral_0^t c dL_s }  f(X_t)  dL_t ].

Sinal GLOBAL `+`; f = du/dn + c u (coercivo). Diferenca para wos.py: em vez de
ABSORVER na fronteira, o caminho REFLETE (raio fixo dx na faixa; pull-back
para dentro quando sairia), e o dado de contorno e' acumulado via local time
em vez de lido uma unica vez no ponto de parada.

O estimador de local time: numa faixa de largura eps ao redor da fronteira
(limiar `r <= eps`), o raio do WOS e' fixo em dx e cada passo contribui o
tempo medio de saida do BM (gerador (1/2)Laplace) de uma bola de raio dx em
R^3, que e' dx^2/3, normalizado pela largura da faixa: tau = dx^2/(2*dim*eps).
O fator 1/2 (docs/analise-fable5.md, C3) e' porque a ocupacao normalizada da
faixa-eps do processo DISTANCIA converge para 2x o local time padrao de
Skorohod -- sem ele o L acumulado fica 2x grande demais. Quando a direcao de
reflexao nao e' a normal (Passo 3), a faixa mede o local time do processo
distancia, que vale (nu.n)*L_gamma; dividir por `reflection_normal_component`
recupera o L_gamma padrao que a formula acima exige (ver oblique.py).

Reprodutibilidade: um Generator explicito e' passado a cada chamada. Nada e'
sorteado de estado global (invariante #4).

Isto NAO e' a interface abstrata PVCSolver -- e' a segunda implementacao
concreta. A abstracao vem no Passo 4, com duas implementacoes reais para extrair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from geowalk.wos import _sample_on_unit_sphere, _sample_on_unit_sphere_batch

# Razao de calibracao dx/eps do estimador de faixa. O vies e' L^=lambda(dx/eps)*ell
# (o relogio de local time escala por lambda; o estimador resolve c->c*lambda vezes
# lambda), com lambda=1 numa razao de calibracao rho*. Medido e versionado
# (docs/notas_dxeps_resultado.md, commits f86fc32/85922a6): rho=1 da +10..15%,
# rho~=0.62 da ~0.5%. VALIDADO em k in {1,2}, theta=0, eps in [0.01, 0.04]; a raiz
# drifta 0.57->0.617 nessa faixa (resíduo O(eps) <=~0.7% num rho fixo). ASSUMIDO
# (nao medido): theta-independencia para theta geodesico, universalidade em grau>=3.
# NAO e' "a raiz" (a raiz se move) -- e' uma calibracao.
RHO_CAL = 0.62

# Alias privado historico. O nome publico e' `RHO_CAL`: esta constante e' API, nao
# interno -- clientes PRECISAM dela para reportar a calibracao do estimador (o
# mapgravy a publica no site). Enquanto era `mapgravy.kernel.reflected._RHO_CAL`
# o import de privado era interno ao repositorio; entre pacotes seria cheiro.
# Mantido para nao quebrar codigo existente.
_RHO_CAL = RHO_CAL


class ReflectedDomain(Protocol):
    """Interface geometrica + dado de Robin que o motor refletido exige.

    `robin_coefficient` pode ser um float (c constante, caso dos Passos 2-3)
    OU um callable `c(p) -> ()/(N,)` (campo positivo sobre a fronteira, caso
    do dominio nao-esferico do Passo 5d: c = (r/R^2)(nu.x^) vira campo). No
    caso campo o motor acumula o funcional de Feynman-Kac exato
    `exp(-integral c(X_s) dL_s)` passo a passo; no caso escalar o caminho de
    codigo original (`c * L_t`) e' preservado byte a byte.
    """

    robin_coefficient: float  # ou callable c(p) -> ()/(N,); ver docstring

    def dist_to_boundary(self, x: np.ndarray) -> np.ndarray:
        """Raio da maior bola centrada em x (positivo dentro). Array-polimorfico:
        (3,)->() ou (N,3)->(N,)."""

    def project(self, x: np.ndarray) -> np.ndarray:
        """Ponto de fronteira mais proximo de x."""

    def outward_normal(self, x: np.ndarray) -> np.ndarray:
        """Normal unitaria externa em x (usada para o pull-back da reflexao)."""

    def reflect(self, x_out: np.ndarray) -> np.ndarray:
        """
        Pull-back de um ponto que saiu de D de volta a fronteira, ao longo da
        DIRECAO DE REFLEXAO do dominio: a normal (projecao) no caso do Passo 2,
        obliqua no Passo 3 (oblique.py). Delegar isto ao dominio e' o que
        generaliza o motor sem tocar o laco de caminhos.
        """

    def robin_f(self, p: np.ndarray) -> np.ndarray:
        """Dado de Robin f = du/dn + c u em p (array-polimorfico: ()/( N,))."""

    def reflection_normal_component(self, p: np.ndarray) -> np.ndarray:
        """
        Componente normal da direcao de reflexao, nu.n (1.0 normal; cos(theta)
        obliquo). O estimador de faixa mede o local time do processo DISTANCIA,
        que vale (nu.n)*L_gamma; o motor divide o incremento por este fator para
        recuperar o L_gamma que a formula de Feynman-Kac exige.
        """


@dataclass
class ReflectedResult:
    """Resultado de uma estimativa refletida num unico ponto."""

    estimate: float          # media de Monte Carlo da contribuicao por caminho
    std_error: float         # erro-padrao da media (sigma / sqrt(N))
    n_paths: int
    contributions: np.ndarray  # contribuicao por caminho, para diagnostico
    frac_truncated: float = 0.0   # fracao de caminhos que esgotaram max_steps
                                  # sem o desconto e^{-cL} morrer (vies exposto)

    def __repr__(self) -> str:
        return (f"ReflectedResult(estimate={self.estimate:.6f}, "
                f"std_error={self.std_error:.2e}, n_paths={self.n_paths})")


def _solve_point_robin_scalar(
    x0: np.ndarray,
    domain: ReflectedDomain,
    rng: np.random.Generator,
    n_paths: int = 10_000,
    dx: float = 1e-2,
    eps: Optional[float] = None,
    max_steps: int = 100_000,
) -> ReflectedResult:
    """
    Referencia ESCALAR (um caminho por vez) para o problema de Robin do
    Laplaciano por browniano refletido. Mantida para o cruzamento com o motor
    em lote `solve_point_robin` (test_batched_matches_scalar) -- mesma
    matematica, laco nao vetorizado.

    Parameters
    ----------
    x0 : array, shape (dim,)
        Ponto de avaliacao, estritamente dentro do dominio.
    domain : ReflectedDomain
        Geometria + dado de Robin + coeficiente c.
    rng : numpy.random.Generator
        Gerador explicito (semente fixa => resultado reproduzivel).
    n_paths : int
        Numero de caminhos refletidos independentes.
    dx : float
        Raio fixo do WOS dentro da faixa; controla a resolucao do local time.
    eps : float, optional
        Largura da faixa (limiar de troca `r <= eps`). Default `dx/_RHO_CAL`
        (rho*~=0.62, a razao de calibracao que zera o vies-lider; ver a constante
        `_RHO_CAL` e docs/notas_dxeps_resultado.md). O default antigo `3*dx`
        (rho=1/3, vies +10..15%) foi RETRATADO. Precisa casar com a normalizacao
        1/eps de tau. Passar `eps` explicito sobrepoe (o cruzamento escalar-vs-lote
        passa eps explicito, entao os dois motores usam a mesma faixa).
    max_steps : int
        Teto de passos por caminho (salvaguarda; o RBM vive para sempre). Na
        pratica o laco para adaptativamente quando o desconto e^{-cL} morre
        (c*local_time > 15); quantos caminhos esgotam o teto ANTES disso e'
        reportado em `ReflectedResult.frac_truncated` (vies exposto, nao
        escondido).

    Returns
    -------
    ReflectedResult
    """
    x0 = np.asarray(x0, dtype=float)
    dim = x0.shape[0]
    if dim != 3:
        raise ValueError("solve_point_robin: tau = dx^2/(2*dim*eps) assume R^3.")
    if eps is None:
        eps = dx / _RHO_CAL          # razao de calibracao rho*~=0.62 (ver _RHO_CAL)
    c_field = domain.robin_coefficient if callable(domain.robin_coefficient) else None
    c = 0.0 if c_field is not None else float(domain.robin_coefficient)
    # A forma coerciva exige c > 0: e' o que faz e^{-cL} morrer e a serie de Feynman-Kac
    # telescopar sem termo de fronteira (cabecalho). c <= 0 constante nao e' um caso
    # degenerado -- e' outro problema (Steklov em c<0, Neumann nao-unico em c=0), e o
    # motor devolveria um numero plausivel. Campo c(p) callable: nao se verifica aqui.
    assert c_field is not None or c > 0.0, (
        f"solve_point_robin: robin_coefficient c={c} deve ser > 0 (forma coerciva "
        "du/dn + c u = f); c<=0 e' o problema errado, nao um caso limite.")
    # Local time PADRAO (convencao dX = dB - n dL). O tempo medio de saida de
    # uma bola de raio dx e' dx^2/dim; a normalizacao 1/(2*eps) da a convencao
    # de Zhou-Cai (cujo L e' o DOBRO do push padrao, pela eq. 2.2 com fator 1/2)
    # traduzida para o L padrao usado na representacao coerciva abaixo.
    tau = dx * dx / (2 * dim * eps)

    contributions = np.empty(n_paths, dtype=float)
    n_truncated = 0

    for i in range(n_paths):
        x = x0.copy()
        local_time = 0.0
        cL = 0.0                     # integral de c(X) dL (caso c campo)
        contrib = 0.0
        converged = False
        for _ in range(max_steps):
            r = domain.dist_to_boundary(x)
            if r > eps:
                # Interior: WOS de raio maximo, exato para Laplace (sem vies).
                x = x + r * _sample_on_unit_sphere(rng, dim)
            else:
                # Faixa junto a fronteira (limiar r <= eps). Acumula o local time
                # PADRAO L_gamma (= L_faixa / (nu.n)) e a contribuicao coerciva
                #     u(x) = + E[ e^{-int c dL} f dL ],   f = du/dnu + c u.
                # ponytail: incremento fixo +1 por passo (o esquema 2dx/0-1-4 do
                # artigo e' so aceleracao; adicionar se o experimento pedir).
                p = domain.project(x)
                dL = tau / domain.reflection_normal_component(p)
                local_time += dL
                if c_field is None:
                    disc = c * local_time    # escalar: caminho original, byte a byte
                else:
                    cL += float(c_field(p)) * dL
                    disc = cL
                contrib += np.exp(-disc) * domain.robin_f(p) * dL
                if disc > 15.0:
                    # Desconto e^{-cL} < e^-15 ~ 3e-7: o resto da integral e'
                    # desprezivel. Para (economia; sem vies).
                    converged = True
                    break
                step = x + dx * _sample_on_unit_sphere(rng, dim)
                if domain.dist_to_boundary(step) < 0.0:
                    # Saiu de D: pull-back Skorohod para a fronteira, ao longo da
                    # direcao de reflexao do dominio (normal=projecao radial;
                    # obliqua no Passo 3 -- ver oblique.py). Antes: project(step).
                    step = domain.reflect(step)
                x = step
        if not converged:
            n_truncated += 1
        contributions[i] = contrib

    mean = float(contributions.mean())
    std_err = float(contributions.std(ddof=1) / np.sqrt(n_paths))
    return ReflectedResult(mean, std_err, n_paths, contributions,
                           float(n_truncated) / n_paths)


def solve_point_robin(
    x0: np.ndarray,
    domain: ReflectedDomain,
    rng: np.random.Generator,
    n_paths: int = 10_000,
    dx: float = 1e-2,
    eps: Optional[float] = None,
    max_steps: int = 100_000,
) -> ReflectedResult:
    """
    Estima u(x0) para o problema de Robin coercivo por browniano refletido,
    avancando os N caminhos EM LOTE (arrays (N,3)) -- a versao vetorizada do
    _solve_point_robin_scalar (mesma matematica; ordem de consumo do RNG
    diferente, entao nao bit-identica ao escalar, mas com sua propria
    reprodutibilidade e validada por cruzamento). Ver spec do motor vetorizado.

    Parameters / Returns: identicos a _solve_point_robin_scalar, EXCETO eps:
    eps : float, optional
        Largura da faixa (limiar de troca `r <= eps`). Default `dx/_RHO_CAL`
        (rho*~=0.62), a razao que zera o vies-lider de calibracao; ver a
        constante `_RHO_CAL` e docs/notas_dxeps_resultado.md. Passar eps
        explicito sobrepoe. O escalar-referencia usa o MESMO default
        `dx/_RHO_CAL` (consistente); o cruzamento escalar-vs-lote passa eps
        explicito de qualquer forma.
    """
    x0 = np.asarray(x0, dtype=float)
    dim = x0.shape[0]
    if dim != 3:
        raise ValueError("solve_point_robin: tau = dx^2/(2*dim*eps) assume R^3.")
    if eps is None:
        eps = dx / _RHO_CAL          # razao de calibracao rho*~=0.62 (ver _RHO_CAL)
    c_field = domain.robin_coefficient if callable(domain.robin_coefficient) else None
    c = 0.0 if c_field is not None else float(domain.robin_coefficient)
    # A forma coerciva exige c > 0: e' o que faz e^{-cL} morrer e a serie de Feynman-Kac
    # telescopar sem termo de fronteira (cabecalho). c <= 0 constante nao e' um caso
    # degenerado -- e' outro problema (Steklov em c<0, Neumann nao-unico em c=0), e o
    # motor devolveria um numero plausivel. Campo c(p) callable: nao se verifica aqui.
    assert c_field is not None or c > 0.0, (
        f"solve_point_robin: robin_coefficient c={c} deve ser > 0 (forma coerciva "
        "du/dn + c u = f); c<=0 e' o problema errado, nao um caso limite.")
    tau = dx * dx / (2 * dim * eps)

    X = np.tile(x0, (n_paths, 1))
    local_time = np.zeros(n_paths)
    cL = np.zeros(n_paths)           # integral de c(X) dL (caso c campo)
    contrib = np.zeros(n_paths)
    done = np.zeros(n_paths, dtype=bool)

    for _ in range(max_steps):
        if done.all():
            break
        r = domain.dist_to_boundary(X)
        active = ~done
        interior = active & (r > eps)
        strip = active & (r <= eps)

        ni = int(interior.sum())
        if ni:
            X[interior] += r[interior, None] * _sample_on_unit_sphere_batch(rng, ni, dim)

        ns = int(strip.sum())
        if ns:
            idx = np.nonzero(strip)[0]
            Xs = X[idx]
            P = domain.project(Xs)
            rnc = domain.reflection_normal_component(P)
            dL = tau / rnc
            lt = local_time[idx] + dL
            local_time[idx] = lt
            if c_field is None:
                disc = c * lt            # escalar: caminho original, byte a byte
            else:
                disc = cL[idx] + c_field(P) * dL
                cL[idx] = disc
            contrib[idx] += np.exp(-disc) * domain.robin_f(P) * dL
            step = Xs + dx * _sample_on_unit_sphere_batch(rng, ns, dim)
            outside = domain.dist_to_boundary(step) < 0.0
            if outside.any():
                step[outside] = domain.reflect(step[outside])
            X[idx] = step
            done[idx[disc > 15.0]] = True

    frac_truncated = float((~done).sum()) / n_paths
    mean = float(contrib.mean())
    std_err = float(contrib.std(ddof=1) / np.sqrt(n_paths))
    return ReflectedResult(mean, std_err, n_paths, contrib.copy(), frac_truncated)
