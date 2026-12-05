"""
Problema de Dirichlet EXTERIOR do Laplaciano via transformada de Kelvin
(Passo 3.5a).

O PVCG vive no exterior da Terra (Laplace(T)=0 em |x|>R, T->0 no infinito), onde
o BM 3D e' TRANSIENTE -- o motor interior recorrente nao se aplica direto. A
inversao pela esfera de raio R,

    y = R^2 x / |x|^2   (involucao; |x|=R e' identidade; |x|->inf <=> y->0),

mapeia o exterior no interior de uma bola. O Kelvin transform em R^3,
T~(y) = (R/|y|) T(R^2 y/|y|^2), leva a harmonica exterior (com T->0 no infinito)
numa harmonica interior com o MESMO dado g na esfera. Logo:

    para x0 exterior:  y0 = R^2 x0/|x0|^2;  T~(y0) via WoS interior;
                       T(x0) = (R/|x0|) T~(y0).

O fator R/|x0| e' deterministico -- reescala estimativa, erro-padrao e
contribuicoes. O motor WoS interior (wos.solve_point) e' reusado INTOCADO.

HIPOTESE: vale para o problema exterior REGULAR, T->0 no infinito (a condicao de
unicidade que o fator de Kelvin codifica: "decai no infinito" <=> "limitada na
origem"). Sem ela a solucao exterior nao e' unica.
"""

from __future__ import annotations

import numpy as np

from geowalk.ellipsoid_graph import EllipsoidGraph
from geowalk.oblique import ObliqueBall
from geowalk.ray_graph import ray_graph_t
from geowalk.reflected import ReflectedResult, solve_point_robin
from geowalk.sphere import _BallGeometry
from geowalk.wos import WoSResult, solve_point
from geowalk.wos_stars import (WoStarsResult, solve_point_robin_exact,
                               solve_point_robin_exact_batched)
from geowalk.wos_stars_graph import (solve_point_robin_inscribed,
                                     solve_point_robin_inscribed_batched)


class KelvinDirichletExterior:
    """Resolve o Dirichlet exterior reusando o motor interior via Kelvin."""

    def __init__(self, interior_domain, radius: float = 1.0):
        # interior_domain: dominio Dirichlet interior na esfera de raio R,
        # expondo dist_to_boundary/project/boundary_value (protocolo de wos.py)
        # com boundary_value = g (o mesmo dado do problema exterior).
        self.interior = interior_domain
        self.radius = float(radius)

    def to_interior(self, x0: np.ndarray) -> np.ndarray:
        """Inversao pela esfera: y = R^2 x / |x|^2 (exterior <-> interior)."""
        x0 = np.asarray(x0, dtype=float)
        return self.radius ** 2 * x0 / float(x0 @ x0)

    def solve(self, x0: np.ndarray, rng, n_paths: int = 10_000,
              eps: float = 1e-4, max_steps: int = 10_000) -> WoSResult:
        x0 = np.asarray(x0, dtype=float)
        y0 = self.to_interior(x0)
        res = solve_point(y0, self.interior, rng, n_paths=n_paths,
                          eps=eps, max_steps=max_steps)
        factor = self.radius / float(np.linalg.norm(x0))   # fator de Kelvin
        return WoSResult(res.estimate * factor, res.std_error * factor,
                         res.n_paths, res.contributions * factor)


class _MonopoleInterior(_BallGeometry):
    """Dominio interior para o exterior T = 1/|x|: g = 1/R (constante) em |x|=R."""

    def boundary_value(self, p: np.ndarray) -> float:
        return 1.0 / self.radius

    def exact_exterior(self, x0: np.ndarray) -> float:
        return 1.0 / float(np.linalg.norm(x0))


class _DipoleInterior(_BallGeometry):
    """Dominio interior para o exterior T = (x.d)/|x|^3: g = (p.d)/R^3 em |x|=R."""

    def __init__(self, radius: float = 1.0, d=(1.0, 0.0, 0.0)):
        super().__init__(radius)
        self.d = np.asarray(d, dtype=float)

    def boundary_value(self, p: np.ndarray) -> float:
        p = np.asarray(p, dtype=float)
        return float(p @ self.d / self.radius ** 3)

    def exact_exterior(self, x0: np.ndarray) -> float:
        x0 = np.asarray(x0, dtype=float)
        return float(x0 @ self.d / np.linalg.norm(x0) ** 3)


class KelvinObliqueNeumann:
    """
    Neumann OBLIQUO c=0 exterior via Kelvin: reduz ao Robin obliquo interior
    (c=cos(theta)/R) e reusa o motor de reflexao obliqua. Recupera
    T(x0) = (R/|x0|) T~(y0), y0 = R^2 x0/|x0|^2. Vale para o problema exterior
    REGULAR (T->0 no infinito). Motor refletido INTOCADO.

    Honestidade sobre a acuracia:
    (a) A reducao de Kelvin e TODOS os sinais (mu = cos(theta) n - sin(theta) tau,
        c = cos(theta)/R, delta_g = -[cos(theta) dT/dn + sin(theta) dT/dtau]) sao
        EXATOS -- residuo maximo 5.7e-11 por diferenca finita (R em {0.5,1,2},
        theta em {0..80deg}), e a assinatura de sinal errado e' de outra escala
        (+90.7% em theta=30, +127.5% em theta=45). Medido em
        experiments/kelvin_oblique_convergence.py (seed 20260709), Partes A e C.

    (b) RETRATADO. Uma versao anterior deste docstring afirmava que o residuo
        ~6-16% "CONVERGE a verdade com dx, so devagar", citando
        +8.3%@dx=0.006 -> +7.6%@0.003 -> +6.0%@0.0015. Aqueles numeros vinham de
        um script scratchpad/ que nunca foi versionado. Re-medido: NAO CONVERGE.
        Com eps=dx, refinar dx por 16x (0.024 -> 0.0015) deixa o erro em
        +7.7..+10.0% (theta=0) e +9.6..+11.9% (theta=30, CRESCENDO). Expoente
        ajustado p ~ 0.
        CAUSA (Parte D): o vies e' funcao de dx/eps, nao de dx nem de eps
        isolados -- e troca de SINAL: +7.7% em dx/eps=1, -3.8% em 0.5, -9.7% em
        0.25. A convencao eps=dx prende a razao em 1, entao nenhum refino
        conjunto o remove.

    (c) Logo o teste valida o MECANISMO (reducao + transformada obliqua-Robin +
        estrutura em theta/sinal/ancora theta=0), nao a acuracia fina. E a
        acuracia fina NAO se conserta refinando dx neste motor: exige trocar o
        estimador de faixa pelo de reflexao exata (walk-on-stars/Walkin' Robin,
        Passo 3.6), que nao tem faixa-eps. Ver draft.md Sec 4.5.
    """

    def __init__(self, interior_domain, radius: float = 1.0):
        self.interior = interior_domain   # dominio Robin obliquo interior (fornece robin_f=delta_g, c, mu)
        self.radius = float(radius)

    def to_interior(self, x0: np.ndarray) -> np.ndarray:
        x0 = np.asarray(x0, dtype=float)
        return self.radius ** 2 * x0 / float(x0 @ x0)

    def solve(self, x0: np.ndarray, rng, n_paths: int = 10_000,
              dx: float = 1e-2, eps=None, max_steps: int = 100_000) -> ReflectedResult:
        x0 = np.asarray(x0, dtype=float)
        y0 = self.to_interior(x0)
        res = solve_point_robin(y0, self.interior, rng, n_paths=n_paths,
                                dx=dx, eps=eps, max_steps=max_steps)
        factor = self.radius / float(np.linalg.norm(x0))
        return ReflectedResult(res.estimate * factor, res.std_error * factor,
                               res.n_paths, res.contributions * factor,
                               res.frac_truncated)


class KelvinNormalNeumannExact:
    """
    Neumann NORMAL c=0 exterior via Kelvin, resolvido pelo motor EXATO (walk-on-
    stars) em vez do de faixa. Reduz ao Robin NORMAL interior (c=1/R em |p|=R) e
    reusa solve_point_robin_exact INTOCADO -- que reflete pela normal e nao tem
    faixa-eps, logo SEM o vies O(eps) do motor de faixa (CLAUDE.md 1.1).

    So NORMAL: a imagem-Kelvin so e normal em theta=0 (gravidade radial = normal).
    theta>0 tem direcao de reflexao obliqua mu=cos p_hat - sin tau, que o motor
    exato nao trata (Caminho 2 ramificado). Passe um interior com theta=0.

    Recupera T(x0)=(R/|x0|) T~(y0), y0=R^2 x0/|x0|^2. Vale para o exterior REGULAR
    (T->0 no infinito). `eps` aqui e o PISO do raio da estrela do WoStars, nao uma
    largura de faixa (em c<=1/2 sequer e usado; R=2 fixo).
    """

    def __init__(self, interior_domain, radius: float = 1.0):
        self.interior = interior_domain
        self.radius = float(radius)

    def to_interior(self, x0: np.ndarray) -> np.ndarray:
        x0 = np.asarray(x0, dtype=float)
        return self.radius ** 2 * x0 / float(x0 @ x0)

    def solve(self, x0: np.ndarray, rng, n_paths: int = 10_000,
              eps: float = 1e-3, max_steps: int = 10_000,
              batched: bool = False) -> WoStarsResult:
        # batched=True usa o motor EM LOTE (solve_point_robin_exact_batched): mesmo
        # resultado estatistico, ~ordens mais rapido quando o datum e' batch-capavel
        # (o custo dominante e' a sintese do dado -- ver a nota no wos_stars). NAO
        # bit-identico ao escalar; default False preserva o comportamento historico.
        solve_fn = solve_point_robin_exact_batched if batched else solve_point_robin_exact
        x0 = np.asarray(x0, dtype=float)
        y0 = self.to_interior(x0)
        res = solve_fn(y0, self.interior, rng, n_paths=n_paths,
                       eps=eps, max_steps=max_steps)
        factor = self.radius / float(np.linalg.norm(x0))       # fator de Kelvin
        return WoStarsResult(res.estimate * factor, res.std_error * factor,
                             res.n_paths, res.contributions * factor,
                             res.frac_truncated)


def _ray_intersect_graph(x: np.ndarray, v: np.ndarray, dom) -> float:
    """Interseccao raio-fronteira do GRAFO: repassa `dom.graph` (a propria
    `_GraphNeumannInterior`, Task 1) a `ray_graph_t`. Assinatura exigida por
    `solve_point_robin_inscribed(..., ray_intersect=...)`."""
    return ray_graph_t(x, v, dom.graph)


class KelvinNormalNeumannExactGraph:
    """
    Neumann NORMAL c=0 exterior via Kelvin sobre o esferoide oblato (grafo,
    `_GraphNeumannInterior`/`_DipoleGraphNeumannInterior`), resolvido pelo
    motor de BOLA INSCRITA (`geowalk.wos_stars_graph.solve_point_robin_
    inscribed`) em vez do motor exato da bola (Approach 2 do P9, nao Approach
    1). Espelha `KelvinNormalNeumannExact` (:145) byte a byte na escrituracao
    de Kelvin -- `to_interior` (y0 = R^2 x0/|x0|^2) e o fator R/|x0| -- trocando
    so' o motor interior e a interseccao raio-fronteira (`ray_graph_t` em vez
    da esfera unitaria, ja' que a fronteira e' o grafo, nao |x|=R).

    FAITHFUL MOVE de `spike_estrelado.resolve_grafo.resolve_grafo` (mapmag,
    Task 4 do spike P9): mesma aritmetica, mesmos numeros. Unica diferenca de
    forma e' que la' o raio de inversao vinha sempre de `dominio.R` (sem
    parametro separado); aqui `radius` e' um argumento explicito do
    construtor -- como em `KelvinNormalNeumannExact` -- que default para
    `interior_domain.R` quando omitido, entao o comportamento default e'
    identico.

    `interior_domain` : expoe `.graph` (=self, `EllipsoidGraph`/
    `GraphOverSphere`), `.R`, `.robin_coefficient` (campo callable c(p)),
    `.robin_f`, `.dist_to_boundary`, `.outward_normal`, `.project` e, para a
    fronteira curva (Task 5), `.enclosing_ball_radius`/`.c_sup` (Task 1 --
    `solve_point_robin_inscribed` os le' via `getattr` com default seguro
    quando ausentes).

    `motor` : motor interior injetavel. Default `solve_point_robin_inscribed`
    (escalar, aceita `ray_intersect` pluggable -- por isso so' o default
    recebe `ray_intersect=_ray_intersect_graph` aqui). Tambem aceita
    `solve_point_robin_inscribed_batched`, que hardcoda `ray_graph_t_batch`
    internamente e por isso NAO recebe esse parametro (mesma nota do
    `resolve_grafo` original).
    """

    def __init__(self, interior_domain, radius: float | None = None):
        self.interior = interior_domain
        self.radius = (float(radius) if radius is not None
                       else float(interior_domain.R))

    def to_interior(self, x0: np.ndarray) -> np.ndarray:
        """Inversao pela esfera: y = R^2 x / |x|^2 (exterior <-> interior)."""
        x0 = np.asarray(x0, dtype=float)
        return self.radius ** 2 * x0 / float(x0 @ x0)

    def solve(self, x0: np.ndarray, rng: np.random.Generator,
             n_paths: int = 10_000,
             motor=solve_point_robin_inscribed, **kw) -> WoStarsResult:
        x0 = np.asarray(x0, dtype=float)
        y0 = self.to_interior(x0)
        if motor is solve_point_robin_inscribed:
            kw.setdefault("ray_intersect", _ray_intersect_graph)
        res = motor(y0, self.interior, rng, n_paths=n_paths, **kw)
        factor = self.radius / float(np.linalg.norm(x0))       # fator de Kelvin
        out = WoStarsResult(res.estimate * factor, res.std_error * factor,
                            res.n_paths, res.contributions * factor,
                            res.frac_truncated)
        # repassa o contador de clamp (atributo dinamico em `res`, ver
        # wos_stars_graph.py); a rescala de Kelvin nao afeta contagens.
        out.n_clamped = getattr(res, "n_clamped", 0)
        out.frac_clamped = getattr(res, "frac_clamped", 0.0)
        return out


def exterior_neumann_normal(datum, radius: float = 1.0):
    """
    Entrada PUBLICA do Neumann NORMAL exterior com dado de contorno arbitrario.

    Devolve o dominio interior (imagem de Kelvin) pronto para
    `KelvinNormalNeumannExact`. `datum` e' um callable (...,3)->(...,) avaliado na
    esfera |p|=radius, com a convencao do dado do problema exterior:

        datum(p) = -dF/dn  na normal EXTERNA (n = p_hat)

    -- delta_g na gravimetria, B_r no geomagnetismo (pois B = -grad V). E' o que
    `harmonics.synth(kind='neg_dr')` produz.

    Existe para que a camada de dominio nao precise importar `_ObliqueNeumannInterior`
    (privado) nem saber que theta=0 e' o caso normal.
    """
    return _ObliqueNeumannInterior(theta=0.0, radius=float(radius), datum=datum)


class _ObliqueNeumannInterior(ObliqueBall):
    """
    Imagem-Kelvin (interior) do Neumann obliquo c=0 exterior com um datum de
    contorno ARBITRARIO na esfera de inversao |p|=R. Puro: 'datum' e' um callable
    (...,3)->(...,), sem semantica de gravidade. c=cos(theta)/R; a direcao de
    reflexao interior e' mu = cos(theta) p_hat - sin(theta) tau (SINAL MENOS no
    tangente, forcado pela inversao de Kelvin -- ver draft 3.4 e as notas
    anti-sinal do Passo 3.5b). robin_f = datum.
    """

    def __init__(self, theta, radius, datum, wind=(0.0, 0.0, 1.0)):
        super().__init__(theta, radius=radius,
                         robin_coefficient=float(np.cos(theta)) / float(radius),
                         wind=wind)
        self._datum = datum

    def _nu(self, p):
        p = np.asarray(p, dtype=float)
        p_hat = p / np.linalg.norm(p, axis=-1, keepdims=True)
        return self._cos * p_hat - self._sin * self._tangent(p_hat)   # mu (MENOS)

    def robin_f(self, p):
        return np.asarray(self._datum(np.asarray(p, dtype=float)), dtype=float)


class _DipoleObliqueNeumannInterior(_ObliqueNeumannInterior):
    """
    Dominio interior obliquo-Robin do problema Neumann obliquo c=0 exterior cujo
    gabarito e' o dipolo T=(x.d)/|x|^3. datum = seu proprio delta_g do dipolo
    (delta_g = -[cos(theta) dT/dn + sin(theta) dT/dtau]) na esfera FISICA de raio r.

    CASO GERAL r != R (contorno NAO e' a esfera de inversao; draft.md Sec 3.4).
    A inversao tem raio `radius` = R; o contorno fisico tem raio `boundary_radius`
    = r (default r=R). A imagem de Kelvin da esfera |x|=r e' a esfera |y|=rho com
      rho = R^2 / r,
    logo esta bola interior tem raio rho (nao R, nao r), o coeficiente coercivo e'
      c = cos(theta)/rho = (r/R^2) cos(theta)
    (herdado da base, que faz c=cos(theta)/radius com radius=rho), e o dado
    transformado que o motor interior consome no ponto de contorno interior p
    (|p|=rho) e'
      f(p) = (r/R)^3 * delta_g(x),   x = (r/rho) p = (r^2/R^2) p   (|x|=r).
    Derivacao verificada por diferenca finita (residuo BC ~1e-11, r<R e r>R,
    theta ate 80deg): ver test_exterior.test_general_r_bc_is_exact_by_finite_difference.
    Em r=R: rho=R, o mapa e' identidade e (r/R)^3=1 -> reduz byte-a-byte ao caso
    ja validado.

    RESSALVA DE ESCOPO: aqui o contorno e' uma ESFERA de raio r (n = x_hat, entao
    nu_theta . x_hat = cos theta). O caso de topografia real (n != x_hat, onde a
    coercividade passa a depender de nu_theta . x_hat, nao de cos theta) NAO e'
    coberto -- e' dominio nao-esferico, fora de escopo (Sec 3.4/Sec 7 do 3.5b).
    """

    def __init__(self, theta: float, radius: float = 1.0, d=(1.0, 0.0, 0.0),
                 wind=(0.0, 0.0, 1.0), boundary_radius=None):
        self.d = np.asarray(d, dtype=float)
        self._R = float(radius)                                  # esfera de INVERSAO
        self._r = self._R if boundary_radius is None else float(boundary_radius)  # contorno FISICO
        rho = self._R ** 2 / self._r                             # raio da bola interior (imagem)
        super().__init__(theta, radius=rho, datum=self._dipole_datum, wind=wind)

    def _grad_dipole(self, x: np.ndarray) -> np.ndarray:
        # grad de T=(x.d)/|x|^3: |x|^-3 d - 3 (x.d) |x|^-5 x.
        x = np.asarray(x, dtype=float)
        r = np.linalg.norm(x, axis=-1, keepdims=True)
        xd = np.sum(x * self.d, axis=-1, keepdims=True)
        return self.d / r**3 - 3.0 * xd * x / r**5

    def _dipole_delta_g(self, x: np.ndarray) -> np.ndarray:
        """delta_g = -dT/ds_theta no ponto FISICO x (|x|=r), s_theta=cos n + sin tau."""
        x = np.asarray(x, dtype=float)
        x_hat = x / np.linalg.norm(x, axis=-1, keepdims=True)
        tau = self._tangent(x_hat)
        grad = self._grad_dipole(x)
        dTdn = np.sum(grad * x_hat, axis=-1)
        dTdtau = np.sum(grad * tau, axis=-1)
        return -(self._cos * dTdn + self._sin * dTdtau)

    def _dipole_datum(self, p: np.ndarray) -> np.ndarray:
        """Dado transformado no contorno interior p (|p|=rho): (r/R)^3 delta_g(x)."""
        p = np.asarray(p, dtype=float)
        x = (self._r ** 2 / self._R ** 2) * p                    # ponto fisico, |x|=r
        return (self._r / self._R) ** 3 * self._dipole_delta_g(x)

    def exact_exterior(self, x0: np.ndarray) -> float:
        x0 = np.asarray(x0, dtype=float)
        return float(x0 @ self.d / np.linalg.norm(x0) ** 3)


class _GraphNeumannInterior(EllipsoidGraph):
    """
    Imagem-Kelvin (interior) do Neumann NORMAL c=0 exterior sobre um esferoide
    oblato, com um datum de contorno ARBITRARIO. Puro (invariante #1): 'datum'
    e' um callable (...,3)->(...,), sem semantica de gravidade.

    E' o analogo NAO-ESFERICO de _DipoleObliqueNeumannInterior (o gabarito r!=R
    esferico), com o contorno FISICO = esferoide oblato de raio geocentrico
    r_ell(x^) e semi-eixo equatorial = R (o proprio raio de inversao de Kelvin).
    A imagem interior de Kelvin e' o grafo rho*(x^) = R^2/r_ell(x^) (EllipsoidGraph
    da Task 1), onde o motor refletido caminha.

    DIRECAO DE REFLEXAO -- por que reflexao NORMAL no grafo esta' correta. A
    transformada da BC exterior (draft.md Sec 3.4; CLAUDE.md Sec 5d) leva a
    direcao de reflexao interior a mu = nu - 2(nu.x^)x^ (Householder da normal
    FISICA nu do esferoide atraves do raio x^). Para um grafo radial r=r(x^) a
    normal (nao-normalizada) e' x^ - (1/r) grad_S r; como grad_S(rho*)/rho* =
    -grad_S(r_ell)/r_ell (pois rho* = R^2/r_ell), a normal do grafo e'
    x^ + (1/r_ell) grad_S r_ell = a normal fisica com a componente TANGENCIAL
    invertida = exatamente mu (a menos de sinal). Logo mu e' colinear com a
    normal do grafo, e a reflexao NORMAL de EllipsoidGraph JA caminha na direcao
    da transformada -- sem termo obliquo.

    CAMPOS DA TRANSFORMADA (o gabarito esferico c=(r/R^2)(nu.x^), f=(r/R)^3 dg
    viram CAMPOS na fronteira). O declive |grad_S r/r| se conserva pela inversao,
    entao nu.x^ = n_grafo.p^ (= cos(beta), o mesmo dos dois lados); e r_ell/R^2 =
    1/|p| (pois |p| = rho* = R^2/r_ell). Logo o coeficiente coercivo e' o campo

        c(p) = (n_grafo(p) . p^) / |p|,

    positivo sempre que n_grafo.p^ > 0 (nu quase-radial na Terra), e o datum e'
    avaliado no ponto FISICO x = (R^2/|p|^2) p (|x| = r_ell, = inversao de p) e
    escalado por (r_ell/R)^3 = (R/|p|)^3 -- feito na subclasse concreta via
    'datum'. Reduz ao caso esferico (KelvinObliqueNeumann, theta=0) quando o
    achatamento -> 0: rho*=R, n_grafo=p^, c=1/R constante, x=p.

    Guarda da derivacao: test_exterior.test_graph_bc_is_exact_by_finite_difference
    (residuo BC ~1e-8 por diferenca finita; um flip de sinal/fator 2 daria O(1)).
    """

    def __init__(self, flattening: float, R: float = 1.0, datum=None):
        super().__init__(flattening=flattening, R=R)
        self._datum = datum
        self.robin_coefficient = self._c_field   # campo c(p) = (n.p^)/|p|

    @property
    def graph(self) -> "_GraphNeumannInterior":
        """A propria instancia como EllipsoidGraph (heranca) -- explicito para
        quem precisar passar o dominio-grafo adiante sem depender de saber
        que a heranca resolve isso implicitamente."""
        return self

    @property
    def c_sup(self) -> float:
        """Cota superior do campo de Robin c(p)=(n_grafo(p).p^)/|p|: como
        n_grafo.p^ <= 1, c(p) <= 1/|p| <= 1/rho_min (rho_min = minimo do raio
        do grafo, equador; self._rho_min de GraphOverSphere). Em f=0,
        rho_min=R=1.0 => c_sup=1.0, o mesmo c da bola."""
        return 1.0 / self._rho_min

    def _c_field(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        npn = np.linalg.norm(p, axis=-1)
        phat = p / npn[..., None]
        n_g = self.outward_normal(p)
        return np.sum(n_g * phat, axis=-1) / npn

    def robin_f(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(self._datum(np.asarray(p, dtype=float)), dtype=float)


class _DipoleGraphNeumannInterior(_GraphNeumannInterior):
    """
    Imagem-Kelvin interior do Neumann NORMAL c=0 exterior cujo gabarito de verdade
    fechada e' o dipolo T=(x.d)/|x|^3 EXTERIOR ao esferoide oblato. datum = seu
    proprio delta_g NORMAL (delta_g = -dT/dn = -grad(T).nu) na superficie
    elipsoidal, transformado por (r_ell/R)^3.

    A normal fisica nu do esferoide e' recuperada da normal do grafo por Householder
    atraves de x^ (=p^): nu = 2(n_grafo.p^)p^ - n_grafo (unitaria; ver a docstring
    da base). O ponto fisico x = (R^2/|p|^2) p (inversao de p, |x|=r_ell).
    """

    def __init__(self, flattening: float, R: float = 1.0, d=(1.0, 0.0, 0.0)):
        self.d = np.asarray(d, dtype=float)
        super().__init__(flattening=flattening, R=R, datum=self._dipole_datum)

    def _grad_dipole(self, x: np.ndarray) -> np.ndarray:
        # grad de T=(x.d)/|x|^3: |x|^-3 d - 3 (x.d) |x|^-5 x.
        x = np.asarray(x, dtype=float)
        r = np.linalg.norm(x, axis=-1, keepdims=True)
        xd = np.sum(x * self.d, axis=-1, keepdims=True)
        return self.d / r ** 3 - 3.0 * xd * x / r ** 5

    def _physical_normal(self, p: np.ndarray) -> np.ndarray:
        """Normal externa unitaria do esferoide FISICO em x = inversao(p),
        recuperada da normal do grafo por Householder atraves de p^ (=x^)."""
        p = np.asarray(p, dtype=float)
        phat = p / np.linalg.norm(p, axis=-1, keepdims=True)
        n_g = self.outward_normal(p)
        cosb = np.sum(n_g * phat, axis=-1, keepdims=True)
        return 2.0 * cosb * phat - n_g       # |.|=1 (Householder preserva norma)

    def _dipole_datum(self, p: np.ndarray) -> np.ndarray:
        """Dado transformado no contorno interior p (|p|=rho*): (r_ell/R)^3 dg(x),
        x fisico = (R^2/|p|^2) p, dg = -grad(T).nu (Neumann NORMAL)."""
        p = np.asarray(p, dtype=float)
        npn = np.linalg.norm(p, axis=-1, keepdims=True)
        x = (self.R ** 2 / npn ** 2) * p                     # ponto fisico, |x|=r_ell
        nu = self._physical_normal(p)
        dg = -np.sum(self._grad_dipole(x) * nu, axis=-1)     # delta_g normal
        return (self.R / npn[..., 0]) ** 3 * dg

    def exact_exterior(self, x0: np.ndarray) -> float:
        x0 = np.asarray(x0, dtype=float)
        return float(x0 @ self.d / np.linalg.norm(x0) ** 3)
