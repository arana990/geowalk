"""
Grafo-imagem-de-Kelvin do elipsoide oblato (Passo 5d) — MATEMATICA ABSTRATA
(invariante #1): geometria pura de um esferoide, sem nenhum conceito geodesico
(o achatamento e' um parametro adimensional, c e o dado sao campos genericos).

E' a subclasse de GraphOverSphere (kernel/graph_sphere.py) para o contorno
elipsoidal. O contorno FISICO e' o esferoide oblato de raio geocentrico

    r_ell(x^) = R * sqrt(1 - e^2) / sqrt(1 - e^2(1 - t^2)),   t := x^ . z^,

com semi-eixo equatorial = R (o proprio raio de inversao de Kelvin) e
e^2 = 2f - f^2 (f = achatamento). A imagem INTERIOR de Kelvin (o dominio onde o
motor refletido caminha) e' o grafo radial

    rho*(x^) = R^2 / r_ell(x^) = R * sqrt(1 - e^2(1 - t^2)) / sqrt(1 - e^2)

(exatamente a construcao do cabecalho de graph_sphere.py: a imagem de r = R + h
e' rho = R^2/(R+h); aqui h e' o "bojo" equatorial do esferoide). Note que rho*
e' MINIMO no equador (t=0, rho*=R) e maximo nos polos (rho*=R/sqrt(1-e^2)): a
inversao troca o achatamento por um ALONGAMENTO polar do dominio interior.

Com f=0 (e^2=0) tem-se rho*=R exatamente (byte a byte, sqrt(1)/sqrt(1)=1) e
declive 0 => o dominio reduz a bola RobinBallXY de raio R (regressao
test_ellipsoid_graph.py::test_achatamento_zero_reduz_a_esfera).

RISCO NUMERICO herdado (motor de FAIXA): a cota de distancia e a reflexao
carregam a distorcao O(tan^2 beta) do grafo ALEM do vies dx/eps (Sec. 1.1 do
CLAUDE.md). Na Terra o declive e' ~e^2/2 ~ 0.003 (desprezivel); o gate usa
achatamento exagerado so para estressar a geometria.
"""

from __future__ import annotations

import numpy as np

from geowalk.graph_sphere import GraphOverSphere


class EllipsoidGraph(GraphOverSphere):
    """
    Imagem interior de Kelvin de um esferoide oblato. Datum default u = x*y
    (harmonica de grau 2) para testar a GEOMETRIA isolada, como BumpRobinXY.

    Gradiente do grafo: rho* depende de x^ so via t = x^.z^, entao o gradiente
    AMBIENTE e' d(rho*)/dt * z^. Com g := sqrt(1 - e^2 + e^2 t^2),

        d(rho*)/dt = R * e^2 * t / (g * sqrt(1 - e^2)).

    Cota de declive (fechada): |grad_S rho*| = |d(rho*)/dt| * sqrt(1-t^2), logo
        |grad_S rho*| / rho* = e^2 |t| sqrt(1-t^2) / g^2  <=  e^2 / (2(1-e^2))
    (pois |t|sqrt(1-t^2) <= 1/2 e g^2 >= 1-e^2). Passamos slope_bound com margem
    de 50% (1.5x) sobre essa cota — so custa passos WoS.
    """

    _Z = np.array([0.0, 0.0, 1.0])

    def __init__(self, flattening: float = 0.0, R: float = 1.0,
                 robin_coefficient=1.0):
        f = float(flattening)
        self.flattening = f
        self.R = float(R)
        self._e2 = 2.0 * f - f * f                 # excentricidade^2 = 2f - f^2
        self._one_minus_e2 = 1.0 - self._e2
        self._sqrt_1me2 = float(np.sqrt(self._one_minus_e2))
        # slope_bound = 1.5 * max|grad_S rho*|/rho*; 0.0 exato em f=0 preserva a
        # reducao byte a byte a esfera (cos beta = 1.0, distancia esferica exata).
        slope = (0.0 if self._e2 == 0.0
                 else 1.5 * self._e2 / (2.0 * self._one_minus_e2))
        # rho_min = R (minimo no equador t=0: rho* = R sqrt(1-e^2)/sqrt(1-e^2)).
        super().__init__(slope_bound=slope, rho_min=self.R)
        self.robin_coefficient = (robin_coefficient if callable(robin_coefficient)
                                  else float(robin_coefficient))

    @property
    def enclosing_ball_radius(self) -> float:
        """Raio da bola que ENGLOBA o grafo (>= rho*(x^) em toda direcao):
        f=0 preserva 1.0 byte a byte (bola unitaria); f>0 usa a margem 1.5x
        sobre 1/(1-e^2), pois rho* <= R/sqrt(1-e^2) <= R*1.5/(1-e^2) para
        e^2 em [0,1)."""
        return 1.0 if self.flattening == 0.0 else 1.5 / (1.0 - self._e2)

    # -- grafo ----------------------------------------------------------------
    def rho(self, xhat: np.ndarray) -> np.ndarray:
        xhat = np.asarray(xhat, dtype=float)
        t = xhat[..., 2]
        D = 1.0 - self._e2 * (1.0 - t * t)          # = 1 - e^2 + e^2 t^2
        return self.R * np.sqrt(D) / self._sqrt_1me2

    def rho_grad_dir(self, xhat: np.ndarray) -> np.ndarray:
        xhat = np.asarray(xhat, dtype=float)
        t = xhat[..., 2:3]
        D = 1.0 - self._e2 * (1.0 - t * t)
        coeff = self.R * self._e2 * t / (np.sqrt(D) * self._sqrt_1me2)
        return coeff * self._Z                      # d(rho*)/dt * z^ (grad ambiente)

    # -- verdade fechada e dado de Robin (u = x*y) ----------------------------
    @staticmethod
    def exact(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return x[..., 0] * x[..., 1]

    @staticmethod
    def _grad_u(p: np.ndarray) -> np.ndarray:
        # grad(x*y) = (y, x, 0)
        p = np.asarray(p, dtype=float)
        return np.stack([p[..., 1], p[..., 0], np.zeros_like(p[..., 0])], axis=-1)

    def robin_f(self, p: np.ndarray) -> np.ndarray:
        """Dado de Robin COERCIVO f = grad(u).n + c(p) u, com a normal
        VERDADEIRA do grafo (nao-radial no elipsoide). c escalar ou campo."""
        p = np.asarray(p, dtype=float)
        n = self.outward_normal(p)
        c = (self.robin_coefficient(p) if callable(self.robin_coefficient)
             else self.robin_coefficient)
        return np.sum(self._grad_u(p) * n, axis=-1) + c * self.exact(p)
