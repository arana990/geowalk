"""
Unit-ball domain with a known harmonic solution, for validating the WoS engine.

We use an interior solid spherical harmonic of degree 2 as the exact solution:

    T_exact(x, y, z) = x*y            (a degree-2 harmonic: Laplace(x*y) = 0)

Because T_exact is harmonic everywhere, it equals the solution of the Dirichlet
problem on the unit ball whose boundary datum is g(p) = p_x * p_y for p on the
unit sphere. So for any interior point we know the true answer in closed form
and can measure the WoS estimator's error directly.

This is deliberately the simplest possible non-trivial harmonic: it exercises
the whole pipeline (sampling, hitting, averaging, standard error) while keeping
the ground truth trivially checkable by hand.
"""

from __future__ import annotations

import numpy as np


class _BallGeometry:
    """
    Geometria comum da bola centrada na origem em R^3.

    Compartilhada por UnitBall (Dirichlet) e RobinBall (Robin) para não duplicar
    dist_to_boundary/project/outward_normal. Só geometria — nenhum dado de contorno.
    """

    def __init__(self, radius: float = 1.0):
        self.radius = float(radius)

    def dist_to_boundary(self, x: np.ndarray) -> np.ndarray:
        return self.radius - np.linalg.norm(x, axis=-1)

    def project(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        safe = np.where(norm == 0.0, 1.0, norm)
        p = x * (self.radius / safe)
        if np.any(norm == 0.0):
            fb = np.zeros_like(p); fb[..., 0] = self.radius
            p = np.where(norm == 0.0, fb, p)
        return p

    def outward_normal(self, x: np.ndarray) -> np.ndarray:
        """Normal unitária externa. Na bola, radial (x/|x|)."""
        x = np.asarray(x, dtype=float)
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        safe = np.where(norm == 0.0, 1.0, norm)
        n = x / safe
        if np.any(norm == 0.0):
            fb = np.zeros_like(n); fb[..., 0] = 1.0
            n = np.where(norm == 0.0, fb, n)
        return n


class UnitBall(_BallGeometry):
    """A bola unitária aberta em R^3 com dado de Dirichlet harmônico de grau 2."""

    def boundary_value(self, p: np.ndarray) -> float:
        # g(p) = p_x * p_y, o traço da harmônica T_exact = x*y.
        return float(p[0] * p[1])

    @staticmethod
    def exact(x: np.ndarray) -> float:
        """A solução harmônica fechada num ponto interior."""
        return float(x[0] * x[1])


class StratifiedBall(_BallGeometry):
    """Bola de raio R, K=exp(2 a·x); Dirichlet g(p)=exp(-2 a·p); u(x)=exp(-2 a·x).

    Verdade fechada de coeficiente log-linearmente estratificado (K=e^{2a·x}),
    K∈C², |a|>0. Geometria (dist_to_boundary/project) herdada de _BallGeometry."""

    def __init__(self, a, radius: float = 1.0):
        super().__init__(radius)
        self.a = np.asarray(a, dtype=float)

    def boundary_value(self, p: np.ndarray) -> float:
        return float(np.exp(-2.0 * np.dot(self.a, p)))

    def K(self, x) -> float:
        return float(np.exp(2.0 * np.dot(self.a, np.asarray(x, dtype=float))))

    def u_exact(self, x) -> float:
        return float(np.exp(-2.0 * np.dot(self.a, np.asarray(x, dtype=float))))


class RobinBall(_BallGeometry):
    """
    Bola unitária carregando a solução harmônica de Zhou-Cai (2016) e o dado de
    Robin correspondente, para validar o motor de reflexão + local time.

        u(x, y, z) = sin(3x) sin(4y) e^{5z} + 5     (harmônica: -9 - 16 + 25 = 0)

    Condição de Robin COERCIVA com normal externa n:  du/dn + c u = f  em dD.
    Como u é conhecida em forma fechada, derivamos f = grad(u).n + c u
    analiticamente, e o motor refletido deve reproduzir u no interior dentro
    das barras de erro.
    """

    def __init__(self, radius: float = 1.0, robin_coefficient: float = 1.0):
        super().__init__(radius)
        # ponytail: c escalar constante (Exemplo 1 do artigo). c(x) variavel e
        # generalizacao futura (Passo 5), so trocar por um callable aqui.
        self.robin_coefficient = float(robin_coefficient)

    @staticmethod
    def exact(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.sin(3*x[..., 0]) * np.sin(4*x[..., 1]) * np.exp(5*x[..., 2]) + 5.0

    @staticmethod
    def _grad_u(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        px, py, pz = p[..., 0], p[..., 1], p[..., 2]
        e = np.exp(5*pz)
        return np.stack([3*np.cos(3*px)*np.sin(4*py)*e,
                         4*np.sin(3*px)*np.cos(4*py)*e,
                         5*np.sin(3*px)*np.sin(4*py)*e], axis=-1)

    def robin_f(self, p: np.ndarray) -> np.ndarray:
        """Dado de Robin COERCIVO f = grad(u).n + c u no ponto de fronteira p."""
        p = np.asarray(p, dtype=float)
        n = self.outward_normal(p)
        return np.sum(self._grad_u(p) * n, axis=-1) + self.robin_coefficient * self.exact(p)

    def reflection_normal_component(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return np.ones(p.shape[:-1])

    def reflect(self, x_out: np.ndarray) -> np.ndarray:
        # Reflexao NORMAL: o pull-back e' a projecao radial (direcao de reflexao
        # = normal interna). O Passo 3 (ObliqueBall) sobrescreve com a direcao
        # obliqua -nu_theta; em theta=0 volta a ser exatamente esta projecao.
        return self.project(x_out)


class RobinBallXY(_BallGeometry):
    """
    Bola unitária com a harmônica trivial de grau 2 u = x*y, para o gate coercivo
    de BAIXA VARIÂNCIA e verdade checável à mão (u(0.3,0.2,0.1) = 0.06).

    Mesma BC coerciva da RobinBall (du/dn + c u = f, n externa), mas com um dado
    f muito mais suave que sin(3x)sin(4y)e^{5z} — ideal para demonstrar acurácia
    do motor exato sem a variância de e^{5z}.
    """

    def __init__(self, radius: float = 1.0, robin_coefficient: float = 1.0):
        super().__init__(radius)
        self.robin_coefficient = float(robin_coefficient)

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
        """Dado de Robin COERCIVO f = grad(u).n + c u no ponto de fronteira p."""
        p = np.asarray(p, dtype=float)
        n = self.outward_normal(p)
        return np.sum(self._grad_u(p) * n, axis=-1) + self.robin_coefficient * self.exact(p)

    def reflection_normal_component(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return np.ones(p.shape[:-1])

    def reflect(self, x_out: np.ndarray) -> np.ndarray:
        return self.project(x_out)


class RobinBallXYZ(_BallGeometry):
    """
    Bola unitaria com a harmonica trivial de grau 3 u = x*y*z (harmonica:
    Laplace(xyz)=0), para o gate de GRAU 3 do fechamento da margem da
    recalibracao dx/eps (a raiz e' universal por grau?). Verdade
    u(0.3,0.2,0.1) = 0.006. Mesma BC coerciva normal da RobinBallXY.
    """

    def __init__(self, radius: float = 1.0, robin_coefficient: float = 1.0):
        super().__init__(radius)
        self.robin_coefficient = float(robin_coefficient)

    @staticmethod
    def exact(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return x[..., 0] * x[..., 1] * x[..., 2]

    @staticmethod
    def _grad_u(p: np.ndarray) -> np.ndarray:
        # grad(x*y*z) = (y*z, x*z, x*y)
        p = np.asarray(p, dtype=float)
        px, py, pz = p[..., 0], p[..., 1], p[..., 2]
        return np.stack([py * pz, px * pz, px * py], axis=-1)

    def robin_f(self, p: np.ndarray) -> np.ndarray:
        """Dado de Robin COERCIVO f = grad(u).n + c u no ponto de fronteira p."""
        p = np.asarray(p, dtype=float)
        n = self.outward_normal(p)
        return np.sum(self._grad_u(p) * n, axis=-1) + self.robin_coefficient * self.exact(p)

    def reflection_normal_component(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return np.ones(p.shape[:-1])

    def reflect(self, x_out: np.ndarray) -> np.ndarray:
        return self.project(x_out)
