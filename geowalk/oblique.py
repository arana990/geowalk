"""
Motor de reflexao OBLIQUA (Passo 3 do roadmap -- CAMADA DE RISCO).

A direcao de reflexao deixa de ser a normal e forma um angulo theta com ela (no
caso geodesico, a direcao da gravidade). E' a costura entre o local time tipo
Zhou-Cai (Passo 2, validado) e a reflexao obliqua tipo Lions-Sznitman (1984).

Bem-postura (Lions-Sznitman): bem-posta quando a componente da direcao de
reflexao ao longo da normal interna e' positiva, i.e. nu_theta . n = cos(theta)
> 0 (theta < 90deg).

Convencao (para bater com o Passo 2 em theta=0): nu_theta e' a direcao obliqua
EXTERNA (analogo da normal externa), usada na BC COERCIVA du/dnu + c u = f
(c > 0); a reflexao empurra ao longo de -nu_theta (dentro). Em theta=0,
nu_0 = n e reflect = project -- exatamente o RobinBall.

ESCALA DO LOCAL TIME OBLIQUO (risco que se materializou; RESOLVIDO). A faixa-eps
mede a ocupacao do processo DISTANCIA, que vale cos(theta)*L_gamma, e nao o
L_gamma que a formula de Feynman-Kac exige. O motor divide por
`reflection_normal_component` (= cos theta) para traduzir um no outro. Sem esse
fator, o desconto e^{-cL} morria 1/cos(theta) vezes devagar demais em theta alto
-- e nenhum refino de dx o detectaria, porque o fator INDEPENDE de dx.

RETRATACAO: antes da correcao acima, o std_err caia ~6x de theta=0 a theta=85deg
e isso foi lido como "a variancia decresce com a obliquidade". Era INTEIRAMENTE o
artefato do fator ausente (a janela de media por caminho era alongada). Com o
fator aplicado, a curva std_err x theta e' ~PLANA. Nao ha, hoje, alegacao
estabelecida sobre variancia x obliquidade neste regime. Ver docs/analise-
fable5.md (C1-C5) e draft.md 4.3.
"""

from __future__ import annotations

import numpy as np

from geowalk.sphere import RobinBall, _BallGeometry


class ObliqueBall(_BallGeometry):
    """
    Bola unitaria com reflexao obliqua e a mesma harmonica de RobinBall, para
    validar o mecanismo obliquo e mapear a curva variancia x obliquidade.

        nu_theta(p) = cos(theta) * p_hat + sin(theta) * t(p)     # EXTERNA (BC)

    p_hat = p/|p| (normal externa); t(p) = vento global projetado no plano
    tangente. A reflexao empurra ao longo de -nu_theta. theta=0 -> RobinBall.
    """

    def __init__(self, theta: float, radius: float = 1.0,
                 robin_coefficient: float = 1.0, wind=(0.0, 0.0, 1.0)):
        super().__init__(radius)
        # Bem-postura de Lions-Sznitman: componente normal positiva (cos theta > 0).
        assert 0.0 <= theta < np.pi / 2, (
            f"ObliqueBall: theta={theta} fora de [0, pi/2); a reflexao obliqua "
            "so e' bem-posta para angulo < 90deg (Lions-Sznitman 1984).")
        self.theta = float(theta)
        self._cos = float(np.cos(theta))
        self._sin = float(np.sin(theta))
        self.robin_coefficient = float(robin_coefficient)
        w = np.asarray(wind, dtype=float)
        self._wind = w / np.linalg.norm(w)

    def _tangent(self, p_hat: np.ndarray) -> np.ndarray:
        """Campo tangente unitario: o vento global projetado no plano tangente."""
        w = self._wind
        t = w - np.sum(w * p_hat, axis=-1, keepdims=True) * p_hat
        norm = np.linalg.norm(t, axis=-1, keepdims=True)
        deg = norm < 1e-12
        if np.any(deg):
            # Polo (vento || normal): tangente ortogonal deterministica.
            a = np.where(np.abs(p_hat[..., :1]) < 0.9,
                         np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
            ta = a - np.sum(a * p_hat, axis=-1, keepdims=True) * p_hat
            t = np.where(deg, ta, t)
            norm = np.linalg.norm(t, axis=-1, keepdims=True)
        return t / norm

    def _nu(self, p: np.ndarray) -> np.ndarray:
        """Direcao obliqua EXTERNA unitaria no ponto de fronteira p."""
        p = np.asarray(p, dtype=float)
        p_hat = p / np.linalg.norm(p, axis=-1, keepdims=True)
        return self._cos * p_hat + self._sin * self._tangent(p_hat)

    def reflect(self, x_out: np.ndarray) -> np.ndarray:
        """
        Reflexao obliqua de x_out (fora de D) via aproximacao de SEMI-ESPACO
        tangente -- o esquema padrao para difusoes refletidas em dominios suaves.

        Localmente a fronteira e' o plano tangente em p_hat = x_out/|x_out|. A
        penetracao e' d = |x_out| - radius > 0. A reflexao de Skorohod empurra
        ao longo de g = -nu (dentro) ate a fronteira: s tal que a componente
        normal cancele d, i.e. s * (g . n_in) = d, com g . n_in = cos(theta):

            s = d / cos(theta),    x_refl = x_out + s * g.

        Decompondo, o empurrao e': normal -d*p_hat (mata a penetracao) MAIS
        tangencial -d*tan(theta)*t. O termo tangencial d*tan(theta) CRESCE SEM
        LIMITE quando theta -> 90deg: o caminho e' jogado longe tangencialmente,
        raspando a fronteira. Isto e' um fato geometrico do esquema (e a razao do
        CAVEAT abaixo); NAO afirmar que implica blow-up de variancia -- medida com
        o fator 1/cos(theta) correto, a curva std_err x theta e' ~plana (ver
        retratacao no cabecalho). Nunca falha (cos theta > 0 para theta < 90deg).

        x_refl cai no plano tangente (fora da esfera curva por O(d*tan^2)); um
        snap radial devolve a esfera preservando o deslocamento tangencial. Em
        theta=0, s=d e o empurrao e' puramente radial => project (bit-a-bit).

        CAVEAT (risco numerico): e' um esquema LOCAL de 1a ordem. A direcao do
        empurrao vem do plano tangente em p_hat(x_out), valido para d pequeno.
        Em theta alto o salto tangencial d*tan(theta) e' grande (nao-local: em
        theta=85deg, dx=0.03, ~0.34 num raio 1, um arco de ~20deg), onde esse
        plano modela mal a esfera. O snap corrige a posicao, nao a base de
        direcao. Logo os numeros de variancia em theta alto sao DEPENDENTES DO
        ESQUEMA -- tratar como diagnostico, nao como verdade convergida.
        """
        x_out = np.asarray(x_out, dtype=float)
        if self._sin == 0.0:
            # theta=0: g = normal interna, empurrao radial => projecao (exato).
            return self.project(x_out)
        d = np.linalg.norm(x_out, axis=-1, keepdims=True) - self.radius   # penetracao > 0
        g = -self._nu(x_out)                             # direcao de reflexao (dentro)
        x_refl = x_out + (d / self._cos) * g             # empurrao ~ 1/cos(theta)
        nr = np.linalg.norm(x_refl, axis=-1, keepdims=True)
        safe = np.where(nr == 0.0, 1.0, nr)
        return np.where(nr > self.radius, x_refl * (self.radius / safe), x_refl)

    def robin_f(self, p: np.ndarray) -> np.ndarray:
        """Dado de Robin obliquo COERCIVO f = grad(u).nu + c u no ponto p."""
        p = np.asarray(p, dtype=float)
        return (np.sum(RobinBall._grad_u(p) * self._nu(p), axis=-1)
                + self.robin_coefficient * RobinBall.exact(p))

    def reflection_normal_component(self, p: np.ndarray) -> np.ndarray:
        # Direcao de reflexao -nu_theta; componente normal (-nu).n_in = nu.n = cos(theta).
        # O motor divide o local time por cos(theta): a faixa mede cos(theta)*L_gamma.
        p = np.asarray(p, dtype=float)
        return np.full(p.shape[:-1], self._cos)

    @staticmethod
    def exact(x: np.ndarray) -> np.ndarray:
        """Mesma harmonica do Passo 2 (reusa RobinBall)."""
        return RobinBall.exact(x)
