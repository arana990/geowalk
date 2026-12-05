"""
Dominio grafo-sobre-esfera (contorno NAO-esferico) para o motor refletido —
primeiro marco do Passo 5d.

O contorno e' um grafo radial estrelado  r = rho(x^)  sobre a esfera, com
|grad_S rho| limitado (sem overhangs). E' exatamente a classe que sobrevive a
reducao de Kelvin da nota de viabilidade (docs/notas_topografia_viabilidade.md,
Sec. 1.2/4.3): a imagem interior de uma topografia r = R + h e' o grafo
rho = R^2/(R+h). Este modulo e' MATEMATICA ABSTRATA (invariante #1): nenhum
conceito geodesico entra aqui; c e f sao campos genericos sobre a fronteira.

Primitivas (protocolo ReflectedDomain de reflected.py), todas fechadas dado
rho e seu gradiente direcional:

  dist_to_boundary  cota INFERIOR em DOIS regimes (gap := rho(x^) - |x|):

                      d(x) >= max( cos(beta) * min(gap, G0),  rho_min - |x| ),
                      G0 = rho_min/3,  tan(beta) >= max |grad_S rho|/rho.

                    Perto da fronteira (gap <= G0) e' a cota classica do grafo
                    Lipschitz plano, gap*cos(beta) — valida a 1a ordem em
                    gap << rho, com a margem de declive da subclasse cobrindo a
                    correcao de curvatura (VERIFICADA numericamente pelo
                    falsificador test_graph_sphere.py::test_cota_de_distancia_
                    e_inferior: no bump do gate o pior d/gap medido e' 0.988 em
                    gap<0.2 e 0.982 em gap<0.45, vs cos(beta)=0.9756 usado).
                    NAO vale globalmente: sem o teto, um ponto PROFUNDO viola a
                    cota (medido: cota 0.775 > d_real 0.767 perto da origem —
                    a superficie mergulha mais perto em OUTRA direcao). O teto
                    G0 certifica o regime profundo: qualquer caminho ate a
                    fronteira cruza a casca {gap = G0}, cujos pontos tem
                    d >= cos(beta)*G0; o braco rho_min - |x| (bola inscrita) da
                    passo cheio perto do centro. Cota conservadora so encolhe o
                    passo WoS (mais passos, sem vies novo). RISCO NUMERICO
                    da FAIXA documentado: {dist <= eps} tem largura euclidiana
                    local eps*(n.x^)/cos(beta) em vez de eps, entao o relogio
                    de local time carrega distorcao sistematica O(tan^2 beta)
                    ALEM do vies dx/eps (Sec. 1.1 do CLAUDE.md). Para declives
                    modestos (tan beta ~ 0.2 => ~2%) fica dentro da tolerancia
                    ciente-do-vies dos gates; medir antes de apertar.
  project           ponytail: projecao RADIAL rho(x^)*x^ (exata na esfera; na
                    topografia difere do closest-point por O(eps*tan beta) —
                    upgrade: Newton 2D se um gate exigir).
  outward_normal    n prop. x^ - grad_t(rho)/rho  (gradiente tangencial do
                    grafo; fechado dado rho_grad_dir).
  reflect           reflexao NORMAL via pull-back radial (= project). Na esfera
                    e' o RobinBall.reflect bit a bit; na topografia difere do
                    empurrao exato ao longo de -n por O(d*tan beta) — mesma
                    classe de aproximacao local do semi-espaco tangente de
                    oblique.py. So reflexao NORMAL neste marco (nu = n,
                    reflection_normal_component = 1); a obliqua no grafo e'
                    passo seguinte.

Com rho constante e declive 0 o dominio reduz BYTE A BYTE a geometria de bola
de sphere.py (mesma ordem de operacoes em float) — e' o gate de regressao
test_graph_sphere.py::test_bump_zero_reduz_a_esfera.
"""

from __future__ import annotations

import numpy as np


class GraphOverSphere:
    """
    Base geometrica do grafo radial estrelado r = rho(x^). A subclasse fornece:

      rho(xhat)          -> (...,)   raio do contorno na direcao unitaria xhat
      rho_grad_dir(xhat) -> (...,3)  gradiente AMBIENTE de rho visto como funcao
                                     da direcao (sera projetado no tangente aqui)

    e o dado de Robin (robin_f, robin_coefficient — float ou callable c(p),
    ver ReflectedDomain).
    """

    def __init__(self, slope_bound: float, rho_min: float):
        # tan(beta) >= max |grad_S rho| / rho e rho_min <= min rho, fornecidos
        # ANALITICOS pela subclasse (com margem no declive). slope_bound=0 =>
        # cos(beta)=1.0 exato E distancia esferica exata (sem teto), o que
        # preserva a reducao byte a byte a esfera.
        self._cos_beta = (1.0 if slope_bound == 0.0
                          else 1.0 / float(np.sqrt(1.0 + slope_bound ** 2)))
        self._rho_min = float(rho_min)
        self._gap_cap = self._rho_min / 3.0   # G0 do regime profundo (cabecalho)

    # -- fornecidos pela subclasse -------------------------------------------
    def rho(self, xhat: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def rho_grad_dir(self, xhat: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # -- geometria (protocolo ReflectedDomain) --------------------------------
    @staticmethod
    def _norm_hat(x: np.ndarray):
        """(norm keepdims, xhat) com fallback deterministico na origem
        (mesma convencao de _BallGeometry)."""
        x = np.asarray(x, dtype=float)
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        safe = np.where(norm == 0.0, 1.0, norm)
        xhat = x / safe
        if np.any(norm == 0.0):
            fb = np.zeros_like(xhat)
            fb[..., 0] = 1.0
            xhat = np.where(norm == 0.0, fb, xhat)
        return norm, safe, xhat

    def dist_to_boundary(self, x: np.ndarray) -> np.ndarray:
        norm, _, xhat = self._norm_hat(x)
        gap = self.rho(xhat) - norm[..., 0]
        if self._cos_beta == 1.0:
            return gap        # esfera: distancia exata (byte a byte com sphere.py)
        # Cota em dois regimes (ver cabecalho). Sinal preservado (ambos os
        # bracos sao negativos fora do dominio), como o motor exige.
        return np.maximum(self._cos_beta * np.minimum(gap, self._gap_cap),
                          self._rho_min - norm[..., 0])

    def project(self, x: np.ndarray) -> np.ndarray:
        # ponytail: projecao radial (nao closest-point); ver cabecalho.
        norm, safe, xhat = self._norm_hat(x)
        p = np.asarray(x, dtype=float) * (self.rho(xhat)[..., None] / safe)
        if np.any(norm == 0.0):
            p = np.where(norm == 0.0, self.rho(xhat)[..., None] * xhat, p)
        return p

    def outward_normal(self, x: np.ndarray) -> np.ndarray:
        # Level set F = |x| - rho(x/|x|):  grad F = x^ - (1/r) P_t grad(rho),
        # avaliado no contorno r = rho(x^). P_t = I - x^ x^T (projetor tangente).
        _, _, xhat = self._norm_hat(x)
        g = np.asarray(self.rho_grad_dir(xhat), dtype=float)
        g_t = g - np.sum(g * xhat, axis=-1, keepdims=True) * xhat
        v = xhat - g_t / self.rho(xhat)[..., None]
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def reflect(self, x_out: np.ndarray) -> np.ndarray:
        # Reflexao NORMAL, pull-back radial. Ver cabecalho (aproximacao
        # O(d*tan beta); exata na esfera).
        return self.project(x_out)

    def reflection_normal_component(self, p: np.ndarray) -> np.ndarray:
        # Direcao de reflexao = normal => nu.n = 1 (o caso obliquo no grafo
        # ainda nao existe neste marco).
        p = np.asarray(p, dtype=float)
        return np.ones(p.shape[:-1])


class BumpRobinXY(GraphOverSphere):
    """
    Gate de verdade fechada do dominio nao-esferico + c variavel:

        contorno   rho(x^) = R0 * (1 + amp * (x^ . z^)^2)      (bump suave)
        solucao    u = x*y                                     (harmonica, grau 2)
        BC         du/dn + c(p) u = f  com  c(p) = c0 + c1*(p^ . z^)^2  (campo > 0)

    f = grad(u).n(p) + c(p) u(p) e' derivado analiticamente da verdade, entao a
    recuperacao de u(x0) = x0_x * x0_y valida TODA a cadeia: geometria do grafo
    (distancia com cota, normal nao-radial, reflexao) + desconto e^{-int c dL}
    com c campo. amp=0 e c1=0 reduzem a RobinBallXY (regressao).

    Gradiente do grafo: rho = g(x^) com g(u) = R0(1 + amp*uz^2) =>
    grad g = 2 R0 amp uz z^;  |P_t grad g| = 2 R0 amp |uz| sqrt(1-uz^2) <= R0 amp,
    logo tan(beta) <= amp * R0/rho_min <= amp; passamos slope_bound = 1.5*amp
    (margem de 50% sobre a cota analitica — so custa passos WoS).
    """

    _Z = np.array([0.0, 0.0, 1.0])

    def __init__(self, radius: float = 0.9, amp: float = 0.15,
                 c0: float = 1.0, c1: float = 0.5):
        # rho_min = radius (o bump amp*(x^.z^)^2 >= 0 so cresce o raio).
        super().__init__(slope_bound=(0.0 if amp == 0.0 else 1.5 * float(amp)),
                         rho_min=float(radius))
        self.radius = float(radius)
        self.amp = float(amp)
        self._c0 = float(c0)
        self._c1 = float(c1)
        # c escalar quando o campo e' constante (c1=0): mantem o caminho
        # escalar byte a byte do motor no caso de regressao.
        self.robin_coefficient = (self._c0 if c1 == 0.0 else self._c_field)

    def _c_field(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        _, _, phat = self._norm_hat(p)
        return self._c0 + self._c1 * phat[..., 2] ** 2

    # -- grafo ----------------------------------------------------------------
    def rho(self, xhat: np.ndarray) -> np.ndarray:
        xhat = np.asarray(xhat, dtype=float)
        return self.radius * (1.0 + self.amp * xhat[..., 2] ** 2)

    def rho_grad_dir(self, xhat: np.ndarray) -> np.ndarray:
        xhat = np.asarray(xhat, dtype=float)
        return (2.0 * self.radius * self.amp * xhat[..., 2:3]) * self._Z

    # -- verdade fechada e dado de Robin --------------------------------------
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
        """Dado de Robin COERCIVO f = grad(u).n + c(p) u no ponto de fronteira p,
        com a normal VERDADEIRA do grafo (nao-radial no bump)."""
        p = np.asarray(p, dtype=float)
        n = self.outward_normal(p)
        c = (self.robin_coefficient(p) if callable(self.robin_coefficient)
             else self.robin_coefficient)
        return np.sum(self._grad_u(p) * n, axis=-1) + c * self.exact(p)
