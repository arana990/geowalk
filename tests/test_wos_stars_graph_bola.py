"""
De-risking do NUCLEO DE METODO do P9 (Approach 2), validado na BOLA contra a
verdade fechada de Robin. Isola "o estimador esta certo?" da geometria do grafo
(Tasks 2-5). Verdade: u = x*y (harmonica de grau 2), c=1/2, u(0.3,0.2,0.1)=0.06.

Gates (CLAUDE.md do geowalk, §4.1): multi-semente obrigatorio, tolerancia
ciente de vies+ruido, e a lei 1/sqrt(N) como sinal de nao-tendenciosidade.
Marcados `slow` (rodam o Monte Carlo por segundos).

Numero de sementes = 8 (nao 6): MEDIDO (scratchpad, 16 sementes) que o estimador
e' NAO-ENVIESADO -- inclinacao verdadeira -0.452, media converge 0.0589 (10k) ->
0.0595 (40k) -> 0.0609 (160k) -> 0.06 -- mas de CAUDA PESADA: o peso de fronteira
(1-rho)/c = (r/cos_th)(1-r/R) tem um 1/cos_th que dispara em batidas RASANTES
(raio quase tangente a fronteira), como a amostragem por direcao ~P^B em vez da
calota ~G^B de wos_stars (que existe justo para matar esse E[X^2] pesado). A 6
sementes a inclinacao passa 94% das vezes; a 8, 98%.
Ver docstring de motor_inscrito.py (Concern de variancia) e task-1-report.md.

FIX (revisao pos-commit, ver "Fix: tighten unbiasedness gates" no task-1-report.md):
a barra `0.02*|verdade|+5e-3` do gate de verdade e a banda `(-0.75,-0.30)` do
gate de inclinacao eram FOLGADAS o bastante para esconder um vies residual (o
termo absoluto 5e-3 domina o campo ~0.06 e o RMS combina vies+ruido em
QUADRATURA, entao um vies pequeno quase nao move o RMS). MEDIDO nesta sessao
(8 sementes, seeds 0-7, mesmo rng do gate):

    N        media      vies       se_media    rms
    10 000   0.059005  -0.000995   0.002215   0.005945
    40 000   0.059016  -0.000984   0.001296   0.003567
    160 000  0.060993  +0.000993   0.000677   0.002047

    inclinacao (3 pontos, 10k-160k) = -0.384

Confirma nao-vies (vies cabe em <1.5 se_media em todo N, sem tendencia com N).
Injetando um piso hipotetico de 3% do campo (+0.0018) nestas mesmas 8 amostras:
o RMS a 40k MAL SE MOVE (0.003567 -> 0.003524, ainda passa qualquer barra de
RMS razoavel -- e' o mecanismo do achado da revisao). A MEDIA a 160k, porem,
vai de vies +0.000993 para +0.002793 -- estoura a barra de convergencia de
media abaixo (2.5*se_media=0.001692) com folga 1.65x. Por isso o fix tem dois
gates: RMS levemente mais apertado (`0.01*|verdade|+4.4e-3`, medido contra o
rms real acima) como sanidade grosseira, e um gate NOVO de convergencia de
media (aditivo, nao quadratico) que e' o que de fato mata o piso.

A inclinacao NAO foi apertada alem de -0.30: com so 8 sementes x 3 pontos o
proprio ajuste log-log e' ruidoso (a inclinacao medida acima, SEM nenhum vies,
ja saiu -0.384 -- soltar a banda pra -0.40 teria reprovado o estimador
CORRETO). Uma extensao a 640k foi medida (~680s/semente extra) e nao reduz
esse ruido o bastante pra justificar apertar a banda com seguranca; o custo
vai melhor aplicado no gate de media (ver comentario no teste).
"""
import numpy as np
import pytest
from geowalk.sphere import RobinBallXY

from geowalk.wos_stars_graph import solve_point_robin_inscribed


@pytest.mark.slow
def test_bate_verdade_robin_na_bola():
    dom = RobinBallXY(robin_coefficient=0.5)      # du/dn + 0.5 u = f, verdade fechada
    x0 = np.array([0.3, 0.2, 0.1])
    verdade = float(dom.exact(x0))                # = 0.06
    ests = [solve_point_robin_inscribed(x0, dom, np.random.default_rng(s),
                                        n_paths=40_000).estimate
            for s in range(8)]                    # 8 sementes (ver docstring do modulo)
    rms = float(np.sqrt(np.mean((np.array(ests) - verdade) ** 2)))
    # termo absoluto MEDIDO (ver docstring do modulo): rms real a 40k x 8 = 0.003567;
    # 4.4e-3 e' ~1.4x isso (~percentil 95 de qui-quadrado_8/8 sobre o rms amostral),
    # nao mais um resto arbitrario que dominava o campo (era 5e-3 = ~8% do campo).
    # RMS ainda e' so sanidade grossa contra vies pequeno (combina vies+ruido em
    # quadratura -- ver docstring do modulo); quem mata o vies e' o gate de
    # convergencia de media em test_erro_cai_como_1_sqrt_N_na_bola.
    assert rms < 0.01 * abs(verdade) + 4.4e-3, (rms, verdade, ests)


@pytest.mark.slow
def test_erro_cai_como_1_sqrt_N_na_bola():
    dom = RobinBallXY(robin_coefficient=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    verdade = float(dom.exact(x0))
    Ns = [10_000, 40_000, 160_000]
    rms = []
    ests_by_N = {}
    for N in Ns:
        e = [solve_point_robin_inscribed(x0, dom, np.random.default_rng(s),
                                         n_paths=N).estimate
             for s in range(8)]                   # 8 sementes (ver docstring do modulo)
        ests_by_N[N] = np.array(e)
        rms.append(np.sqrt(np.mean((np.array(e) - verdade) ** 2)))
    slope = np.polyfit(np.log(Ns), np.log(rms), 1)[0]
    # ~ -0.5, SEM piso (nao-tendencioso). Banda NAO apertada alem de -0.30 (ver
    # docstring do modulo): a 3 pontos x 8 sementes a propria inclinacao ajustada e'
    # ruidosa -- MEDIDO aqui, sem nenhum vies, ja sai -0.384; uma extensao a 640k
    # (medida em separado, ~680s/semente) nao reduz esse ruido o bastante pra
    # justificar apertar com seguranca. Fica so como sanidade grossa (rejeita
    # explosao de variancia / quebra grosseira da lei); quem mata o piso de vies e'
    # o gate ADITIVO abaixo.
    assert -0.75 < slope < -0.30, (slope, rms)

    # --- convergencia da media, ancorada no maior N desta mesma varredura (160k,
    # ja computado acima -- custo extra ZERO) -- mira o VIES diretamente, sem a
    # quadratura vies+ruido que deixa o RMS cego a vies pequeno (ver docstring do
    # modulo: um piso de 3% do campo quase nao move o rms a 40k, mas estoura esta
    # barra a 160k). se_media = desvio ENTRE sementes / sqrt(n_sementes) -- mesmo
    # padrao de "poucas barras" do CLAUDE.md do geowalk (test_wos_stars.py).
    ests_160k = ests_by_N[160_000]
    media_160k = float(ests_160k.mean())
    se_media_160k = float(ests_160k.std(ddof=1) / np.sqrt(len(ests_160k)))
    assert abs(media_160k - verdade) < 2.5 * se_media_160k, (
        media_160k, verdade, se_media_160k)


def test_reproducivel_bit_a_bit():
    # invariante 4 (§2 do CLAUDE.md do geowalk): mesma semente => resultado identico
    dom = RobinBallXY(robin_coefficient=0.5)
    x0 = np.array([0.3, 0.2, 0.1])
    a = solve_point_robin_inscribed(x0, dom, np.random.default_rng(7), n_paths=500)
    b = solve_point_robin_inscribed(x0, dom, np.random.default_rng(7), n_paths=500)
    assert np.array_equal(a.contributions, b.contributions)
    assert a.estimate == b.estimate


def test_frac_truncated_e_pequena():
    # a roleta russa (c>0) termina geometricamente => quase nada bate em max_steps
    dom = RobinBallXY(robin_coefficient=0.5)
    res = solve_point_robin_inscribed(np.array([0.3, 0.2, 0.1]), dom,
                                      np.random.default_rng(3), n_paths=2000)
    assert res.frac_truncated < 0.01


def test_solucao_constante_exata():
    # u == k (harmonica constante) => f = c*k; o estimador deve devolver k na barra.
    # Pega erro de escala/sinal do peso de fronteira (o gate que blindou wos_stars).
    class _ConstBall(RobinBallXY):
        def __init__(self, k, c):
            super().__init__(robin_coefficient=c)
            self.k = float(k)
        def robin_f(self, p):
            p = np.asarray(p, float)
            return np.full(p.shape[:-1], self.robin_coefficient * self.k) \
                if p.ndim > 1 else self.robin_coefficient * self.k

    dom = _ConstBall(k=2.0, c=0.5)
    res = solve_point_robin_inscribed(np.array([0.3, 0.2, 0.1]), dom,
                                      np.random.default_rng(0), n_paths=4000)
    assert abs(res.estimate - 2.0) < 4 * res.std_error
