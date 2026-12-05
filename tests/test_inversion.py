import numpy as np
import pytest
from geowalk.sphere import StratifiedBall
from geowalk.variable_coeff import solve_point_variable_coeff
from geowalk.inference import metropolis, posterior_grid_1d, mala
from geowalk.sensitivities import solve_param_sensitivity_loglinear


def test_stratified_ball_closed_truth_consistent():
    """Micro-gate do domínio novo: na fronteira u_exact==g; K>0 no interior."""
    dom = StratifiedBall(a=[0.4, 0.0, 0.0])
    p = dom.project(np.array([0.3, 0.0, 0.0]))     # |p| = 1 (fronteira)
    assert abs(dom.u_exact(p) - dom.boundary_value(p)) < 1e-12
    assert dom.K([0.1, 0.0, 0.0]) > 0.0


SENSORS = np.array([[0.3, 0.0, 0.0], [-0.2, 0.1, 0.0], [0.0, 0.0, 0.25]])
A_TRUE = 0.4          # inverte o escalar a1 (a = (a1, 0, 0))
SIGMA_OBS = 0.02      # ruído de observação
PRIOR_STD = 1.0       # N(0, PRIOR_STD²) sobre a1


def forward_closed(a1, x):
    """u(x;a1)=exp(-2 a1 x0) em forma fechada (a=(a1,0,0))."""
    return float(np.exp(-2.0 * a1 * x[0]))


def synth_data(rng):
    """Observações sintéticas nos sensores a partir de A_TRUE + ruído."""
    clean = np.array([forward_closed(A_TRUE, s) for s in SENSORS])
    return clean + SIGMA_OBS * rng.standard_normal(clean.size)


def log_posterior_closed(obs):
    def lp(theta):
        a1 = float(np.atleast_1d(theta)[0])
        model = np.array([forward_closed(a1, s) for s in SENSORS])
        ll = -0.5 * np.sum((obs - model) ** 2) / SIGMA_OBS ** 2
        lprior = -0.5 * (a1 / PRIOR_STD) ** 2
        return ll + lprior
    return lp


def test_gold_and_analytic_mcmc_recover_a_true():
    # §4.1 nº1: várias sementes. Per-semente testa a MAQUINARIA (o MCMC-analítico
    # bate o gold EXATO da quadratura — robusto a semente); recuperar a_true por
    # semente é ruído do DADO (posterior larga com 3 sensores ruidosos), não do
    # método, então a não-tendenciosidade é medida na MÉDIA das sementes.
    grid = np.linspace(-0.5, 1.3, 1801)
    gold_means = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        obs = synth_data(rng)
        lp = log_posterior_closed(obs)
        mean_gold, _, _ = posterior_grid_1d(lp, grid)
        chain, acc = metropolis(lp, x0=0.0, n_steps=20000, step_size=0.05, rng=rng)
        assert abs(float(chain[2000:].mean()) - mean_gold) < 0.02, (seed, mean_gold)
        assert 0.15 < acc < 0.75, (seed, acc)
        gold_means.append(mean_gold)
    # estimador não-viesado: média dos golds sobre sementes ~ a_true
    assert abs(float(np.mean(gold_means)) - A_TRUE) < 0.06, (float(np.mean(gold_means)),)


def log_posterior_mc(obs, rng, n_paths):
    """Verossimilhança com forward MC do M2 (plug-in ruidoso de û)."""
    def lp(theta):
        a1 = float(np.atleast_1d(theta)[0])
        a = np.array([a1, 0.0, 0.0])
        dom = StratifiedBall(a)
        V = lambda x: float(a @ a)                      # V=|a|² fechado (não FD)
        model = np.array([
            solve_point_variable_coeff(
                s, dom, rng, K=dom.K, potential=V,
                n_paths=n_paths, eps=1e-3, r_cap=0.1, max_steps=4000
            ).estimate for s in SENSORS])
        ll = -0.5 * np.sum((obs - model) ** 2) / SIGMA_OBS ** 2
        lprior = -0.5 * (a1 / PRIOR_STD) ** 2
        return ll + lprior
    return lp


@pytest.mark.slow
def test_mc_forward_inversion_recovers_a_true():
    """SMOKE multi-semente (§4.1 nº1): o forward MC do M2 dirige a cadeia e recupera
    a_true em banda larga. Custo reduzido p/ ~80 s/semente (n_paths=120, n_steps=300);
    3 sementes ~ 4 min. A inflação de variância/crossover vive no experimento da
    Task 4, não aqui (§2.5) -- cadeia curta não estima std de forma robusta."""
    means = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        obs = synth_data(rng)
        lp_mc = log_posterior_mc(obs, rng, n_paths=120)
        chain, acc = metropolis(lp_mc, x0=0.0, n_steps=300, step_size=0.06, rng=rng)
        assert 0.10 < acc < 0.85, (seed, acc)
        means.append(float(chain[40:].mean()))
    # o forward MC dirige a cadeia e recupera a_true na MÉDIA das sementes (banda larga)
    assert abs(float(np.mean(means)) - A_TRUE) < 0.10, (float(np.mean(means)),)


def target_grad_mc(obs, rng, n_paths):
    """(log_pi, grad_log_pi) com forward+gradiente MC ruidoso (uma passada)."""
    def tg(theta):
        a1 = float(np.atleast_1d(theta)[0])
        a = np.array([a1, 0.0, 0.0])
        ll_g = 0.0
        grad = 0.0
        for i, s in enumerate(SENSORS):
            r = solve_param_sensitivity_loglinear(s, a, rng, n_paths=n_paths,
                                                  eps=1e-3, r_cap=0.1, max_steps=4000)
            resid = obs[i] - r.value
            grad += resid * r.grad[0] / SIGMA_OBS ** 2
            ll_g += -0.5 * resid ** 2 / SIGMA_OBS ** 2
        a1p = -a1 / PRIOR_STD ** 2
        return ll_g - 0.5 * (a1 / PRIOR_STD) ** 2, np.array([grad + a1p])
    return tg


@pytest.mark.slow
def test_mala_with_noisy_gradient_recovers_a_true():
    """SMOKE multi-semente (§4.1 nº1): o MALA usando o gradiente MC RUIDOSO da
    sensibilidade (Task 2) recupera a_true na média das sementes — a correção de
    MH tolera o gradiente ruidoso. CUSTO MEDIDO (controlador): ~0,2 s/passo
    (n_paths=120, 3 sensores) ⇒ 300 passos × 3 sementes ~ 3 min. O CONTRASTE
    quantitativo MALA-não-viesado-vs-ULA-viesado (o achado do I1) vive no
    EXPERIMENTO da Task 4 (§2.5) — exige cadeia longa e média sobre sementes, não
    cabe num pytest (a versão MALA+ULA a n_steps=3000 foi MEDIDA em ~20 min)."""
    means = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        obs = synth_data(rng)
        tg = target_grad_mc(obs, rng, n_paths=120)
        # x0=0.05, não 0.0: solve_param_sensitivity_loglinear exige |a|>0 (V0=|a|²
        # divide o score em _score_step_V0); a=0 exato é indefinido, não um "meio da
        # cadeia" válido para este forward log-linear (ao contrário do MC-plug-in de
        # log_posterior_mc, que tolera x0=0.0).
        chain, acc = mala(tg, x0=0.05, n_steps=300, step_size=0.002, rng=rng, adjust=True)
        assert 0.3 < acc < 0.97, (seed, acc)
        means.append(float(chain[40:].mean()))
    assert abs(float(np.mean(means)) - A_TRUE) < 0.10, (float(np.mean(means)),)


# ---------------------------------------------------------------------------
# Sanidade de V-VARIÁVEL: o forward-in-loop não é especial-cased ao V constante.
# Domínio MMS √K=1+C·x0²  =>  V=2C/(1+C x0²) VARIÁVEL em x (ao contrário do
# log-linear, onde V=|a|² é constante). u=F(x0;C) em forma fechada (Zhou-Cai-style
# MMS: (K u')'=0 => u'=(1+C x0²)^{-2}). Invertemos o escalar C.
# ---------------------------------------------------------------------------
def _F(t, C):
    """u(x0=t;C) fechado para √K=1+C t²:  t/(2(1+C t²)) + arctan(√C t)/(2√C)."""
    return t / (2.0 * (1.0 + C * t * t)) + np.arctan(np.sqrt(C) * t) / (2.0 * np.sqrt(C))


class MMSVarVBall:
    """Bola unitária, √K=1+C·x0² (V VARIÁVEL em x); u(x)=F(x0;C) fechado."""
    def __init__(self, C):
        self.C = float(C)

    def dist_to_boundary(self, x):
        return 1.0 - float(np.linalg.norm(x))

    def project(self, x):
        x = np.asarray(x, dtype=float)
        return x / float(np.linalg.norm(x))

    def boundary_value(self, p):
        return float(_F(np.asarray(p, dtype=float)[0], self.C))

    def K(self, x):
        return float((1.0 + self.C * np.asarray(x, dtype=float)[0] ** 2) ** 2)

    def V(self, x):
        return float(2.0 * self.C / (1.0 + self.C * np.asarray(x, dtype=float)[0] ** 2))


SENSORS_V = np.array([[0.3, 0.0, 0.0], [0.5, 0.0, 0.0], [-0.4, 0.0, 0.0]])
C_TRUE = 2.0
# SIGMA_V=0.02: F(0.5) muda ~0.06 entre C=2.0 e C∈{0.8,4.0} (>> ruído) mas só ~0.02
# entre C=2.0 e 2.6 -- C é FRACAMENTE identificado. Por isso testamos DISCRIMINAÇÃO
# (o loop prefere o C certo a valores claramente errados), não recuperação precisa
# de C -- limitação honesta de um parâmetro ao qual F é pouco sensível.
SIGMA_V = 0.02
C_FAR = (0.8, 4.0)


def synth_V(rng):
    clean = np.array([_F(s[0], C_TRUE) for s in SENSORS_V])
    return clean + SIGMA_V * rng.standard_normal(clean.size)


def _neg_ll(obs, model):
    return -0.5 * np.sum((obs - model) ** 2) / SIGMA_V ** 2


def test_variable_v_domain_closed_truth_consistent():
    """Micro-gate: V é de fato VARIÁVEL em x; F(0)=0; K>0; g na fronteira = F."""
    dom = MMSVarVBall(C=2.0)
    assert dom.V([0.0, 0.0, 0.0]) != dom.V([0.6, 0.0, 0.0])   # V variável (não constante)
    assert abs(_F(0.0, 2.0)) < 1e-15                          # F(0)=0
    assert dom.K([0.3, 0.0, 0.0]) > 0.0
    p = dom.project(np.array([0.5, 0.1, 0.0]))
    assert abs(dom.boundary_value(p) - _F(p[0], 2.0)) < 1e-12


def test_variable_v_gold_discriminates_C_true():
    """V-variável, forward FECHADO: a verossimilhança (somada sobre 5 sementes) prefere
    C_true a valores claramente errados {0.8, 4.0}. Discriminação, não recuperação
    (F é pouco sensível a C perto de 2)."""
    ll_true = 0.0
    ll_far = {c: 0.0 for c in C_FAR}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        obs = synth_V(rng)
        ll_true += _neg_ll(obs, np.array([_F(s[0], C_TRUE) for s in SENSORS_V]))
        for c in C_FAR:
            ll_far[c] += _neg_ll(obs, np.array([_F(s[0], c) for s in SENSORS_V]))
    for c in C_FAR:
        assert ll_true > ll_far[c], (c, ll_true, ll_far[c])


@pytest.mark.slow
def test_variable_v_mc_forward_discriminates_C_true():
    """SMOKE (§4.1, 3 sementes): a verossimilhança com o forward MC de V VARIÁVEL
    (não |a|² constante) prefere C_true a {0.8, 4.0} -- prova que o forward-in-loop NÃO
    é especial-cased ao potencial constante. Discriminação (não recuperação) + forward
    MC ruidoso; n_paths=800 p/ o sinal (~0.06) ficar acima do ruído (~0.013). ~20 s."""
    def fwd_mc(C, rng):
        dom = MMSVarVBall(C)
        return np.array([
            solve_point_variable_coeff(s, dom, rng, K=dom.K, potential=dom.V,
                                       n_paths=800, eps=1e-3, r_cap=0.1,
                                       max_steps=4000).estimate for s in SENSORS_V])
    ll_true = 0.0
    ll_far = {c: 0.0 for c in C_FAR}
    for seed in range(3):
        rng = np.random.default_rng(seed)
        obs = synth_V(rng)
        ll_true += _neg_ll(obs, fwd_mc(C_TRUE, rng))
        for c in C_FAR:
            ll_far[c] += _neg_ll(obs, fwd_mc(c, rng))
    for c in C_FAR:
        assert ll_true > ll_far[c], (c, ll_true, ll_far[c])
