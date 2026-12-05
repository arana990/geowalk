"""I1-lite: inversão bayesiana sintética + medição do custo/viés MC-em-MCMC.

Recupera o killing constante V0 de um screened-Poisson na bola, de observações
ruidosas. Três posteriores: gold (quadratura, forward analítico), MCMC-analítico
(valida o encanamento) e MCMC-MC (mede o viés pseudo-marginal vs N_paths — o
deliverable). Protocolo: multi-cadeia; nunca reportar a posterior do forward MC
como exata (é o viés que se mede).
"""
import numpy as np

from geowalk.inference import (
    metropolis, posterior_grid_1d,
    metropolis_sign_corrected, sign_weighted_mean,
    mala,
)
from geowalk.screened import solve_point_screened
from geowalk.sensitivities import solve_parameter_sensitivity_V0


# --- forward analítico: u(r; V0) = sinh(√V0 r)/(r sinh(√V0)), R=1 -----------

def u_exact(r, V0):
    s = np.sqrt(V0)
    return np.sinh(s * r) / (r * np.sinh(s))


class _G1Ball:
    """Bola unitária, dado de contorno g≡1 (o forward de V0 constante)."""

    def dist_to_boundary(self, x):
        return 1.0 - np.linalg.norm(x)

    def project(self, x):
        return x / np.linalg.norm(x)

    def boundary_value(self, p):
        return 1.0


RADII = np.array([0.4, 0.6])       # pontos de observação (raios)
V0_TRUE = 2.0
SIGMA = 0.02                        # ruído de observação
V_MAX = 8.0


def _make_data(seed):
    rng = np.random.default_rng(seed)
    return u_exact(RADII, V0_TRUE) + SIGMA * rng.standard_normal(RADII.size)


def _log_prior(V0):
    return 0.0 if 0.0 < V0 <= V_MAX else -np.inf


def _loglik_analytic(V0, y):
    if not (0.0 < V0 <= V_MAX):
        return -np.inf
    resid = y - u_exact(RADII, V0)
    return -0.5 * np.sum(resid ** 2) / SIGMA ** 2


def _loglik_mc(V0, y, rng, n_paths):
    if not (0.0 < V0 <= V_MAX):
        return -np.inf
    dom = _G1Ball()
    uhat = np.array([
        solve_point_screened(np.array([r, 0.0, 0.0]), dom, rng,
                             V=lambda x: V0, n_paths=n_paths).estimate
        for r in RADII
    ])
    resid = y - uhat
    return -0.5 * np.sum(resid ** 2) / SIGMA ** 2


def _loglik_mc_noise_aware(V0, y, rng, n_paths):
    """Verossimilhança CIENTE DO RUÍDO: infla σ² pela variância nativa do forward
    (v_i ≈ std_error²), marginalizando o ruído do forward. O termo log(σ²+v_i)
    entra porque v_i depende de V0. Corrige o viés pseudo-marginal líder."""
    if not (0.0 < V0 <= V_MAX):
        return -np.inf
    dom = _G1Ball()
    res = [solve_point_screened(np.array([r, 0.0, 0.0]), dom, rng,
                                V=lambda x: V0, n_paths=n_paths) for r in RADII]
    uhat = np.array([r.estimate for r in res])
    var = SIGMA ** 2 + np.array([r.std_error ** 2 for r in res])
    resid = y - uhat
    return -0.5 * np.sum(resid ** 2 / var + np.log(var))


def _unbiased_A(V0, y, rng, n_paths, sigma=SIGMA):
    """Uma estimativa NÃO-VIESADA de A = −Σ_i (y_i−u_i)²/2σ², usando DOIS forwards
    independentes por observação: (y−u)² = y² − 2y·u₁ + u₁·u₂, com E[u₁u₂]=u².
    A variância de Â cresce como ~1/σ² (o expoente amplifica o ruído do forward) —
    daí a variância catastrófica do PM exato quando σ é pequeno."""
    dom = _G1Ball()
    A = 0.0
    for r, yi in zip(RADII, y):
        u1 = solve_point_screened(np.array([r, 0.0, 0.0]), dom, rng,
                                  V=lambda x: V0, n_paths=n_paths).estimate
        u2 = solve_point_screened(np.array([r, 0.0, 0.0]), dom, rng,
                                  V=lambda x: V0, n_paths=n_paths).estimate
        A += -(yi * yi - 2.0 * yi * u1 + u1 * u2) / (2.0 * sigma ** 2)
    return A


def _roulette_L_signed(V0, y, rng, n_paths, lam=2.0, sigma=SIGMA):
    """Estimativa NÃO-VIESADA de L=exp(A) pelo estimador de Poisson / roleta russa:
    L̂ = e^c · e^λ · λ^{-K} · Π_{j=1}^K (Â_j − c), K~Poisson(λ), Â_j iid não-viesados
    de A, c uma referência independente do produto (Â preliminar; control variate
    que mantém o não-viés: E[L̂|c]=exp(A)). L̂ pode ser NEGATIVA → sinal.
    Retorna (log|L̂|, sign)."""
    if not (0.0 < V0 <= V_MAX):
        return -np.inf, 0.0
    c = _unbiased_A(V0, y, rng, n_paths, sigma)   # referência (indep. do produto)
    K = int(rng.poisson(lam))
    logabs = c + lam - K * np.log(lam)            # log(e^c · e^λ · λ^{-K})
    sign = 1.0
    for _ in range(K):
        z = _unbiased_A(V0, y, rng, n_paths, sigma) - c
        if z == 0.0:
            return -np.inf, 0.0
        logabs += np.log(abs(z))
        sign *= np.sign(z)
    return logabs, float(sign)


def _pm_exact_target(Varr, y, rng, n_paths, lam=2.0, sigma=SIGMA):
    """Alvo para metropolis_sign_corrected: (log|L̂·prior|, sign)."""
    V0 = float(Varr[0])
    lp = _log_prior(V0)
    if lp == -np.inf:
        return -np.inf, 0.0
    logabs, sign = _roulette_L_signed(V0, y, rng, n_paths, lam, sigma)
    return lp + logabs, sign


def _loglik_mc_deconv(V0, y, rng, n_paths):
    """DECONVOLUÇÃO σ²−v: a correção NÃO-VIESADA correta (E[N(y;û,σ²−v)]=N(y;u,σ²)).
    Quebra (problema de sinal) quando v>σ² — variância negativa, verossimilhança
    indefinida → -inf. E v>σ² só a N pequeno, o regime ruidoso onde o viés é grande;
    v<σ² só a N alto, onde o viés já era negligível. É o 'no free lunch'."""
    if not (0.0 < V0 <= V_MAX):
        return -np.inf
    dom = _G1Ball()
    res = [solve_point_screened(np.array([r, 0.0, 0.0]), dom, rng,
                                V=lambda x: V0, n_paths=n_paths) for r in RADII]
    uhat = np.array([r.estimate for r in res])
    var = SIGMA ** 2 - np.array([r.std_error ** 2 for r in res])
    if np.any(var <= 0.0):
        return -np.inf   # sinal: v > σ², variância negativa
    resid = y - uhat
    return -0.5 * np.sum(resid ** 2 / var + np.log(var))


# --- Gate 1: o sampler recupera um gaussiano conhecido ----------------------

def test_metropolis_recovers_gaussian():
    mu, tau = 0.5, 0.2
    lt = lambda x: -0.5 * ((x[0] - mu) / tau) ** 2
    means, stds = [], []
    for seed in range(4):
        chain, acc = metropolis(lt, [0.0], n_steps=20_000, step_size=0.45,
                                rng=np.random.default_rng(seed))
        b = chain[2000:, 0]
        means.append(b.mean())
        stds.append(b.std())
        assert 0.2 < acc < 0.8, acc
    assert abs(np.mean(means) - mu) < 0.02, np.mean(means)
    assert abs(np.mean(stds) - tau) < 0.03, np.mean(stds)


# --- Gate 2: inversão com forward analítico recupera o gold -----------------

def _gold(y):
    grid = np.linspace(0.02, V_MAX, 800)
    return posterior_grid_1d(lambda V: _log_prior(V[0]) + _loglik_analytic(V[0], y), grid)


def test_inversion_analytic_matches_gold():
    y = _make_data(0)
    gmean, gstd, _ = _gold(y)
    means, stds = [], []
    for seed in range(4):
        lt = lambda V: _log_prior(V[0]) + _loglik_analytic(V[0], y)
        chain, acc = metropolis(lt, [gmean], n_steps=20_000, step_size=0.25,
                                rng=np.random.default_rng(100 + seed))
        b = chain[2000:, 0]
        means.append(b.mean())
        stds.append(b.std())
    assert abs(np.mean(means) - gmean) < 0.03 * gmean, (np.mean(means), gmean)
    assert abs(np.mean(stds) - gstd) < 0.20 * gstd, (np.mean(stds), gstd)


# --- Gate 3: A MEDIÇÃO — o viés pseudo-marginal decresce com N_paths --------

def _mc_chain_mean(y, n_paths, seed, n_steps=1000, burn=250):
    rng_fwd = np.random.default_rng(5000 + seed)
    lt = lambda V: _log_prior(V[0]) + _loglik_mc(V[0], y, rng_fwd, n_paths)
    chain, acc = metropolis(lt, [V0_TRUE], n_steps=n_steps, step_size=0.25,
                            rng=np.random.default_rng(seed))
    return chain[burn:, 0].mean()


def test_mc_forward_inversion_recovers_gold_within_tolerance():
    """Com o forward MC (ruidoso), a inversão AINDA recupera o gold — o ruído do
    forward não destrói a recuperação.

    MEDIÇÃO (docs/experiments/i1lite_pseudo_marginal_curve.py, curva completa):
      - regime RESOLVÍVEL (N_paths={10,20,40,80}): o efeito pseudo-marginal emerge
        e decai como a teoria prevê — inflação da variância da posterior
        std_MC/std_gold = {2,17; 1,65; 1,43; 1,19}, viés da média {0,11;0,04;0,02;
        0,015}, sticking (aceitação 0,23→0,51);
      - regime ACURADO (N_paths>=150): efeito negligível (abaixo do ruído de
        cadeia); a restrição vira o CUSTO (~2,9M solves de forward por cadeia a
        N_paths=1200); abaixo de ~100 a inversão e' nao-confiavel.
    Este gate afirma só que a N_paths=150 (regime acurado) a inversão recupera o
    gold dentro de ~1 desvio. A correção pseudo-marginal exata e o MALA (pede
    M4-d_theta) são o I1 pleno, futuros.
    """
    y = _make_data(0)
    gmean, gstd, _ = _gold(y)
    means = [_mc_chain_mean(y, 150, seed) for seed in range(3)]
    # dentro de ~1 desvio da posterior do gold: o forward MC não quebra a inversão.
    assert abs(np.mean(means) - gmean) < gstd, (np.mean(means), gmean, gstd)


def _chain_stats(loglik, y, gmean, n_paths, n_ch=4, n_steps=800, burn=250):
    ms, ss, accs = [], [], []
    for s in range(n_ch):
        rf = np.random.default_rng(9000 + s)
        lt = lambda V, rf=rf, nn=n_paths: _log_prior(V[0]) + loglik(V[0], y, rf, nn)
        ch, acc = metropolis(lt, [gmean], n_steps, 0.25, np.random.default_rng(s))
        b = ch[burn:, 0]
        ms.append(b.mean()); ss.append(b.std()); accs.append(acc)
    return abs(np.mean(ms) - gmean), np.mean(ss), np.mean(accs)


def test_deconv_cures_where_forward_accurate():
    """σ²−v (deconvolução, a correção NÃO-VIESADA correta) recupera o gold onde
    v<σ² (N_paths=80): viés ~0 e desvio ~gold, muito melhor que a naive. A σ²+v
    ("ciente do ruído") faz PIOR (conta o ruído 2×). Curva completa + o 'no free
    lunch' em docs/experiments/i1_noise_aware_deconvolution.py."""
    y = _make_data(0)
    gmean, gstd, _ = _gold(y)
    bn, sn, _ = _chain_stats(_loglik_mc, y, gmean, 80)
    bd, sd, ad = _chain_stats(_loglik_mc_deconv, y, gmean, 80)
    assert ad > 0.1, ad                                  # usável (v<σ², sem sinal)
    assert bd < bn, (bd, bn)                             # deconv menos viesada
    assert abs(sd / gstd - 1) < abs(sn / gstd - 1), (sd / gstd, sn / gstd)  # std mais perto do gold


def test_deconv_breaks_where_forward_noisy():
    """σ²−v QUEBRA (problema de sinal: σ²−v<0) onde v>σ² (N_paths=20): a cadeia
    congela (aceitação ~0). O 'no free lunch': a cura só vale no regime acurado,
    e v>σ² é justamente o regime ruidoso onde o viés é grande."""
    y = _make_data(0)
    gmean, _, _ = _gold(y)
    _, _, acc = _chain_stats(_loglik_mc_deconv, y, gmean, 20, n_ch=3, n_steps=400)
    assert acc < 0.1, acc


def test_exact_pm_recovers_gold_when_well_conditioned():
    """PM EXATO (roleta russa + correção de sinal, Lyne et al.): NÃO-VIESADO,
    recupera a posterior GOLD onde bem-condicionado (σ maior, o expoente não
    amplifica demais o ruído do forward), ao custo do SINAL (E[s]~0,26 → ~15x aqui).
    ⚠️ Na verossimilhança AGUDA (σ pequeno, o SIGMA=0.02 do resto do módulo) a
    variância do estimador é CATASTRÓFICA (E[L̂]~1e68 vs ~1) → impraticável: NO FREE
    LUNCH. Curva em docs/experiments/i1_exact_pm_sign_correction.py."""
    SIG = 0.15
    y = u_exact(RADII, V0_TRUE) + SIG * np.random.default_rng(0).standard_normal(RADII.size)
    gmean, gstd, _ = posterior_grid_1d(
        lambda V: _log_prior(V[0]) - 0.5 * np.sum((y - u_exact(RADII, V[0])) ** 2) / SIG ** 2,
        np.linspace(0.02, V_MAX, 1200))
    ms, nets = [], []
    for seed in range(6):
        rf = np.random.default_rng(7000 + seed)
        ch, sg, _ = metropolis_sign_corrected(
            lambda V, rf=rf: _pm_exact_target(V, y, rf, 40, 2.0, SIG),
            [gmean], 3000, 1.2, np.random.default_rng(seed))
        ms.append(sign_weighted_mean(ch[800:, 0], sg[800:]))
        nets.append(np.mean(sg[800:]))
    assert np.mean(nets) > 0.1, np.mean(nets)                       # sinal usável (E[s])
    assert abs(np.nanmean(ms) - gmean) < 0.6 * gstd, (np.nanmean(ms), gmean, gstd)


# --- MALA: inversao por gradiente (usa a sensibilidade a parametro do M4) -----

def _dudV0_exact(r, V0, h=1e-4):
    return (u_exact(r, V0 + h) - u_exact(r, V0 - h)) / (2.0 * h)


def _grad_logpost_analytic(Varr, y):
    """(logπ, ∇logπ) com u e ∂u/∂V0 ANALITICOS."""
    V = float(Varr[0])
    if _log_prior(V) == -np.inf:
        return -np.inf, np.array([0.0])
    resid = y - u_exact(RADII, V)
    lp = -0.5 * np.sum(resid ** 2) / SIGMA ** 2
    grad = np.sum(resid * _dudV0_exact(RADII, V)) / SIGMA ** 2
    return lp, np.array([grad])


def _grad_logpost_mc(Varr, y, rng, n_paths):
    """(logπ analitico, ∇logπ por MC): o gradiente usa a sensibilidade a parametro
    (solve_parameter_sensitivity_V0); logπ analitico ISOLA o efeito do gradiente
    ruidoso. Ruido FRESCO a cada chamada (via o rng compartilhado)."""
    V = float(Varr[0])
    if _log_prior(V) == -np.inf:
        return -np.inf, np.array([0.0])
    grad = 0.0
    for r, yi in zip(RADII, y):
        res = solve_parameter_sensitivity_V0(np.array([r, 0.0, 0.0]), _G1Ball(),
                                             rng, V, n_paths=n_paths)
        grad += (yi - res.value) / SIGMA ** 2 * res.sensitivity
    lp = -0.5 * np.sum((y - u_exact(RADII, V)) ** 2) / SIGMA ** 2
    return lp, np.array([grad])


def test_mala_analytic_gradient_recovers_gold():
    """MALA (Langevin ajustado por MH) com gradiente ANALITICO recupera a posterior
    gold — valida o sampler por gradiente."""
    y = _make_data(0)
    gmean, gstd, _ = _gold(y)
    means = []
    for seed in range(4):
        ch, acc = mala(lambda V: _grad_logpost_analytic(V, y), [gmean], 4000, 0.03,
                       np.random.default_rng(seed))
        means.append(ch[1000:, 0].mean())
        assert acc > 0.5, acc
    assert abs(np.mean(means) - gmean) < 0.1 * gstd, (np.mean(means), gmean)


def test_mala_mc_gradient_unbiased_MH_corrects():
    """MALA com gradiente RUIDOSO (MC, via a sensibilidade a parametro) permanece
    NAO-VIESADO: a correcao de MH corrige o gradiente ruidoso (recupera o gold), ao
    custo de eficiencia (aceitacao cai). ULA (sem MH) VIESA. Espelho do arco I1: a
    correcao salva a nao-tendenciosidade a um custo. Curva completa (vies vs N_paths)
    em docs/experiments/i1_mala_noisy_gradient.py."""
    y = _make_data(0)
    gmean, gstd, _ = _gold(y)
    n_paths = 30                                     # gradiente bem ruidoso: efeito claro
    mala_means, ula_means = [], []
    for seed in range(4):
        rg = np.random.default_rng(4000 + seed)                    # ruido fresco do grad
        ch, _ = mala(lambda V: _grad_logpost_mc(V, y, rg, n_paths), [gmean], 2500, 0.03,
                     np.random.default_rng(seed), adjust=True)
        mala_means.append(ch[700:, 0].mean())
        rg2 = np.random.default_rng(4000 + seed)
        chu, _ = mala(lambda V: _grad_logpost_mc(V, y, rg2, n_paths), [gmean], 2500, 0.03,
                      np.random.default_rng(seed), adjust=False)
        ula_means.append(chu[700:, 0].mean())
    mala_bias = abs(np.mean(mala_means) - gmean)
    ula_bias = abs(np.mean(ula_means) - gmean)
    assert mala_bias < 0.3 * gstd, (mala_bias / gstd)              # MALA nao-viesado (MH corrige)
    assert ula_bias > mala_bias + 0.03 * gstd, (ula_bias / gstd, mala_bias / gstd)  # ULA mais viesado
