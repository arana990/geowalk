"""Gates para M3b — covariância entre estimadores acoplados (geowalk/coupled.py).

Protocolo (§4.1 do CLAUDE.md): multi-semente ou não conta; tolerância ciente de
viés/variância; verdade fechada em cada peça; nunca `4·std_err`.

O estimador aqui é NÃO-ENVIESADO (WoS exato para Laplace + np.cov ddof=1), então
o desvio é ruído de Monte Carlo puro — mas o objeto medido é uma covariância
AMOSTRAL, cuja própria variância escala como (4º momento)/N. As tolerâncias
abaixo são calibradas pela dispersão MEDIDA entre sementes (spread ~7e-4 no gate
de 0.10 a N=20000; ver commit), não por barra nativa.

Verdade fechada: S_ab(x) = h[g_a·g_b](x) − h[g_a](x)·h[g_b](x), extensão
harmônica de produtos na bola. Para g_a=x₁, g_b=x₁²:
    h[x₁]  = x₁
    h[x₁²] = x₁² − |x|²/3 + 1/3
    h[x₁³] = x₁³ − (3/5) x₁|x|² + (3/5) x₁
"""
import numpy as np

from geowalk.coupled import solve_covariance, cov_bootstrap
from geowalk.sphere import UnitBall

# Funcionais de fronteira (idioma de último eixo, vetorizados).
G_A = lambda p: p[..., 0]           # g_a = x₁  (harmônico, u=x₁)
G_B = lambda p: p[..., 0] ** 2      # g_b = x₁² (dado de fronteira, não harmônico)

N_PATHS = 20_000
EPS = 1e-3          # viés O(eps) ~ 6e-4 no gate de 0.10, dentro da tolerância
SEEDS = range(6)


def _truth_cov_x1_x1sq(x):
    """S_ab fechado para g_a=x₁, g_b=x₁² num passeio único partindo de x."""
    x = np.asarray(x, float)
    x1 = x[0]
    r2 = float(x @ x)
    h1 = x1
    h2 = x1 ** 2 - r2 / 3.0 + 1.0 / 3.0
    h3 = x1 ** 3 - 0.6 * x1 * r2 + 0.6 * x1
    return h3 - h1 * h2


def test_offdiagonal_cov_exact_multi_seed():
    """Gate apertado: S_ab = 0.10 exato para g_a=x₁, g_b=x₁² em x=(0.5,0,0),
    verificado em ≥2 pontos, multi-semente. Passeio único → verdade fechada limpa."""
    ball = UnitBall(1.0)
    for x in ([0.5, 0.0, 0.0], [0.2, 0.1, 0.3]):
        truth = _truth_cov_x1_x1sq(x)
        ests = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            res = solve_covariance(np.array(x), ball, rng, [G_A, G_B],
                                   n_paths=N_PATHS, eps=EPS)
            ests.append(res.cov[0, 1])
        ests = np.array(ests)
        # média sobre sementes: viés (eps + estimador) desprezível
        assert abs(ests.mean() - truth) < 6e-3, \
            f"x={x}: mean S_ab={ests.mean():.5f} vs truth {truth:.5f}"
        # cada semente dentro de ~15 desvios medidos — pega fator 2 / troca de sinal
        assert np.abs(ests - truth).max() < 2e-2, \
            f"x={x}: per-seed spread too large: {ests}"
    # confere o valor canônico do spec explicitamente
    assert abs(_truth_cov_x1_x1sq([0.5, 0.0, 0.0]) - 0.10) < 1e-12


def test_diagonal_variance_one_third_at_centre():
    """Gate apertado: diagonal g=x₁ no centro dá Var=1/3. Dois funcionais
    IDÊNTICOS acoplados → matriz toda 1/3 (correlação 1), reproduzindo a
    variância nativa."""
    ball = UnitBall(1.0)
    truth = 1.0 / 3.0
    diag, offd = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        res = solve_covariance(np.array([0.0, 0.0, 0.0]), ball, rng, [G_A, G_A],
                               n_paths=N_PATHS, eps=EPS)
        diag.append(res.cov[0, 0])
        offd.append(res.cov[0, 1])
    diag, offd = np.array(diag), np.array(offd)
    assert abs(diag.mean() - truth) < 6e-3, f"diag mean {diag.mean():.5f} vs 1/3"
    assert np.abs(diag - truth).max() < 2e-2, f"per-seed diag spread: {diag}"
    # funcionais idênticos ⇒ off-diagonal = diagonal (correlação 1, bit-idêntico)
    assert np.allclose(offd, diag), "identical functionals must be perfectly correlated"


def test_crn_paired_variance_reduction():
    """Regressão CRN (barra pareada): para dois pontos próximos e o mesmo dado,
    Var[Û(x₁)−Û(x₂)] = S₁₁+S₂₂−2S₁₂ acoplado deve ser << a versão independente
    (S₁₁+S₂₂). Confirma que o acoplamento realmente correlaciona os estimadores."""
    ball = UnitBall(1.0)
    pts = np.array([[0.30, 0.0, 0.0], [0.34, 0.0, 0.0]])
    ratios = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        res = solve_covariance(pts, ball, rng, [G_A, G_A], n_paths=N_PATHS, eps=EPS)
        S = res.cov
        assert S[0, 1] > 0, f"CRN deve dar covariância positiva, S01={S[0,1]:.4f}"
        paired = S[0, 0] + S[1, 1] - 2 * S[0, 1]
        indep = S[0, 0] + S[1, 1]
        ratios.append(paired / indep)
    ratios = np.array(ratios)
    # pontos muito próximos → passeios quase idênticos → redução drástica (~90×)
    assert ratios.max() < 0.05, f"paired/indep ratios not small enough: {ratios}"


def test_cov_bootstrap_bar_covers_truth():
    """Gate leve do bootstrap: a barra reamostrada das N linhas é positiva e
    cobre a verdade fechada 0.10 (|est−truth| dentro de poucos desvios de
    bootstrap). É a única barra honesta para a covariância (não há nativa)."""
    ball = UnitBall(1.0)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        res = solve_covariance(np.array([0.5, 0.0, 0.0]), ball, rng, [G_A, G_B],
                               n_paths=N_PATHS, eps=EPS)
        bstd = cov_bootstrap(res, np.random.default_rng(seed + 100), B=400)
        assert bstd[0, 1] > 0
        assert abs(res.cov[0, 1] - 0.10) < 4 * bstd[0, 1], \
            f"seed {seed}: est {res.cov[0,1]:.5f}, boot std {bstd[0,1]:.5f}"


def test_estimator_cov_and_contrast_factor_N():
    """Convenção de fator N: estimator_cov = S/N e contrast_variance = a^T S a / N.
    Confundir S com Σ é o erro clássico do módulo — este gate o trava."""
    ball = UnitBall(1.0)
    rng = np.random.default_rng(0)
    res = solve_covariance(np.array([0.5, 0.0, 0.0]), ball, rng, [G_A, G_B],
                           n_paths=5000, eps=EPS)
    assert np.allclose(res.estimator_cov, res.cov / res.n_paths)
    a = np.array([1.0, -1.0])
    expected = float(a @ res.cov @ a) / res.n_paths
    assert abs(res.contrast_variance(a) - expected) < 1e-15


def test_reproducibility_bit_identical():
    """Mesma semente ⇒ matriz de contribuições bit-idêntica (invariante 4, §2)."""
    ball = UnitBall(1.0)
    x = np.array([0.4, 0.1, 0.2])
    r1 = solve_covariance(x, ball, np.random.default_rng(7), [G_A, G_B], n_paths=3000, eps=EPS)
    r2 = solve_covariance(x, ball, np.random.default_rng(7), [G_A, G_B], n_paths=3000, eps=EPS)
    assert np.array_equal(r1.contributions, r2.contributions)
    assert np.array_equal(r1.cov, r2.cov)
