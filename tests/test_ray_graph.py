"""
Gate de geometria pura da Task 2: interseccao raio-grafo estrelado.
`ray_graph_t` e' o root-solve 1-D consumido pelo motor (Task 4, via
`domain.graph`); aqui e' testado isolado, sem Monte Carlo (nada de rng).

f=0: EllipsoidGraph degenera na esfera unitaria -- bate `_ray_unit_sphere_t`
byte a byte dentro de 1e-9 (root-solve a 1e-12 nao deixa folga p/ mais erro).
f=0.05: gate de verdade fechada mais fraco (nao ha' formula analitica do raio
no esferoide) -- o ponto de saida do raio precisa satisfazer |p| = rho(phat).
"""
import numpy as np

from geowalk.ellipsoid_graph import EllipsoidGraph
from geowalk.wos_stars import _ray_unit_sphere_t
from geowalk.ray_graph import ray_graph_t, ray_graph_t_batch


def test_f_zero_bate_a_esfera():
    g = EllipsoidGraph(R=1.0, flattening=0.0)         # grafo degenera na esfera unitaria
    x = np.array([0.3, -0.2, 0.1]); v = np.array([0.1, 0.9, -0.4]); v = v / np.linalg.norm(v)
    assert abs(ray_graph_t(x, v, g) - _ray_unit_sphere_t(x, v)) < 1e-9


def test_ponto_de_saida_esta_no_grafo():
    g = EllipsoidGraph(R=1.0, flattening=0.05)
    x = np.array([0.2, 0.1, -0.3]); v = np.array([-0.2, 0.3, 0.9]); v = v / np.linalg.norm(v)
    t = ray_graph_t(x, v, g)
    p = x + t * v
    phat = p / np.linalg.norm(p)
    assert abs(np.linalg.norm(p) - g.rho(phat)) < 1e-10


def test_robusto_a_partir_da_fronteira():
    """O motor chama ray_graph_t tambem a partir de x JA na fronteira (evento
    de reflexao, ver motor_inscrito.py) -- g(0) fica ~0 (ruido de fp), nao
    estritamente negativo. O root-solve precisa achar o t>0 da PROXIMA
    travessia, nao ficar preso perto de t=0."""
    g = EllipsoidGraph(R=1.0, flattening=0.05)
    x = np.array([0.2, 0.1, -0.3])
    xhat = x / np.linalg.norm(x)
    x_on = xhat * g.rho(xhat)                         # ponto exatamente no grafo
    v = np.array([-0.2, 0.3, 0.9]); v = v / np.linalg.norm(v)
    if float(x_on @ v) > 0.0:                          # forca v para dentro (contrato do motor)
        v = -v
    t = ray_graph_t(x_on, v, g)
    assert t > 1e-6                                    # nao deve travar perto de 0
    p = x_on + t * v
    phat = p / np.linalg.norm(p)
    assert abs(np.linalg.norm(p) - g.rho(phat)) < 1e-10


def test_robusto_a_ruido_de_fp_para_fora_da_fronteira():
    """Cobre o ramo `if g_lo > 0.0` (linhas 50-62 de ray_graph.py) -- o loop
    de dobra que recupera quando x saiu da fronteira por ruido de fp E g(0)
    fica ESTRITAMENTE positivo (nao so' ~0). `test_robusto_a_partir_da_fronteira`
    usa x exatamente no grafo, onde g(0)==0.0, e por isso nunca entra nesse
    ramo. Aqui perturbamos x para FORA ao longo da direcao radial por 1e-12
    (phat nao muda, so' o raio) -- isso garante g(0) > 0 e forca o loop de
    dobra a rodar antes do bracket normal."""
    g = EllipsoidGraph(R=1.0, flattening=0.05)
    x = np.array([0.2, 0.1, -0.3])
    xhat = x / np.linalg.norm(x)
    x_on = xhat * g.rho(xhat)                          # ponto exatamente no grafo
    x_out = x_on * (1.0 + 1e-12)                        # perturba para fora (mesma direcao)
    v = np.array([-0.2, 0.3, 0.9]); v = v / np.linalg.norm(v)
    if float(x_out @ v) > 0.0:                          # forca v para dentro (contrato do motor)
        v = -v

    # confirma que a perturbacao realmente forca g(0) > 0 (senao o teste nao
    # exerceria o ramo alvo).
    r0 = float(np.linalg.norm(x_out))
    phat0 = x_out / r0
    g0 = r0 - float(g.rho(phat0))
    assert g0 > 0.0

    t = ray_graph_t(x_out, v, g)
    assert t > 0.0                                      # root valido apos recuperar o bracket
    p = x_out + t * v
    phat = p / np.linalg.norm(p)
    assert abs(np.linalg.norm(p) - g.rho(phat)) < 1e-10


def test_raio_rasante_nao_lanca_e_acha_raiz_valida():
    """Trava o fix de causa-raiz (bracket [0,t_hi] garantido pela geometria
    estrelada, sem busca dedicada de t_lo): um ponto na fronteira do grafo
    com uma direcao QUASE TANGENTE (cos_th ~ 1e-12, "rasante") nao pode
    lancar RuntimeError -- essa era a falha que o motor (motor_inscrito.py)
    contornava resortiando v, um rejection sampling enviesado (descarta
    exatamente as direcoes rasantes que carregam o peso 1/cos_th pesado em
    f>0). `ray_graph_t` precisa devolver um cruzamento valido direto."""
    g = EllipsoidGraph(R=1.0, flattening=0.05)
    xhat = np.array([-0.8185507395019386, 0.3942581658884414, 0.4418098808270566])
    xhat = xhat / np.linalg.norm(xhat)
    x_on = xhat * g.rho(xhat)                          # ponto exatamente no grafo
    n_p = g.outward_normal(x_on)

    v = np.array([-0.31357014276196105, -0.913029327715012, 0.2608662728305763])
    v = v / np.linalg.norm(v)
    v_t = v - (v @ n_p) * n_p
    v_t = v_t / np.linalg.norm(v_t)
    cos_th = 1.68336110705886e-14                       # rasante: quase tangente
    v_rasante = v_t * np.sqrt(1.0 - cos_th ** 2) - n_p * cos_th
    v_rasante = v_rasante / np.linalg.norm(v_rasante)
    assert float(n_p @ v_rasante) < 0.0                 # confirma "pra dentro" (por pouco)

    t = ray_graph_t(x_on, v_rasante, g)                 # nao deve lancar
    assert t > 0.0
    p = x_on + t * v_rasante
    phat = p / np.linalg.norm(p)
    assert abs(np.linalg.norm(p) - g.rho(phat)) < 1e-9


def test_batch_bate_o_escalar_linha_a_linha():
    g = EllipsoidGraph(flattening=0.05)
    for seed in range(5):                              # multi-seed: nao e' anedota de 1 rng
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((32, 3)); X /= np.linalg.norm(X, axis=1, keepdims=True); X *= 0.4
        V = rng.standard_normal((32, 3)); V /= np.linalg.norm(V, axis=1, keepdims=True)
        # garante v "para dentro" onde precisar (contrato do motor); aqui interior, tanto faz
        tb = ray_graph_t_batch(X, V, g)
        ts = np.array([ray_graph_t(X[i], V[i], g) for i in range(len(X))])
        assert np.allclose(tb, ts, atol=1e-10), (seed, np.abs(tb - ts).max())


def test_batch_f_zero_bate_a_esfera():
    from geowalk.wos_stars import _ray_unit_sphere_t
    g = EllipsoidGraph(flattening=0.0)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((16,3)); X/=np.linalg.norm(X,axis=1,keepdims=True); X*=0.5
        V = rng.standard_normal((16,3)); V/=np.linalg.norm(V,axis=1,keepdims=True)
        tb = ray_graph_t_batch(X, V, g)
        ts = np.array([_ray_unit_sphere_t(X[i], V[i]) for i in range(len(X))])
        assert np.allclose(tb, ts, atol=1e-9), seed


def test_batch_ponto_de_saida_no_grafo():
    g = EllipsoidGraph(flattening=0.05)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((16,3)); X/=np.linalg.norm(X,axis=1,keepdims=True); X*=0.3
        V = rng.standard_normal((16,3)); V/=np.linalg.norm(V,axis=1,keepdims=True)
        t = ray_graph_t_batch(X, V, g); P = X + t[:,None]*V
        phat = P/np.linalg.norm(P,axis=1,keepdims=True)
        assert np.allclose(np.linalg.norm(P,axis=1), g.rho(phat), atol=1e-9), seed


def _linha_rasante(rng, g, cos_th, outside_eps=0.0):
    """Constroi 1 linha (x, v) na fronteira (ou logo apos ela) com direcao
    quase-tangente, generalizando `test_raio_rasante_nao_lanca_e_acha_raiz_valida`
    p/ xhat/v_t sorteados em vez de fixos."""
    xhat = rng.standard_normal(3); xhat /= np.linalg.norm(xhat)
    x_on = xhat * g.rho(xhat)                           # ponto exatamente no grafo
    n_p = g.outward_normal(x_on)

    v_raw = rng.standard_normal(3)
    v_t = v_raw - (v_raw @ n_p) * n_p                    # componente tangencial
    v_t = v_t / np.linalg.norm(v_t)
    v_rasante = v_t * np.sqrt(1.0 - cos_th ** 2) - n_p * cos_th
    v_rasante = v_rasante / np.linalg.norm(v_rasante)
    if float(n_p @ v_rasante) > 0.0:                     # contrato do motor: v pra dentro
        v_rasante = -v_rasante
    assert float(n_p @ v_rasante) < 0.0

    x = x_on * (1.0 + outside_eps)                       # eps>0 empurra pra FORA (g(0)>0)
    return x, v_rasante


def test_batch_raio_rasante_nao_lanca():
    """Versao em lote de `test_raio_rasante_nao_lanca_e_acha_raiz_valida`: o
    review apontou que os testes do batch nao cobriam o caso rasante/quase-
    tangente que `ray_graph_t_batch` foi escrito p/ defender (bracket
    [0,t_hi] mascarado, clamp `g_lo = min(g(0),0)`). Mistura linhas rasantes
    (varios cos_th, incl. o valor 1.68e-14 do teste escalar), uma linha
    perturbada p/ FORA da fronteira (exercita o clamp de `g_lo`) e linhas
    comuns (interior, nao rasante) -- tudo num unico batch, sem lancar."""
    g = EllipsoidGraph(R=1.0, flattening=0.05)
    rng = np.random.default_rng(42)

    rows = []

    # linhas rasantes com cos_th decrescente (ate' o mesmo patamar do teste
    # escalar) -- ponto exatamente na fronteira, g(0)==0.0.
    for cos_th in (1e-6, 1e-8, 1e-10, 1e-12, 1.68336110705886e-14):
        rows.append(_linha_rasante(rng, g, cos_th))

    # mesma linha rasante do teste escalar, byte a byte (cobre o caso exato
    # ja' aprovado, agora dentro do lote).
    xhat = np.array([-0.8185507395019386, 0.3942581658884414, 0.4418098808270566])
    xhat = xhat / np.linalg.norm(xhat)
    x_on = xhat * g.rho(xhat)
    n_p = g.outward_normal(x_on)
    v = np.array([-0.31357014276196105, -0.913029327715012, 0.2608662728305763])
    v = v / np.linalg.norm(v)
    v_t = v - (v @ n_p) * n_p
    v_t = v_t / np.linalg.norm(v_t)
    cos_th = 1.68336110705886e-14
    v_rasante = v_t * np.sqrt(1.0 - cos_th ** 2) - n_p * cos_th
    v_rasante = v_rasante / np.linalg.norm(v_rasante)
    rows.append((x_on, v_rasante))

    # linha rasante perturbada p/ FORA da fronteira -- exercita o ramo
    # `g_lo = min(g(0), 0.0)` (g(0) fica ESTRITAMENTE positivo, nao so' ~0).
    x_fora, v_fora = _linha_rasante(rng, g, 1e-13, outside_eps=1e-12)
    r0 = float(np.linalg.norm(x_fora)); phat0 = x_fora / r0
    assert r0 - float(g.rho(phat0)) > 0.0                # confirma g(0)>0 de fato
    rows.append((x_fora, v_fora))

    # linhas comuns (interior, direcao arbitraria) -- o lote nao pode ser so'
    # caso extremo, tem que continuar acertando o caminho normal tambem.
    for _ in range(4):
        x_i = rng.standard_normal(3); x_i /= np.linalg.norm(x_i); x_i *= 0.4
        v_i = rng.standard_normal(3); v_i /= np.linalg.norm(v_i)
        rows.append((x_i, v_i))

    X = np.array([r[0] for r in rows])
    V = np.array([r[1] for r in rows])
    assert 8 <= len(rows) <= 16

    t = ray_graph_t_batch(X, V, g)                       # nao deve lancar
    assert np.all(t > 0.0)
    P = X + t[:, None] * V
    phat = P / np.linalg.norm(P, axis=1, keepdims=True)
    assert np.allclose(np.linalg.norm(P, axis=1), g.rho(phat), atol=1e-9)
