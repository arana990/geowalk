"""
Gates da sintese de harmonicos esfericos (`geowalk/harmonics.py`).

Todos deterministicos (sem Monte Carlo): a sintese e' algebra, entao a verdade
e' fechada e a tolerancia e' de ponto flutuante, nao estatistica. Nenhum destes
gates precisa de multi-semente -- a regra 4 da Sec. 1.1 vale para gates que
rodam o motor.

Os tres que importam:
  1. grau 1 == dipolo analitico, o gabarito JA validado do `exterior.py`
     (amarra o codigo novo a uma verdade que o projeto ja confia);
  2. -dF/dr bate diferenca finita (armadilha de sinal/fator);
  3. o campo e' harmonico fora da esfera (laplaciano ~ 0).

Run:  python -m pytest tests/test_harmonics.py -v
"""

import numpy as np
import pytest

from geowalk.harmonics import legendre_bar, synth


def _coef(nmax):
    """(C, S) zerados de forma (nmax+1, nmax+1)."""
    z = np.zeros((nmax + 1, nmax + 1))
    return z.copy(), z.copy()


def _pontos_exteriores(n=40, seed=20260720):
    """Pontos aleatorios com |x| em [1.5, 4] -- bem fora da esfera unitaria."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    r = rng.uniform(1.5, 4.0, size=(n, 1))
    return v * r


# --- 1. amarracao ao gabarito ja validado -------------------------------------

def test_grau_1_reproduz_o_dipolo_analitico():
    """
    Grau 1 e' o dipolo -- amarra o codigo novo ao gabarito JA validado do
    `exterior.py` (T = (x.d)/|x|^3).

    NESTA convencao (ver `harmonics` docstring) Pbar_10 = sqrt(3) t e
    Pbar_11 = sqrt(3/2) u. Como (t, u cos lon, u sin lon) = (z, x, y)/r:

        W_1 = [sqrt(3) C10 z + sqrt(3/2) C11 x + sqrt(3/2) S11 y] / r

    logo escolhendo C10 = dz/sqrt(3), C11 = dx/sqrt(3/2), S11 = dy/sqrt(3/2)
    vem W_1 = (d.x)/r e portanto F = (R/r)^2 (d.x)/r = R^2 (d.x)/|x|^3.

    Os fatores sqrt(3) e sqrt(3/2) DIFERENTES entre m=0 e m=1 sao a assinatura
    da convencao (o fator 2-delta_m0 fica na soma, nao no Pbar). Se alguem
    trocar a normalizacao, este gate cai junto com o teorema da adicao.

    Igualdade ALGEBRICA -- tolerancia de ponto flutuante, nao estatistica.
    """
    d = np.array([0.3, -0.7, 1.1])
    C, S = _coef(1)
    C[1, 0] = d[2] / np.sqrt(3.0)
    C[1, 1] = d[0] / np.sqrt(1.5)
    S[1, 1] = d[1] / np.sqrt(1.5)

    pts = _pontos_exteriores()
    obtido = synth(C, S, pts, nmax=1, radius=1.0, kind="potential")
    verdade = (pts @ d) / np.linalg.norm(pts, axis=1) ** 3

    assert np.allclose(obtido, verdade, rtol=1e-13, atol=1e-14)


def test_teorema_da_adicao_trava_a_convencao():
    """
    sum_m (2 - delta_m0) Pbar_nm(t)^2 = 2n+1.

    E' a identidade que FIXA a normalizacao deste modulo (a mesma do ggm.py do
    mapgravy). Trocar a recursao por outra convencao -- ex.: absorver o fator 2
    no Pbar, que daria Pbar_11 = sqrt(3) u -- quebra este gate. Sem ele, uma
    troca de convencao passaria silenciosa e so apareceria como erro de sqrt(2)
    nos termos m>0 de dado real.
    """
    nmax = 8
    t = np.array([0.0, 0.3, -0.8, 0.95])
    P = legendre_bar(nmax, t)
    for n in range(nmax + 1):
        peso = np.where(np.arange(n + 1) == 0, 1.0, 2.0)
        s = (peso * P[:, n, :n + 1] ** 2).sum(axis=1)
        assert np.allclose(s, 2 * n + 1, atol=1e-10), (n, s)


def test_grau_1_dipolo_escala_com_o_raio_ao_quadrado():
    """O fator R^2 da relacao acima e' exato: dobrar R quadruplica o campo."""
    d = np.array([1.0, 0.0, 0.0])
    C, S = _coef(1)
    C[1, 1] = d[0]
    pts = _pontos_exteriores()

    f1 = synth(C, S, pts, nmax=1, radius=1.0)
    f2 = synth(C, S, pts, nmax=1, radius=2.0)

    assert np.allclose(f2, 4.0 * f1, rtol=1e-13)


# --- 2. a armadilha de sinal/fator --------------------------------------------

@pytest.mark.parametrize("nmax", [1, 3, 6])
def test_derivada_radial_bate_diferenca_finita(nmax):
    """
    `kind='neg_dr'` deve ser -dF/dr conferido NUMERICAMENTE, nao pela algebra que
    o produziu. E' o mesmo teste-armadilha do `test_general_r_bc_is_exact_by_
    finite_difference` no exterior.py: sinal invertido ou fator (n+1) trocado
    passa despercebido em toda inspecao visual e morre aqui.
    """
    rng = np.random.default_rng(20260720)
    C, S = _coef(nmax)
    for n in range(1, nmax + 1):
        for m in range(n + 1):
            C[n, m] = rng.normal() / (n * n)
            if m > 0:
                S[n, m] = rng.normal() / (n * n)

    pts = _pontos_exteriores(n=25)
    r = np.linalg.norm(pts, axis=1, keepdims=True)
    u = pts / r
    h = 1e-6

    f_mais = synth(C, S, pts + h * u, nmax=nmax, kind="potential")
    f_menos = synth(C, S, pts - h * u, nmax=nmax, kind="potential")
    df_dr_num = (f_mais - f_menos) / (2 * h)

    obtido = synth(C, S, pts, nmax=nmax, kind="neg_dr")

    assert np.allclose(obtido, -df_dr_num, rtol=1e-6, atol=1e-9)


def test_derivada_radial_tem_o_sinal_do_decaimento():
    """
    Trava de sinal grosseira, independente da anterior: um campo de grau 1 com
    C10>0 decai com r no eixo +z, logo dF/dr<0 e -dF/dr>0 la. Se alguem inverter
    o sinal de `neg_dr`, este gate cai mesmo que a diferenca finita seja refeita
    com o mesmo erro.
    """
    C, S = _coef(1)
    C[1, 0] = 1.0
    p = np.array([[0.0, 0.0, 2.0]])

    assert synth(C, S, p, nmax=1, kind="potential")[0] > 0
    assert synth(C, S, p, nmax=1, kind="neg_dr")[0] > 0


# --- 3. o campo e' harmonico --------------------------------------------------

def test_campo_e_harmonico_fora_da_esfera():
    """Laplaciano por diferenca finita de 7 pontos ~ 0 (o campo resolve Laplace)."""
    rng = np.random.default_rng(20260720)
    nmax = 4
    C, S = _coef(nmax)
    for n in range(1, nmax + 1):
        for m in range(n + 1):
            C[n, m] = rng.normal() / (n * n)
            if m > 0:
                S[n, m] = rng.normal() / (n * n)

    pts = _pontos_exteriores(n=15, seed=7)
    h = 1e-4
    lap = np.zeros(len(pts))
    f0 = synth(C, S, pts, nmax=nmax)
    for eixo in range(3):
        e = np.zeros(3)
        e[eixo] = h
        lap += (synth(C, S, pts + e, nmax=nmax)
                + synth(C, S, pts - e, nmax=nmax) - 2 * f0) / h ** 2

    escala = np.abs(f0).max()
    assert np.abs(lap).max() < 1e-4 * escala


# --- 4. estruturais da Legendre -----------------------------------------------

def test_legendre_bar_valores_fechados_de_grau_baixo():
    """
    Pbar_00=1, Pbar_10=sqrt(3)t, Pbar_11=sqrt(3/2)u, Pbar_20=sqrt(5)(3t^2-1)/2.

    O sqrt(3/2) em (1,1) -- e nao sqrt(3) -- e' a convencao deste modulo. Ver
    `test_teorema_da_adicao_trava_a_convencao`.
    """
    t = np.array([0.0, 0.3, -0.8, 1.0])
    u = np.sqrt(1 - t * t)
    P = legendre_bar(2, t)

    assert np.allclose(P[:, 0, 0], 1.0)
    assert np.allclose(P[:, 1, 0], np.sqrt(3.0) * t)
    assert np.allclose(P[:, 1, 1], np.sqrt(1.5) * u)
    assert np.allclose(P[:, 2, 0], np.sqrt(5.0) * (3 * t * t - 1) / 2)


def test_legendre_bar_e_triangular_inferior():
    """Pbar_nm nao existe para m>n -- deve ficar zerado."""
    P = legendre_bar(5, np.array([0.4]))
    for n in range(6):
        for m in range(n + 1, 6):
            assert P[0, n, m] == 0.0


def test_nao_ha_conversor_de_schmidt():
    """
    NAO existe conversor Schmidt->esta convencao, de proposito: escrito de
    memoria ele erra por sqrt(2) nos termos m>0 e o resultado fica plausivel.
    Este gate trava a AUSENCIA -- se alguem adicionar um, que seja junto com
    validacao contra valor publicado (ex.: momento de dipolo do IGRF), e ai
    troque este teste pelo gate de verdade.
    """
    import geowalk.harmonics as h

    assert not hasattr(h, "schmidt_to_full")
    assert "SEMI-NORMALIZADOS DE SCHMIDT" in h.__doc__


# --- 5. avaliador compilado (caminho quente do motor) -------------------------

def test_datum_compilado_bate_o_synth():
    """
    `compila_datum` e' otimizacao de VELOCIDADE, entao tem que ser identico ao
    `synth` -- nao "proximo". Diferenca aqui e' bug, nao tolerancia.

    Existe porque o motor exato e' escalar por trajetoria e chama o datum com UM
    ponto por vez, regime em que o `synth` gasta ~480 us contra ~44 us do
    compilado (medido a nmax=13).
    """
    from geowalk.harmonics import compila_datum

    rng = np.random.default_rng(20260721)
    nmax = 8
    C, S = _coef(nmax)
    for n in range(1, nmax + 1):
        for m in range(n + 1):
            C[n, m] = rng.normal() / n**2
            if m > 0:
                S[n, m] = rng.normal() / n**2

    pts = _pontos_exteriores(n=30)
    for kind in ("potential", "neg_dr"):
        d = compila_datum(C, S, nmax, radius=1.0, kind=kind)
        ref = synth(C, S, pts, nmax=nmax, radius=1.0, kind=kind)
        obtido = np.array([d(p) for p in pts])
        assert np.allclose(obtido, ref, rtol=1e-12, atol=1e-14), kind


def test_datum_compilado_aceita_lote():
    """Passando (M,3) deve cair no caminho vetorizado e devolver (M,)."""
    from geowalk.harmonics import compila_datum

    C, S = _coef(3)
    C[1, 0], C[2, 1], S[3, 2] = 1.0, 0.5, -0.3
    pts = _pontos_exteriores(n=12)
    d = compila_datum(C, S, 3, radius=1.0, kind="neg_dr")

    lote = d(pts)
    assert lote.shape == (12,)
    assert np.allclose(lote, [d(p) for p in pts], rtol=1e-12)
