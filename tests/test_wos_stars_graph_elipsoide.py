"""O motor ESTRELADO no grafo NAO tem o vies O(eps) da tira -- em achatamento REAL.

O QUE ESTE ARQUIVO ACRESCENTA. Os gates de Kelvin no grafo
(`test_wos_stars_graph_kelvin.py`) rodam com `flattening=0`: sao gates de REDUCAO --
o grafo degenerado a esfera tem de reproduzir o caso esferico conhecido. Bem
desenhados, mas nao exercitam a geometria NAO-ESFERICA contra verdade fechada. E os
dois pontos com `flattening=0.00335` sao de reprodutibilidade/cruzamento, nao de
acuracia. O cruzamento que faltava, e que este arquivo fecha, e':

    achatamento != 0   x   motor EXATO   x   verdade fechada

por que ele importa: o cliente (mapgravy) resolve o PVCG com o contorno projetado
numa ESFERA, e declara isso como simplificacao (o §Metodo do draft2 credita a
ambiguidade geoide/quase-geoide a essa escolha). Sair da esfera exige um motor que
nao carregue vies na geometria geral -- e ate' aqui as duas metades existiam
SEPARADAS: o grafo so' rodava na tira (vies dx/eps, §1.1 do CLAUDE.md) e o motor sem
vies so' rodava na esfera.

O DISCRIMINADOR E' A MEDIA ENTRE SEMENTES, nao a semente. A media promedia o ruido de
Monte Carlo e NAO promedia vies, que e' comum a todas as trajetorias -- por isso ela
separa as duas coisas, e semente unica nao separa (item 4 do §1.1: um gate ficou verde
meses por sorte de semente).

MEDIDO (6 sementes x 5000 caminhadas, achatamento 0.1, verdade 0.323921):
    EXATO  rel por semente  +4.06 +3.69 -0.86 -1.24 +1.32 -2.75   media +0.70%
    TIRA   rel por semente +12.29 +12.35 +7.03 +10.79 +14.93 +9.22  media +11.10%
As duas tem `se` da media quase igual (1.14% e 1.12%) -- MESMA precisao. O que difere
e' a EXATIDAO: o exato fica a 0.6 sigma da verdade, a tira a 9.9 sigma. E os sinais
contam a historia sozinhos: o exato CRUZA ZERO (variancia), a tira erra sempre para o
MESMO lado (vies).

O CONTRASTE E' PARTE DO GATE, nao decoracao. Um gate que so' dissesse "o exato acerta
dentro de X%" nao afirmaria nada sobre vies -- passaria com X frouxo. Afirmando que a
TIRA REPROVA a mesma janela, o gate passa a dizer algo falsificavel: o vies que a tira
tem na geometria nao-esferica, o exato nao tem.

RESSALVA VIVA (herdada do M0, §0.1 do CLAUDE.md): o certificado de raio de estrela do
grafo e' CONVEXO. O esferoide oblato esta' coberto; topografia REAL e' nao-convexa
(reentrancias) e exigiria a cota de curvatura de dois lados, derivada e NAO codada.
Este gate valida o elipsoide -- nao autoriza o DEM.
"""
import numpy as np
import pytest

from geowalk.exterior import (KelvinNormalNeumannExactGraph, KelvinObliqueNeumann,
                              _DipoleGraphNeumannInterior)

F = 0.1                      # achatamento EXAGERADO: onde a geometria se faz sentir
R = 1.0
D = (1.0, 0.0, 0.0)
X0 = np.array([1.7, 0.3, -0.2])          # exterior (|x0| ~ 1.74 > R)
N_PATHS = 5000
SEMENTES = range(6)

# Janela sobre a MEDIA. Medida: |media| do exato = 0.70%, se da media = 1.14%.
# 6% e' ~5x o se da media (folga para o sorteio de so' 6 sementes) e ~2x abaixo do
# vies da tira (11.10%) -- larga o bastante para nao piscar por ruido, estreita o
# bastante para REPROVAR um vies da magnitude que a tira tem.
JANELA = 0.06


def _media_relativa(solver_fn, verdade):
    est = np.array([solver_fn(s) for s in SEMENTES])
    return float((est.mean() - verdade) / verdade), est


@pytest.mark.slow
def test_exato_no_grafo_nao_tem_vies_em_achatamento_real():
    """A media do motor exato bate a verdade fechada no esferoide oblato."""
    dom = _DipoleGraphNeumannInterior(flattening=F, R=R, d=D)
    verdade = dom.exact_exterior(X0)
    k = KelvinNormalNeumannExactGraph(dom)
    rel, est = _media_relativa(
        lambda s: k.solve(X0, np.random.default_rng(s), n_paths=N_PATHS).estimate,
        verdade)
    assert abs(rel) < JANELA, (
        f"media do EXATO erra {100 * rel:+.2f}% (janela {100 * JANELA:.0f}%); "
        f"por semente: {np.array2string(100 * (est - verdade) / verdade, precision=2)}")


@pytest.mark.slow
def test_a_tira_REPROVA_a_mesma_janela_e_erra_sempre_para_o_mesmo_lado():
    """O contraste que da' sentido ao gate acima -- e' o vies que se afirma ausente.

    Se algum dia a tira PASSAR nesta janela, o gate irmao deixa de significar
    "sem vies" e vira "acerta dentro de 6%", que e' outra alegacao, bem mais fraca.
    Este teste existe para que essa mudanca de significado nao passe calada.
    """
    dom = _DipoleGraphNeumannInterior(flattening=F, R=R, d=D)
    verdade = dom.exact_exterior(X0)
    k = KelvinObliqueNeumann(dom, radius=R)
    rel, est = _media_relativa(
        lambda s: k.solve(X0, np.random.default_rng(s), n_paths=N_PATHS,
                          dx=0.03, eps=0.03, max_steps=60000).estimate,
        verdade)
    assert abs(rel) > JANELA, (
        f"a TIRA passou na janela ({100 * rel:+.2f}%): o gate irmao deixou de "
        f"discriminar vies -- reveja o que ele afirma")

    # e o vies tem SINAL FIXO: e' isso que o distingue de ruido de Monte Carlo.
    rel_por_semente = (est - verdade) / verdade
    assert np.all(rel_por_semente > 0), (
        f"a tira deixou de errar sempre para o mesmo lado: "
        f"{np.array2string(100 * rel_por_semente, precision=2)}")


@pytest.mark.slow
def test_exato_e_tira_tem_a_MESMA_precisao_e_exatidao_diferente():
    """Precisao != exatidao (a disciplina do §6.1 do mapgravy, medida aqui).

    As barras nativas dos dois motores sao quase iguais nesta configuracao -- o que
    os separa NAO e' quanto espalham, e' onde centram. Sem este gate, alguem poderia
    ler a barra do motor de tira como incerteza total e concluir que ele esta' certo
    dentro dela: ele NAO esta', e a barra nao sabe disso.
    """
    dom = _DipoleGraphNeumannInterior(flattening=F, R=R, d=D)
    verdade = dom.exact_exterior(X0)
    ex = np.array([KelvinNormalNeumannExactGraph(dom).solve(
        X0, np.random.default_rng(s), n_paths=N_PATHS).estimate for s in SEMENTES])
    ti = np.array([KelvinObliqueNeumann(dom, radius=R).solve(
        X0, np.random.default_rng(s), n_paths=N_PATHS, dx=0.03, eps=0.03,
        max_steps=60000).estimate for s in SEMENTES])

    se_ex = ex.std(ddof=1) / np.sqrt(len(ex))
    se_ti = ti.std(ddof=1) / np.sqrt(len(ti))
    assert 0.5 < se_ex / se_ti < 2.0, (
        f"as precisoes deixaram de ser comparaveis (se_exato={se_ex:.4g}, "
        f"se_tira={se_ti:.4g}) -- o contraste do gate perde a forca")

    # em unidades da PROPRIA barra: o exato esta' a <2 sigma da verdade, a tira longe.
    z_ex = abs(ex.mean() - verdade) / se_ex
    z_ti = abs(ti.mean() - verdade) / se_ti
    assert z_ex < 3.0, f"o exato ficou a {z_ex:.1f} sigma da verdade"
    assert z_ti > 4.0, f"a tira ficou a so' {z_ti:.1f} sigma -- o vies sumiu?"


@pytest.mark.slow
def test_lote_tambem_bate_a_verdade_em_achatamento_real():
    """A MESMA ancora para o caminho EM LOTE -- a fisica esta' escrita duas vezes.

    O motor tem dois pontos de retorno: `solve_point_robin_inscribed` (escalar) e
    `solve_point_robin_inscribed_batched` (lote). Levantado ao sabotar o gate acima:
    o lote tinha verdade fechada SO' em `flattening=0`
    (`test_batched_recupera_dipolo_f0`); em achatamento real ele era apenas CRUZADO
    contra o escalar (`test_batched_cruza_o_escalar`, cujo proprio docstring diz "SEM
    verdade fechada"). Cruzamento e' evidencia TRANSITIVA: vale enquanto a outra copia
    estiver ancorada, e cala se as duas derivarem juntas.

    E' a forma exata de um defeito medido no cliente (mapgravy, §0.3c-bis): a escala
    fisica da sintese do GGM estava escrita duas vezes, quatro mutacoes identicas
    morriam numa copia e sobreviviam na outra, e a ancora externa validava justamente
    a que producao NAO usava. Aqui o lote e' o caminho rapido -- o que uma aplicacao
    grande tende a escolher.

    A janela e' a MESMA do gate escalar, e isso e' de proposito: ela foi justificada
    de forma independente (5x o `se` da media, 2x abaixo do vies da tira), entao
    aplica-la aqui e' uma PREDICAO, nao um ajuste a' observacao. Se o lote falhar
    nela, e' achado, nao motivo para alargar a janela.
    """
    from geowalk.wos_stars_graph import solve_point_robin_inscribed_batched

    dom = _DipoleGraphNeumannInterior(flattening=F, R=R, d=D)
    verdade = dom.exact_exterior(X0)
    k = KelvinNormalNeumannExactGraph(dom)
    rel, est = _media_relativa(
        lambda s: k.solve(X0, np.random.default_rng(s), n_paths=N_PATHS,
                          motor=solve_point_robin_inscribed_batched).estimate,
        verdade)
    assert abs(rel) < JANELA, (
        f"media do LOTE erra {100 * rel:+.2f}% (janela {100 * JANELA:.0f}%); "
        f"por semente: {np.array2string(100 * (est - verdade) / verdade, precision=2)}")
