import json, os, pytest

JSON = "docs/experiments/inversao_heterogenea_crossover.json"


@pytest.mark.skipif(not os.path.exists(JSON), reason="rode o experimento primeiro")
def test_variance_inflation_decays_with_n_paths():
    rows = sorted(json.load(open(JSON)), key=lambda r: r["n_paths"])
    ratios = [r["std_ratio"] for r in rows]
    # inflação de variância cai dos EXTREMOS (n_paths menor -> maior): checa só as
    # pontas (o ponto do meio não é forçado a ficar entre elas com poucas sementes)
    assert ratios[0] > ratios[-1], ratios
    assert ratios[-1] < 1.3, ratios          # em N alto ~ regime acurado (I1)
    # recuperação melhora com N
    errs = [r["mean_err"] for r in rows]
    assert errs[-1] <= errs[0] + 0.02, errs
