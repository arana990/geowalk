"""Marca automaticamente os gates LENTOS (motor de Monte Carlo a N alto ou
multi-semente) com `slow`, sem editar cada arquivo de teste.

Loop de desenvolvimento:  pytest -m "not slow"   (~segundos)
Suite completa (portao):   pytest -n auto         (paralelo; antes de commit/merge)

Os gates de matematica pura, estruturais e de reprodutibilidade BARATA (N
pequeno) NAO estao aqui de proposito -- rodam em milissegundos e sao o feedback
rapido.

Ao adicionar um gate novo, NAO adivinhe se ele e' lento: meca.

    pytest -m "not slow" --durations=25

Se aparecer acima de ~10 s, o nome entra aqui. Foi assim que os 18 gates de
2026-07-20 foram achados -- a lista herdada dizia que o loop rapido levava
"segundos" e ele levava 15 minutos. Um loop de desenvolvimento lento nao e' um
inconveniente: ele treina quem desenvolve a pular o teste.

Herdado do mapgravy, menos os gates de geodesia (que ficaram no cliente).
"""
import pytest

_SLOW = {
    # --- Robin BLINDADO (03/10/2026): a varredura leva ~16 s; o ponto unico
    #     fica no laco rapido, pelo argumento da deteccao precoce (§4.2)
    "test_o_motor_BLINDADO_VARRE_sigma_e_c_contra_a_verdade_fechada",
    # --- herdados do mapgravy: gates de acuracia a N alto ---
    # refletido / obliquo
    "test_xy_analytic",
    "test_error_bar_honesty",
    "test_xy_analytic_oblique",
    "test_constant_solution_recovered_across_theta",
    "test_reproduces_harmonic_at_moderate_theta",
    # exterior / Kelvin
    "test_dipole_within_error_bars",
    "test_oblique_neumann_anchor_theta0",
    "test_oblique_neumann_theta_sweep",
    "test_general_r_recovers_dipole",
    # solver / walk-on-stars
    "test_validate_against_truth_dirichlet",
    "test_gate_xy_coercive_c_half",
    "test_constant_solution_exact",
    "test_frac_truncated_is_small",
    # --- ACRESCENTADOS 2026-07-20 por MEDIDA (--durations), nao por suposicao ---
    # A lista herdada era sub-inclusiva AQUI: no mapgravy estes gates ficavam
    # escondidos atras dos de geodesia (maiores), que nao vieram na extracao.
    # Sem eles marcados o loop "rapido" levava 15 min. Limiar adotado: 10 s.
    "test_batched_matches_scalar",              # 694 s -- o maior da suite inteira
    "test_gate_bump_verdade_fechada",           # 509 s
    "test_gate_c_variavel_na_esfera",           # 392 s
    "test_kelvin_elipsoide_recupera_dipolo",    # 287 s
    "test_adaptador_pvcsolver_exato_valida_dipolo",  # 143 s
    "test_kelvin_elipsoide_flat_reproduz_esferico",  # 135 s
    "test_kelvin_exato_recupera_dipolo_theta0",  # 74 s
    "test_std_error_predicts_actual_error",     # 53 s
    "test_achatamento_zero_reduz_a_esfera",     # 45 s
    "test_bump_zero_reduz_a_esfera",            # 44 s
    "test_g3_recursao_e_supercritica",          # 43 s
    "test_c_campo_constante_equivale_a_escalar",  # 40 s
    "test_pointwise_accuracy",                  # 40 s
    "test_kelvin_elipsoide_reprodutibilidade",  # 26 s
    "test_g2_termo_tangencial_diferenciado_bate_verdade",  # 23 s (parametrizado)
    "test_oblique_neumann_reproducibility",     # 17 s
    "test_default_eps_e_dx_sobre_rho_cal",      # 16 s
    "test_g1_theta0_recupera_wos_stars",        # 11 s
    "test_batched_bate_o_escalar_datum_rugoso",  # 18 s (6 sementes escalar+batched)
    # --- wos_stars_graph.py (motor P9 promovido, Task 3): MC multi-semente ---
    "test_bate_verdade_robin_na_bola",          # 8 sementes x 40k
    "test_erro_cai_como_1_sqrt_N_na_bola",      # 8 sementes x {10k,40k,160k}
    # --- KelvinNormalNeumannExactGraph (Task 4, embrulho de Kelvin do grafo) ---
    "test_f_zero_bate_a_verdade",               # 6 sementes x 5000
    "test_clamp_e_zero_em_f_zero",              # 6 sementes x 5000, xfail(strict)
    "test_batched_recupera_dipolo_f0",          # 6 sementes x 8000, batched
    "test_batched_cruza_o_escalar",             # 6+6 sementes x 4000, batched vs escalar
    # --- ACRESCENTADOS 2026-08-03 por MEDIDA (--durations) --- M1(real/complexo/VR),
    # M4(ocupacao/gradiente), M2, M6, M3b. Multi-semente 20k-60k passeios escalares.
    # screened (M1 real):
    "test_variable_V_bias_converges_with_r_cap",
    "test_mms_variable_V_and_source",
    "test_r_cap_still_correct_for_constant_V",
    "test_constant_source_poisson_matches_closed_form",
    "test_yukawa_constant_V_matches_closed_form",
    # observables (M4 ocupacao):
    "test_local_time_boundary_conservation",
    "test_occupation_volumetric_mean_exit_time",
    "test_region_indicator_additivity_exact",
    # helmholtz (M1 complexo + VR):
    "test_decay_regression_matches_closed_form",
    "test_helmholtz_real_matches_closed_form",
    "test_complex_V_matches_closed_form",
    "test_cv_reduces_variance_and_is_consistent",
    "test_variance_grows_toward_resonance",
    # sensitivities (M4 gradiente BEL):
    "test_gradient_xy",                          # 18 s
    "test_gradient_xyz",                         # 15 s
    "test_variance_grows_like_inverse_R0_near_boundary",  # 13 s
    "test_error_decreases_with_N",               # 12 s
    "test_gradient_linear_harmonic",             # 11 s
    "test_antithetic_branch_matches_xy",         # 11 s
    "test_parameter_sensitivity_V0_matches_closed_form",  # 40k x 6 (score du/dV0)
    # sensitivities (M4 sensibilidade a parametro log-linear, Task 2 Marco 1):
    "test_loglinear_sensitivity_matches_closed_form_1d",  # 62 s (20k x 5 sementes)
    "test_loglinear_sensitivity_transverse_is_zero",      # 12 s (20k, 1 semente)
    # variable_coeff (M2):
    "test_smooth_variable_V_bias_decays_and_accurate",  # 114 s
    "test_log_linear_K_constant_V_matches_closed_form",  # 57 s
    # adjoint (M6):
    "test_v_zero_matches_selfadjoint_closed_form",  # 83 s
    "test_advective_step_bias_converges_with_dt",   # 21 s
    "test_advective_duality_closed_form_and_reciprocity",  # 20 s
    # inference (I1-lite) -- so o gate com forward MC e' lento; sampler+gold sao ~1s:
    "test_mc_forward_inversion_recovers_gold_within_tolerance",  # ~130 s (MC-em-MCMC)
    # inference (I1 correcao do vies) -- MCMC com forward MC:
    "test_deconv_cures_where_forward_accurate",   # N=80, naive+deconv
    "test_deconv_breaks_where_forward_noisy",     # N=20 (cadeia congelada por sinal)
    "test_exact_pm_recovers_gold_when_well_conditioned",  # roleta russa + corr. de sinal
    "test_mala_analytic_gradient_recovers_gold",          # MALA (sampler por gradiente)
    "test_mala_mc_gradient_unbiased_MH_corrects",         # MALA vs ULA, gradiente ruidoso
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        base = item.originalname or item.name.split("[")[0]
        if base in _SLOW:
            item.add_marker(pytest.mark.slow)
