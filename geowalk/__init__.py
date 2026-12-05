"""geowalk -- métodos estocásticos de trajetória para problemas de valor de contorno.

Núcleo extraído do mapgravy (v0.1, 2026 T3). Python puro + numpy: não conhece
geodésia, não conhece Django. O mapgravy passa a ser cliente deste pacote.

Estado dos módulos do programa (ver programa_metodos_estocasticos_trajetoria.md):

  M0  base (WoS, RBM, Robin, Kelvin)         -> este pacote; + motor ESTRELADO/domínio-grafo (wos_stars_graph.py, v0.6)
  M1  killing volumétrico Δu=Vu+f            -> real: screened.py | complexo: helmholtz.py (Helmholtz/MT, v0.3; ressalva de variância na ressonância)
  M2  deriva log / coeficiente variável      -> parcial (variable_coeff.py: Liouville→M1, K suave/C²/V≥0; descontínuo+Péclet alto=futuro)
  M3a dupla aleatorização                    -> AUSENTE
  M3b covariância entre funcionais           -> parcial (coupled.py: Cov entre estimadores por CRN; leitura A, campo determinístico)
  M4  sensibilidades (ocupação, BEL)         -> parcial (observables.py: ocupação; sensitivities.py: gradiente BEL; ∂θ/Malliavin=v0.7)
  M5  Robin/reflexão parcial                 -> parcial (oblíquo só no motor de tira)
  M6  adjunto/reverso                        -> parcial (adjoint.py: estacionário, v=0 delega a screened + v const advectivo; transiente=futuro)
  M7  geradores não gaussianos               -> AUSENTE
  I1  inferência (pseudo-marginal MCMC)       -> lite (inference.py: RW Metropolis; I1-lite MEDE o viés MC-em-MCMC, não o cura)

Aviso de acurácia herdado do mapgravy: o estimador de tira (`reflected`) é
enviesado; seu viés depende da RAZÃO dx/eps, não das escalas absolutas, e é
corrigido por calibração (`RHO_CAL`). Não reporte acurácia de poucos
por cento vinda dele -- use o motor exato (`wos_stars`) quando a fronteira for
de reflexão normal.
"""

from geowalk.wos import WoSResult, solve_point
from geowalk.reflected import RHO_CAL, ReflectedResult, solve_point_robin
from geowalk.wos_stars import WoStarsResult, solve_point_robin_exact
from geowalk.wos_stars_graph import (solve_point_robin_inscribed,
                                     solve_point_robin_inscribed_batched)
from geowalk.ray_graph import ray_graph_t, ray_graph_t_batch
from geowalk.screened import ScreenedResult, solve_point_screened
from geowalk.helmholtz import (
    HelmholtzResult,
    solve_point_helmholtz,
    solve_point_helmholtz_cv,
)
from geowalk.observables import (
    ObservableResult,
    occupation_volumetric,
    local_time_boundary,
    region_indicator,
)
from geowalk.sensitivities import (
    GradientResult, solve_gradient,
    ParamSensitivityResult, solve_parameter_sensitivity_V0,
)
from geowalk.variable_coeff import solve_point_variable_coeff
from geowalk.adjoint import InfluenceResult, solve_point_adjoint
from geowalk.coupled import CovarianceResult, solve_covariance, cov_bootstrap
from geowalk.inference import (
    metropolis, posterior_grid_1d,
    metropolis_sign_corrected, sign_weighted_mean,
    mala,
)
from geowalk.exterior import (KelvinNormalNeumannExact,
                              KelvinNormalNeumannExactGraph,
                              exterior_neumann_normal)
from geowalk.solver import (Estimate, PVCSolver, KelvinExteriorNeumannExactGraph,
                            validate_against_truth)
from geowalk import harmonics

# Marcos (tags git): v0.2 (M1-real+M4-ocupação), v0.3 (M1-complexo+VR),
# v0.4 (M2/M3b/M6/M4-grad), v0.5 (camada I1 de inferência + M4-∂θ + MALA),
# v0.6 (motor estrelado / domínio-grafo). v0.7 = reconciliação das duas linhas.
__version__ = "0.8.0"

__all__ = [
    "WoSResult",
    "solve_point",
    "RHO_CAL",
    "ReflectedResult",
    "solve_point_robin",
    "WoStarsResult",
    "solve_point_robin_exact",
    "solve_point_robin_inscribed",
    "solve_point_robin_inscribed_batched",
    "ray_graph_t",
    "ray_graph_t_batch",
    "ScreenedResult",
    "solve_point_screened",
    "HelmholtzResult",
    "solve_point_helmholtz",
    "solve_point_helmholtz_cv",
    "ObservableResult",
    "occupation_volumetric",
    "local_time_boundary",
    "region_indicator",
    "GradientResult",
    "solve_gradient",
    "ParamSensitivityResult",
    "solve_parameter_sensitivity_V0",
    "solve_point_variable_coeff",
    "InfluenceResult",
    "solve_point_adjoint",
    "CovarianceResult",
    "solve_covariance",
    "cov_bootstrap",
    "metropolis",
    "posterior_grid_1d",
    "metropolis_sign_corrected",
    "sign_weighted_mean",
    "mala",
    "KelvinNormalNeumannExact",
    "KelvinNormalNeumannExactGraph",
    "exterior_neumann_normal",
    "Estimate",
    "PVCSolver",
    "KelvinExteriorNeumannExactGraph",
    "validate_against_truth",
    "harmonics",
    "__version__",
]
