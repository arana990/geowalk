# geowalk

Stochastic trajectory methods for boundary value problems in the geosciences.

`geowalk` solves elliptic boundary value problems **pointwise**, as expectations over
Brownian trajectories (Feynman–Kac): no mesh, cost paid only for the points asked
for, trivially parallel, and with a native Monte Carlo error bar. It is pure Python
over NumPy and knows nothing about geodesy — the geodetic layer lives in the client
code that uses it.

> **If a paper sent you here:** this is the numerical core of a manuscript on the
> stochastic solution of the geodetic boundary value problem (submitted to the
> *Journal of Geodesy*). The deposited code is identical to tag `v0.8.0` of the
> authors' development repository, which is the version the manuscript's computations
> pin. Licence MIT (`LICENSE`); how to cite: `CITATION.cff`.

## Install

Python ≥ 3.11. The only run-time dependency is NumPy.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"      # dev extra = pytest + pytest-xdist
```

## Minimal example: Dirichlet problem in the unit ball

`u = xy` is harmonic; with the boundary datum `g = xy` on the unit sphere, walk on
spheres must recover `u(x0) = x0·y0`.

```python
import numpy as np
from geowalk import solve_point
from geowalk.sphere import UnitBall

x0 = np.array([0.3, 0.2, 0.1])
r = solve_point(x0, UnitBall(), np.random.default_rng(1), n_paths=20_000)
print(r)                    # WoSResult(estimate=0.059090, std_error=1.86e-03, n_paths=20000)
print(UnitBall.exact(x0))   # 0.06
```

Every random draw goes through an explicit `numpy.random.Generator`: the same seed
gives the same result, bit for bit.

## Read this before reporting a number

- **The error bar is Monte Carlo noise, not total uncertainty.** It measures the
  spread between trajectories; a bias common to all of them is invisible in it.
- **The strip engine (`reflected.py`, `oblique.py`) is biased by construction.** It
  approximates boundary local time by occupation of a strip of width ε, and the bias
  depends on the ratio `dx/ε`, not on the absolute scales, changing sign along it
  (about +20 % / −10 % / −15 % at ratios 1.0 / 0.5 / 0.25). The default
  `eps = dx / RHO_CAL` with `RHO_CAL = 0.62` brings it to about 0.5 %; refining `dx`
  alone does **not** reduce it. For normal reflection prefer the exact engine
  (`wos_stars.py`).
- **General oblique reflection has no convergent single-walk exact estimator** (the
  total variation of the tangential dipole diverges); for oblique angles of order one
  only the calibrated strip engine exists.

## Modules

| module | what it does |
|---|---|
| `wos.py` | walk on spheres for the interior Dirichlet–Laplace problem |
| `reflected.py` | reflected Brownian motion with boundary local time, for the coercive Robin problem `∂u/∂n + c·u = f` (strip engine, calibrated) |
| `wos_stars.py` | exact Robin engine for normal reflection on the ball (walk on stars, after Sawhney et al. 2023 and Miller et al. 2024), with an optional screening term |
| `oblique.py` | oblique reflection, strip engine |
| `oblique_branched.py` | branched oblique estimator — a feasibility study with a delimited negative result |
| `exterior.py` | exterior problems through the Kelvin transform (sphere, and star-shaped graph domains) |
| `graph_sphere.py`, `ellipsoid_graph.py` | non-spherical boundaries as a radial graph over a sphere; oblate spheroid |
| `wos_stars_graph.py`, `ray_graph.py` | exact Robin on star-shaped graph domains (inscribed-ball mean value + exact boundary reflection); ray–graph intersection |
| `sphere.py` | ball domains carrying closed-form solutions, used as truths by the tests |
| `harmonics.py` | synthesis of exterior spherical harmonics (a closed-form truth generator) |
| `solver.py` | the common `PVCSolver` interface and `validate_against_truth` |
| `screened.py`, `helmholtz.py` | `Δu = V·u + f` with real and complex `V` (survival weights; control variates) |
| `variable_coeff.py` | `∇·(K∇u) = 0` for smooth `K`, by the Liouville map to the screened problem |
| `coupled.py` | covariance between estimators by common random numbers |
| `observables.py`, `sensitivities.py` | occupation times; spatial gradient (Bismut–Elworthy–Li) and parameter sensitivities |
| `adjoint.py` | stationary adjoint (influence function) |
| `inference.py` | Metropolis, MALA and pseudo-marginal samplers for inverse problems |

The modules from `screened.py` down are experimental and outside the scope of the
manuscript; each states its own limitations in its docstring.

Code comments and many docstrings are in **Portuguese** (the language of the
development team); identifiers, public signatures and this README are in English.

## Tests

The test suite is the gate of this library: every engine is checked against
closed-form solutions (`u = xy` and `u = xyz` in the ball, the Zhou–Cai Robin datum,
exterior monopole and dipole, an oblate spheroid with a dipole truth), over several
random seeds, with tolerances wide enough for bias plus noise and narrow enough to
catch a sign flip or a factor of two.

```bash
.venv/bin/python -m pytest -m "not slow"   # development loop, about half a minute
.venv/bin/python -m pytest                 # full suite, about 20 minutes on a laptop
```

Tests run in parallel (`pytest-xdist`, `-n auto`); use `-n0` for a serial run. Two
tests import a closed-form helper from `docs/experiments/robin_blindado_sonda.py`,
which is why that file is part of the deposit.

## Licence

MIT — see `LICENSE`.
