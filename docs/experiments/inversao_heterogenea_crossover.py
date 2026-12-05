"""Curva std_MC/std_gold vs N_paths para a inversao de meio heterogeneo (Marco 1).
Espelha o achado do I1 (crossover ~N=100-150) no operador div(K grad u). Persiste
o resultado; a figura le do json. Nucleo intocado."""
import json
import sys
import numpy as np
from geowalk.sphere import StratifiedBall
from geowalk.variable_coeff import solve_point_variable_coeff
from geowalk.inference import metropolis, posterior_grid_1d

SENSORS = np.array([[0.3, 0.0, 0.0], [-0.2, 0.1, 0.0], [0.0, 0.0, 0.25]])
A_TRUE, SIGMA_OBS, PRIOR_STD = 0.4, 0.02, 1.0


def forward_closed(a1, x): return float(np.exp(-2.0 * a1 * x[0]))

def synth(rng):
    clean = np.array([forward_closed(A_TRUE, s) for s in SENSORS])
    return clean + SIGMA_OBS * rng.standard_normal(clean.size)

def lp_closed(obs):
    def lp(t):
        a1 = float(np.atleast_1d(t)[0])
        m = np.array([forward_closed(a1, s) for s in SENSORS])
        return -0.5*np.sum((obs-m)**2)/SIGMA_OBS**2 - 0.5*(a1/PRIOR_STD)**2
    return lp

def lp_mc(obs, rng, n_paths):
    def lp(t):
        a1 = float(np.atleast_1d(t)[0]); a = np.array([a1,0.,0.])
        dom = StratifiedBall(a); V = lambda x: float(a@a)
        m = np.array([solve_point_variable_coeff(s, dom, rng, K=dom.K,
                      potential=V, n_paths=n_paths, eps=1e-3, r_cap=0.1,
                      max_steps=4000).estimate for s in SENSORS])
        return -0.5*np.sum((obs-m)**2)/SIGMA_OBS**2 - 0.5*(a1/PRIOR_STD)**2
    return lp

def main():
    # Custo MEDIDO (controlador): metropolis por passo re-solve o forward MC 3x.
    # Sweep GROSSO e barato (~30 min) -- basta para a TENDÊNCIA (std_ratio cai com
    # n_paths). A versão [50..800]x5 sementesx3000 passos foi estimada em horas.
    grid = np.linspace(-0.5, 1.3, 1801)
    rows = []
    for n_paths in [50, 150, 400]:
        ratios, errs = [], []
        for seed in range(3):
            rng = np.random.default_rng(1000 + seed)
            obs = synth(rng)
            _, std_gold, _ = posterior_grid_1d(lp_closed(obs), grid)
            ch, _ = metropolis(lp_mc(obs, rng, n_paths), 0.0, 400, 0.06, rng)
            b = ch[80:]
            ratios.append(float(b.std())/std_gold)
            errs.append(abs(float(b.mean()) - A_TRUE))
            print(f"n_paths={n_paths} seed={seed} ratio={ratios[-1]:.2f}",
                  file=sys.stderr, flush=True)
        rows.append({"n_paths": n_paths, "std_ratio": float(np.mean(ratios)),
                     "mean_err": float(np.mean(errs)), "seeds": 3})
    with open("docs/experiments/inversao_heterogenea_crossover.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("wrote docs/experiments/inversao_heterogenea_crossover.json", file=sys.stderr)

if __name__ == "__main__":
    main()
