import numpy as np
from geowalk.exterior import KelvinNormalNeumannExact, _ObliqueNeumannInterior


def _dipole_delta_g_on_sphere(d, R):
    """delta_g = -dT/dn na esfera |p|=R para T=(x.d)/|x|^3, n=p_hat (theta=0).
    grad T = d/r^3 - 3(p.d)p/r^5; em |p|=R, dT/dn = grad.p_hat."""
    d = np.asarray(d, float)
    def datum(p):
        p = np.asarray(p, float)
        r = np.linalg.norm(p, axis=-1, keepdims=True)
        pd = np.sum(p * d, axis=-1, keepdims=True)
        grad = d / r**3 - 3.0 * pd * p / r**5
        p_hat = p / r
        dTdn = np.sum(grad * p_hat, axis=-1)
        return -dTdn
    return datum


def test_kelvin_exato_recupera_dipolo_theta0():
    R = 1.0
    d = np.array([1.0, 0.0, 0.0])
    x0 = np.array([1.7, 0.3, -0.2])          # exterior, |x0|>R
    truth = float(x0 @ d / np.linalg.norm(x0) ** 3)
    datum = _dipole_delta_g_on_sphere(d, R)
    interior = _ObliqueNeumannInterior(theta=0.0, radius=R, datum=datum)
    solver = KelvinNormalNeumannExact(interior, radius=R)
    rng = np.random.default_rng(20260710)
    res = solver.solve(x0, rng, n_paths=40000, eps=1e-3, max_steps=20000)
    rel = abs(res.estimate - truth) / abs(truth)
    assert rel < 0.05, f"rel={rel:.4f} est={res.estimate:.5f} truth={truth:.5f}"


def test_adaptador_pvcsolver_exato_valida_dipolo():
    from geowalk.solver import KelvinExteriorNeumannExact, validate_against_truth
    R = 1.0
    d = np.array([1.0, 0.0, 0.0])
    pts = np.array([[1.7, 0.3, -0.2], [2.0, 0.0, 0.0]])
    truths = np.array([float(p @ d / np.linalg.norm(p) ** 3) for p in pts])
    datum = _dipole_delta_g_on_sphere(d, R)
    interior = _ObliqueNeumannInterior(theta=0.0, radius=R, datum=datum)
    solver = KelvinExteriorNeumannExact(interior, radius=R, n_paths=40000, eps=1e-3)
    rng = np.random.default_rng(20260710)
    out = validate_against_truth(solver, pts, truths, rng, k=4.0)
    assert out["estimate"].values.shape == (2,)
    rel = abs(out["bias"]) / abs(truths.mean())
    assert rel < 0.08, f"bias rel={rel:.4f}"
