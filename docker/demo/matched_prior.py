"""Diagnostic, not part of the pass criterion: part D with the prior scaled to the sensor noise.

The library assumes unit measurement variance (1 N^2 per force component). With the prior variance of
configs/point_vsf.yaml (100) the prior then outweighs forces of a few hundredths of a newton. A Gaussian
estimate depends only on prior variance / noise variance, so 100 / sigma^2 gives the prior N(0, 10 N/m)
its intended weight for the noise sigma that was really added.
    docker run --rm --init osrr/uiuc-iml__openvsf:demo python docker/demo/matched_prior.py
"""
import json
import os
import tempfile

import numpy as np
from vsf.estimator.point_vsf_estimator import PointVSFEstimator, PointVSFEstimatorConfig
from vsf.prior.prior_factory import GaussianVSFPriorFactory

import common as C
import estimate as E


def main():
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp()
    name, rows, raw = "punyo_force", [], {}
    rest = C.make_vsf().rest_points.numpy()
    held = [tuple(p) for p in np.random.default_rng(7).uniform(-0.035, 0.035, (6, 2))]
    vsf = C.make_vsf()
    sim = C.make_sim(vsf)
    dim = 3 * len(sim.sensors[0].vertices)
    train, test = E.build_cache(sim, E.GRID, name, dim), E.build_cache(sim, held, name, dim)
    for seed in range(3):
        K, inside, _ = C.true_stiffness(rest, np.random.default_rng(seed))
        Y, Yh = E.observe(K, E.GRID), E.observe(K, held)
        E.fill(test, name, Yh)
        for level in (0.05, 0.20):
            rng = np.random.default_rng(1000 * seed + int(level * 100))
            sig = level * np.sqrt((Y[Y != 0] ** 2).mean())
            E.fill(train, name, Y + sig * rng.standard_normal(Y.shape))
            vsf.stiffness, vsf.features = C.make_vsf().stiffness, {}
            est = PointVSFEstimator(PointVSFEstimatorConfig(optimizer="quad_prog", max_buffer_length=100000),
                                    GaussianVSFPriorFactory(0.0, 100.0 / sig ** 2))
            est.batch_estimate_sim_dataset(sim, vsf, train)
            Kh, t = vsf.stiffness.numpy().copy(), vsf.features["N_obs"].numpy() > 0
            ph = E.predict(est, test, Kh, name)
            soft = float(np.median(Kh[t & ~inside]))
            r = dict(seed=seed, noise=level, sigma_N=float(sig), med_stiff=float(np.median(Kh[t & inside])),
                     med_soft=soft, auc=E.auc(Kh[t], inside[t]),
                     K_rel_err=float(np.linalg.norm(Kh[t] - K[t]) / np.linalg.norm(K[t])),
                     held_out=float(np.linalg.norm(ph - Yh) / np.linalg.norm(Yh)))
            rows.append(r)
            raw[f"s{seed}_n{int(level * 100)}_Kest"] = Kh
            print("[matched]", {k: round(v, 4) for k, v in r.items()}, flush=True)
    np.savez_compressed(out + "/matched_raw.npz", **raw)
    with open(out + "/matched.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
