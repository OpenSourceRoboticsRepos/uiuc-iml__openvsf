"""Part D: point VSF estimation (released QP and diagonal EKF) on synthetic presses."""
import time

import numpy as np
import torch
from scipy.stats import rankdata
from vsf.dataset.constructors import DatasetConfig
from vsf.estimator.point_vsf_estimator import PointVSFEstimator, PointVSFEstimatorConfig
from vsf.prior.prior_factory import GaussianVSFPriorFactory
from vsf.sim.sim_state_cache import SimStateCache

import common as C

THIN = 4                                    # contact simulated every 1 mm, one frame in 4 observed
GRID = [(x, y) for x in np.linspace(-0.04, 0.04, 5) for y in np.linspace(-0.04, 0.04, 5)]


def build_cache(sim, spots, name, dim):
    """Contact states of the estimator's own simulator; the observations are filled in later."""
    cache = SimStateCache(sim)
    meta = DatasetConfig(control_keys={"punyo": "pose"}, sensor_keys={name: "obs"})
    for x, y in spots:
        cache.generate_append([{"pose": T, "obs": np.zeros(dim)} for T in C.press(x, y)], meta)
        seq = cache.sequences[-1][::-1][::THIN][::-1]
        for st in seq:
            st["sensors"][name].pop("jacobian")
        cache.sequences[-1] = seq
    return cache


def observe(K, spots, pressure=False):
    """Synthetic truth: the released simulator with the true stiffness."""
    sim = C.make_sim(C.make_vsf(K), pressure=pressure)
    out = []
    for x, y in spots:
        sim.reset()
        seq = []
        for T in C.press(x, y):
            sim.step({"punyo": T}, 0.1)
            seq.append(sim.measurements()[sim.sensors[0].name].numpy().copy().reshape(-1))
        out.append(np.array(seq[::-1][::THIN][::-1]))
    return np.array(out)


def fill(cache, name, obs):
    for seq, o in zip(cache.sequences, obs):
        for st, m in zip(seq, o):
            st["sensors"][name]["observation"] = torch.tensor(m, dtype=torch.double)


def estimate(optimizer, sim, vsf, cache, name):
    vsf.stiffness = torch.zeros(vsf.num_points, dtype=torch.double)
    vsf.features = {}
    cfg = PointVSFEstimatorConfig(optimizer=optimizer, num_replay_update=20,
                                  max_buffer_length=100000 if optimizer == "quad_prog" else 2000)
    est = PointVSFEstimator(cfg, GaussianVSFPriorFactory(0.0, 100.0))
    if optimizer == "quad_prog":
        est.batch_estimate_sim_dataset(sim, vsf, cache)
    else:                                   # online, as scripts/point_vsf_estimate.py
        est.online_init(sim, vsf)
        for seq in cache.sequences:
            est.online_reset(sim)
            for st in seq:
                sim.load_state_dict(st)
                est.online_update(sim, 0.1, {name: st["sensors"][name]["observation"].numpy()})
        est.online_finalize(vsf)
    return est, vsf.stiffness.numpy().copy(), vsf.features["N_obs"].numpy().copy()


def predict(est, cache, K, name):
    pred = []
    for seq in est.linearize_dataset(cache, flatten=False):
        pred.append([np.zeros(len(f[name][1])) if f[name][0] is None
                     else f[name][0].predict(torch.tensor(K, dtype=torch.double)).numpy() for f in seq])
    return np.array(pred)


def auc(score, label):
    r = rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run(res, raw):
    rest = C.make_vsf().rest_points.numpy()
    held = [tuple(p) for p in np.random.default_rng(7).uniform(-0.035, 0.035, (6, 2))]
    name = "punyo_force"
    vsf = C.make_vsf(dtype=torch.double)
    sim = C.make_sim(vsf)
    dim = 3 * len(sim.sensors[0].vertices)
    train, test = build_cache(sim, GRID, name, dim), build_cache(sim, held, name, dim)
    pv = C.make_vsf(dtype=torch.double)
    psim = C.make_sim(pv, pressure=True)
    ptrain = build_cache(psim, GRID, "punyo_pressure", 1)
    raw.update(D_rest=rest, D_grid=np.array(GRID), D_held=np.array(held))
    rows, ok = [], True
    for seed in range(3):
        K, inside, _ = C.true_stiffness(rest, np.random.default_rng(seed))
        Y, Yh = observe(K, GRID), observe(K, held)
        P = observe(K, GRID, pressure=True)
        raw.update({f"D_s{seed}_K": K, f"D_s{seed}_inside": inside, f"D_s{seed}_Y": Y, f"D_s{seed}_Yheld": Yh})
        for level in (0.0, 0.05, 0.20):
            rng = np.random.default_rng(1000 * seed + int(level * 100))
            sig = level * np.sqrt((Y[Y != 0] ** 2).mean())
            fill(train, name, Y + sig * rng.standard_normal(Y.shape))
            fill(test, name, Yh)
            jobs = [("quad_prog", sim, vsf, train, name), ("diag_ekf", sim, vsf, train, name)]
            if level == 0.05:
                psig = level * np.sqrt((P[P != 0] ** 2).mean())
                fill(ptrain, "punyo_pressure", P + psig * rng.standard_normal(P.shape))
                jobs.append(("quad_prog", psim, pv, ptrain, "punyo_pressure"))
            for opt, s, v, cache, sname in jobs:
                np.random.seed(seed)
                t0 = time.time()
                est, Kh, nobs = estimate(opt, s, v, cache, sname)
                dt = time.time() - t0
                t = nobs > 0
                if sname != name:
                    est, _, _ = estimate_view(sim, vsf)
                ph = predict(est, test, Kh, name)
                r = dict(method=opt + ("" if sname == name else "_pressure_only"), seed=seed, noise=level,
                         touched=int(t.sum()), inclusion_touched=int((t & inside).sum()),
                         med_stiff=float(np.median(Kh[t & inside])), med_soft=float(np.median(Kh[t & ~inside])),
                         auc=auc(Kh[t], inside[t]),
                         K_rel_err=float(np.linalg.norm(Kh[t] - K[t]) / np.linalg.norm(K[t])),
                         held_out=float(np.linalg.norm(ph - Yh) / np.linalg.norm(Yh)),
                         untouched_max_dev=float(np.abs(Kh[~t]).max()), seconds=round(dt, 1))
                r["ratio"] = r["med_stiff"] / max(r["med_soft"], 1e-9)
                if level <= 0.05 and sname == name:
                    r["pass"] = bool(r["ratio"] >= 3 and r["auc"] >= 0.9 and r["held_out"] <= 0.25
                                     and r["untouched_max_dev"] == 0)
                    ok &= r["pass"]
                rows.append(r)
                raw[f"D_{r['method']}_s{seed}_n{int(level * 100)}_Kest"] = Kh
                raw[f"D_{r['method']}_s{seed}_n{int(level * 100)}_Nobs"] = nobs
                print("[D]", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
    res["D"] = rows
    return {"D": bool(ok)}


def estimate_view(sim, vsf):
    """Estimator object used only to linearise the dense-force observations."""
    est = PointVSFEstimator(PointVSFEstimatorConfig(), GaussianVSFPriorFactory(0.0, 100.0))
    est.vsf, est.vsf_sim = vsf, sim
    return est, None, None
