"""Part E: the repository's command-line scripts on a small synthetic dataset."""
import os
import subprocess  # nosec B404
import sys

import dacite
import numpy as np
import trimesh
import yaml

from vsf.dataset.constructors import DatasetConfig, dataset_from_config
from vsf.estimator.point_vsf_estimator import PointVSFEstimator, PointVSFEstimatorConfig
from vsf.prior.prior_factory import GaussianVSFPriorFactory
from vsf.sensor.constructors import SensorConfig
from vsf.sim.constructors import SimulatorConfig, WorldConfig, WorldObjectConfig, simulator_from_config

import common as C


def script(args, log):
    r = subprocess.run([sys.executable] + args, cwd=C.ROOT + "/scripts", text=True, timeout=900,  # nosec B603
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    with open(log, "w", encoding="utf-8") as fh:
        fh.write(r.stdout)
    last = [ln for ln in r.stdout.strip().splitlines() if ln.strip()][-1:]
    return r.returncode, last[0][:160] if last else ""


def run(res, out):
    d = os.path.join(out, "scripts")
    os.makedirs(d, exist_ok=True)
    slab = trimesh.creation.box(bounds=C.SLAB)
    slab.export(d + "/slab.obj")
    for tag, feats in (("height_feature", {"features": ["height"]}), ("plain", {})):
        with open(d + "/factory.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(dict(voxel_size=C.VOXEL, **feats), fh)
        rc, last = script(["make_vsf.py", "--factory", d + "/factory.yaml", "--file", d + "/slab.obj",
                           "--out", d + "/vsf_empty.npz"], f"{d}/make_vsf_{tag}.log")
        res["E_make_vsf_" + tag] = [rc, last]
    made = rc == 0 and os.path.exists(d + "/vsf_empty.npz")
    empty = d + "/vsf_empty.npz"
    if not made:
        empty = d + "/vsf_empty_api.npz"
        C.make_vsf().save(empty)
    from vsf.constructors import vsf_from_file
    vsf = vsf_from_file(empty)
    pts = vsf.rest_points.numpy()
    res["E_points"] = len(pts)

    K, _, _ = C.true_stiffness(pts, np.random.default_rng(0))
    vsf.stiffness = vsf.stiffness * 0 + vsf.stiffness.new_tensor(K)
    sim = C.make_sim(vsf)
    for n, (x, y) in enumerate([(-0.02, -0.02), (0.02, -0.02), (-0.02, 0.02), (0.02, 0.02)]):
        sim.reset()
        poses = C.press(x, y)
        f = []
        for T in poses:
            sim.step({"punyo": T}, 0.1)
            f.append(sim.measurements()["punyo_force"].numpy().reshape(-1))
        os.makedirs(f"{d}/data/seq_{n}", exist_ok=True)
        np.save(f"{d}/data/seq_{n}/pose.npy", np.array(poses))
        np.save(f"{d}/data/seq_{n}/punyo_force.npy", np.array(f))

    cfg = {
        "world": {"punyo": {"type": "rigid", "file_name": C.MESH}},
        "simulator": {"type": "quasistatic", "deformables": {"vsf": {
            "model": {"type": "point", "path": empty},
            "config": {"friction_mu": 0.5, "sim_slide": False, "slide_step": 0.0001,
                       "geometry_padding1": 0.001, "geometry_padding2": 0.001}}}},
        "sensors": {"punyo_force": {"type": "PunyoDenseForceSensor", "attachment_name": "punyo"}},
        "dataset": {"keys": {"pose": [[4, 4], "float"], "punyo_force": 3 * 390},
                    "control_keys": {"punyo": "pose"}, "sensor_keys": {"punyo_force": "punyo_force"}},
        "prior": {"type": "gaussian", "mu": 0.0, "var": 100.0}}
    qp = dict(cfg, estimator={"optimizer": "quad_prog", "max_buffer_length": 100000})
    ekf = dict(cfg, estimator={"optimizer": "diag_ekf", "num_replay_update": 20, "max_buffer_length": 2000})
    tare = dict(ekf, calibrators={"punyo_force": {"type": "tare", "num_samples": 2}})
    for name, c, extra in (("qp", qp, ["--batch"]), ("ekf_no_calibrator", ekf, []), ("ekf_tare", tare, [])):
        with open(f"{d}/{name}.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(c, fh)
        rc, last = script(["point_vsf_estimate.py", "--config", f"{d}/{name}.yaml", "--data_dir", d + "/data",
                           "--out", f"{d}/out_{name}", "--seed", "0"] + extra, f"{d}/{name}.log")
        res["E_" + name] = [rc, last]

    # the same QP through the library
    strict = dacite.Config(strict=True)
    sim = simulator_from_config(
        dacite.from_dict(SimulatorConfig, cfg["simulator"], strict),
        WorldConfig({"punyo": dacite.from_dict(WorldObjectConfig, cfg["world"]["punyo"], strict)}),
        {"punyo_force": SensorConfig(type="PunyoDenseForceSensor", name="punyo_force", attachment_name="punyo")})
    meta = DatasetConfig(path=d + "/data", keys=cfg["dataset"]["keys"], control_keys={"punyo": "pose"},
                         sensor_keys={"punyo_force": "punyo_force"})
    v = sim.vsf_objects["vsf"].vsf_model
    PointVSFEstimator(PointVSFEstimatorConfig(**qp["estimator"]), GaussianVSFPriorFactory(0.0, 100.0)).batch_estimate(
        sim, v, dataset_from_config(meta), meta)
    diff = None
    if res["E_qp"][0] == 0:
        a, b = vsf_from_file(d + "/out_qp/vsf.npz").stiffness.numpy(), v.stiffness.numpy()
        diff = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    res["E_qp_script_vs_library_rel"] = diff
    return {"E": bool(made and res["E_qp"][0] == 0 and res["E_ekf_tare"][0] == 0 and diff is not None and diff < 1e-3)}
