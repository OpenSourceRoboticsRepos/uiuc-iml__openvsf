# CLAUDE.md

OpenVSF: volumetric stiffness fields (VSF), a model of heterogeneous deformable objects made of independent
Hookean springs. `PointVSF` stores a stiffness per particle; `NeuralVSF` is a network K(p) fitted per object.
Code behind "Estimating High-Resolution Neural Stiffness Fields using Visuotactile Sensors" (ICRA 2025).

## Architecture
- `vsf/core`: `PointVSF`, `NeuralVSF`, factories (from geometry or RGB-D).
- `vsf/sim`: `klamptWorldWrapper` (bodies, SDFs, point clouds), `QuasistaticVSFSimulator`,
  `point_vsf_body.py` (stick/slip contact), `neural_vsf_body.py` (integral along vertex paths).
- `vsf/sensor`: joint torque, force/torque, Punyo pressure, Punyo dense force (3 values per mesh vertex).
- `vsf/estimator`: point VSF by quadratic programme, SGD, diagonal or dense EKF; neural VSF by Adam.
- `scripts/`: `make_vsf.py`, `point_vsf_estimate.py`, `neural_vsf_estimate.py`, `sim_vsf.py`, `vis_vsf.py`.
- `tests/test_*.py`: unit tests (pytest). `tests/test.py` needs the demo dataset (Box, browser download).

## Docker (replication, CPU, headless, no training)
    docker build -t osrr/uiuc-iml__openvsf:demo .
    docker run --rm --init --network none --cpus=2 --memory=6g osrr/uiuc-iml__openvsf:demo
`docker/demo/run_demo.py` runs A (upstream tests), B (`forward.py`: point observation model, Jacobian, joint
torques), C (continuous model with a prescribed K(p)), E (`scripts_check.py`) and D (`estimate.py`: QP and EKF on
synthetic presses). It prints `[demo] RESULT: PASS|FAIL`; FAIL is the expected result, see the replication log.
Set `OUT_DIR` to a mounted folder to keep `raw.npz`, `results.json` and the logs of the scripts.

## Pitfalls
- klampt 0.10 needs numpy 2, so open3d must be 0.19 or newer.
- Rest points must be float64: with float32 the dense-force sensor stops with a dtype error.
- Contact detection of the point VSF uses the initial mesh of a deformable body, not its updated vertices.
