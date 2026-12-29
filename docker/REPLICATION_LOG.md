---
venue: ICRA
year: 2025
repo: uiuc-iml__openvsf
url: https://github.com/uiuc-iml/openvsf
commit: 29d70e9
paper: Estimating High-Resolution Neural Stiffness Fields using Visuotactile Sensors
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/demo/
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: synthetic (the authors' datasets are on Box, browser download only)
demo: "Upstream tests, point and continuous observation models against own computations, point VSF estimation (QP, diagonal EKF) on synthetic presses of the Punyo mesh, command-line scripts; no training"
run_command: "docker build -t osrr/uiuc-iml__openvsf:demo . && docker run --rm --init --network none --cpus=2 --memory=6g osrr/uiuc-iml__openvsf:demo"
result: partial
result_detail: "Demo prints FAIL: continuous model (0.9 % error) and scripts pass; 2 of 43 upstream tests, two strict point-model limits and point estimation with the default prior fail (held-out force error 0.84 QP, 0.46-0.48 EKF); QP with a prior matched to the noise gives 0.004-0.019. Neural VSF not fitted, no paper number reproduced"
fixes: "numpy 2.1.3 and open3d 0.19.0 because klampt 0.10 needs numpy 2; torch installed after the PyPI packages; float64 rest points"
image_size: 3.39 GB
build_minutes: 3
work_minutes: 55
date: "2026-12-29"
---

## Summary
The paper's main contribution, the neural VSF, is a network fitted per object. Training is outside the scope of these replications, so **the claim that it has fewer artefacts than the point VSF was not tested**, nor Table I (rope), Fig. 4 (shoes), Figs. 5-7 (blind localisation) or the run times. What ran is the authors' code for the observation models and the point VSF, on synthetic data. The fixed criterion **fails** in three of five parts. The forward models are essentially right; the point estimator works only when the prior is scaled to the sensor noise.

## Repository
`vsf/` (point and neural VSF, Klampt-based quasistatic simulator, sensors, estimators), scripts, notebooks, 43 unit tests, meshes and URDF. No data. The paper was read from the authors' lab site (motion.cs.illinois.edu, linked from the project page).

## Steps
1. Criterion written before the first run (`criterion.txt`, unchanged): A upstream tests; B point model (eq. 3); C continuous model (eq. 4-5) with a prescribed K(p); D point estimation; E scripts.
2. Build: `klampt 0.10.0 depends on numpy>=2.0.0` ruled out numpy 1.26, so numpy 2.1.3 and open3d 0.19.0.
3. Three runs. Run 1 pressed the Punyo mesh with its dome tilted by 20 degrees (my error) and stopped in D on a dtype mismatch in my script. I corrected the pose. In run 1, B1 was 0.08 % (within its limit) and C 1.9 %; the final pose gives 0.66 % and 0.9 %. Run 2 stopped in D because float32 rest points break the dense-force sensor. Run 3 is the result.
4. In E, `make_vsf.py` fails with the documented `height` feature and the online script fails without a calibrator. I counted E on the variants that finish; read strictly, E would also fail.
5. After seeing D fail, I added `matched_prior.py` as a diagnostic. It does not count towards the verdict.

## Result
| Part | Check | Result | Limit | |
| --- | --- | --- | --- | --- |
| A | Upstream tests | 41 passed, 2 failed | all | FAIL |
| B1 | Force per vertex vs own springs + barycentrics | 0.66 % of max; total force exact | 0.1 % | FAIL |
| B2 | Contact anchors fixed to the sensor | 1.7 mm; 2 of 185 points re-anchored | 0.01 mm | FAIL |
| B3 | df/dK vs finite differences of new simulations | 4e-15 | 1e-3 | pass |
| B7 | Kinova joint torques vs own numerical J^T f | 4e-11 | 1e-3 | pass |
| C | Continuous model vs quadrature of eq. 4 | 0.9 % after a constant factor of 998 | 2 % | pass |
| D | Point VSF, QP and EKF, noise 0 and 5 %, 3 seeds | see below | | FAIL |
| E | Scripts; QP script vs library call | finish; identical stiffness | 1e-3 | pass (step 4) |

B1: contacts lie up to 1.6 mm off the mesh (1 cm distance grid), so the closest triangle can be ambiguous; that this explains the 0.66 % is likely, not confirmed. B2: the two points are probably released and caught again within one step, which the contact rule allows.

D: 12 x 12 x 4 cm slab, 5 N/m per point, inclusion of 50 N/m under an 8 mm cover, 25 presses, 6 held-out presses. Ranges over 3 seeds:

| Estimator, prior variance | Noise | K inclusion (true 50) | K soft (true 5) | AUC (>= 0.90) | Held-out force error (<= 0.25) |
| --- | --- | --- | --- | --- | --- |
| QP, 100 (repo config) | 0, 5 % | 0.98-1.04 | 0.25 | 0.73-0.74 | 0.84 |
| Diagonal EKF, 100 (repo config) | 0, 5 % | 3.6-4.0 | 1.2 | 0.69-0.70 | 0.46-0.48 |
| QP, pressure only, 100 | 5 % | 15-43 | 0.0 | 0.66-0.88 | 1.08-1.56 |
| QP, 100/sigma^2 (diagnostic) | 5 % | 50.0 | 5.0 | 1.00 | 0.004-0.005 |
| QP, 100/sigma^2 (diagnostic) | 20 % | 49.4-49.9 | 4.9-5.0 | 1.00 | 0.017-0.019 |

The ratio inclusion/soft passed its limit of 3 in every counted run (3.05-4.12, true 10). With the repo config, 20 % noise changes almost nothing. The library assumes a measurement variance of 1 N^2 while the forces here are hundredths of a newton, so the prior dominates. That depends on my choice of stiffness; it says nothing about the authors' real data. Untouched points keep the prior exactly.

Findings in the code (commit 29d70e9):
- **Point VSF contact ignores the deformation of the sensor.** With the apex dented by 10 mm, the 185 contacts and the force are identical to those of the undeformed mesh: `update_deformable` updates neither the distance field nor the point cloud (a TODO in the code). The paper describes coupled deformation.
- The neural simulator multiplies eq. 5 by 1000 (`sample_density = 1e3`, `neural_vsf_body.py`), so neural stiffness values are not in N/m^4.
- With sliding on, a VSF whose pose is not the identity gives wrong forces (total z -1.48 N instead of -2.49 N after moving everything together); `slide_contacts` uses untransformed rest points. The configs switch sliding off.
- Failing tests: `diag_ekf_step` does not clamp to non-negative values (only `update_estimation` does), and the latent update stops with a tensor size error.
- `point_vsf_estimate.py` without `--batch` and without calibrators: `local variable 'n' referenced before assignment`. `configs/point_vsf.yaml` has its calibrators commented out. `height` feature: `pts[:,3]` on an N x 3 array.
- By reading only: the QP passes the variance where a precision is expected (harmless while it is 1); `K_std` receives the variance; the online script does not reset the simulator between sequences.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/uiuc-iml__openvsf.git
cd uiuc-iml__openvsf
docker build -t osrr/uiuc-iml__openvsf:demo .
docker run --rm --init --network none --cpus=2 --memory=6g osrr/uiuc-iml__openvsf:demo      # about 32 min, ends with FAIL
docker run --rm --init --network none --cpus=2 --memory=6g osrr/uiuc-iml__openvsf:demo python docker/demo/matched_prior.py
```
With the real data: download the demo dataset (about 130 MB) by browser from the Box link in the README, unpack it as `demo_data/`, then from `scripts/`: `python point_vsf_estimate.py --config ../configs/point_vsf.yaml --data_dir <sequences> --out <out> --batch`. Not tried. The plant (600 MB) and shoe (100 MB) datasets are also on Box.

## Limitations / notes
- Truth and estimate use the same simulator, grid and contacts, so the diagnostic recovery is a best case. The mesh is pressed as a rigid body.
- No comparison with the paper's numbers was possible.
- Notebooks, RGB-D factory, SGD, dense EKF, meta-learning and `tests/test.py` (needs the Box data) were not run.
- Review (main session): the stiffness medians and AUC of all point-estimation runs were recomputed from the saved data and match. The total contact force of the last press, summed from the saved contact points with separate code, has the library's magnitude (15.72 N) and, turned by the 20-degree tilt of the sensor, its components. Confirmed in the source: the mesh update leaves the distance field unchanged, the factor of 1000, `pts[:,3]`, and the untransformed rest points after a slide (the first use, before it, is transformed). The held-out force errors were not recomputed.
