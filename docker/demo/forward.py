"""Parts B and C: observation models against independent computations."""
import klampt
import numpy as np
import torch
from vsf import NeuralVSF
from vsf.core.neural_vsf import NeuralVSFConfig
from vsf.estimator.point_vsf_estimator import PointVSFEstimator, PointVSFEstimatorConfig
from vsf.prior.prior_factory import GaussianVSFPriorFactory
from vsf.sensor.joint_torque_sensor import JointTorqueSensor
from vsf.sim import QuasistaticVSFSimulator, klamptWorldWrapper

import common as C


def closest_bary(p, V, F):
    """Own closest-triangle search: plane barycentrics and barycentrics of the closest point."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e0, e1, w = b - a, c - a, p - a
    d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
    d20, d21 = (w * e0).sum(1), (w * e1).sum(1)
    den = d00 * d11 - d01 * d01
    v, u = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    plane = np.stack([1 - v - u, v, u], 1)
    cands = [np.where((plane >= 0).all(1)[:, None], plane, np.nan)]
    P = (a, b, c)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e = P[j] - P[i]
        t = np.clip(((p - P[i]) * e).sum(1) / (e * e).sum(1), 0, 1)
        l = np.zeros((len(F), 3))
        l[:, i], l[:, j] = 1 - t, t
        cands.append(l)
    cands = np.stack(cands)
    q = cands[..., :1] * a + cands[..., 1:2] * b + cands[..., 2:] * c
    d = np.where(np.isnan(q[..., 0]), np.inf, np.linalg.norm(q - p, axis=-1))
    k, f = np.unravel_index(np.argmin(d), d.shape)
    return f, plane[f], cands[k, f], d[k, f]


def run_press(K, poses, slide=False):
    vsf = C.make_vsf(K)
    sim = C.make_sim(vsf, slide)
    out = []
    for T in poses:
        sim.step({"punyo": T}, 0.1)
        cs = sim.state().contacts.get(("vsf", "punyo"))
        f = sim.measurements()["punyo_force"].numpy().reshape(-1, 3)
        out.append((f, None if cs is None else (cs.elems1.numpy(), cs.points.numpy(), cs.forces.numpy())))
    return vsf, sim, out


def dense_force(res, raw):
    rest = C.make_vsf().rest_points.numpy()
    K, _, _ = C.true_stiffness(rest, np.random.default_rng(100))
    poses = C.press(0.01, -0.005)
    vsf, sim, out = run_press(K, poses)
    mesh = sim.sensors[0]
    V, F = np.array(mesh.vertices), np.array(mesh.triangles)
    anchor, anchor_err, fmax, worst = {}, 0.0, 0.0, [0.0, 0.0]
    off, tot, jumps = 0.0, 0.0, []
    for T, (f, cs) in zip(poses, out):
        if cs is None:
            continue
        idx, pts, _ = cs
        own, own_cl = np.zeros_like(V), np.zeros_like(V)
        for i, p in zip(idx, pts):
            loc = np.linalg.solve(T, np.append(p, 1))[:3]
            if i in anchor and np.linalg.norm(loc - anchor[i]) > 1e-5:
                u = T[:3, :3] @ anchor[i] + T[:3, 3] - rest[i]
                jumps.append((int(i), float(np.linalg.norm(u)), float(np.linalg.norm(p - rest[i]))))
            if i in anchor:
                anchor_err = max(anchor_err, np.linalg.norm(loc - anchor[i]))
            anchor[i] = loc
            f_loc = T[:3, :3].T @ (-K[i] * (p - rest[i]))
            tri, plane, close, d = closest_bary(loc, V, F)
            off = max(off, d)
            own[F[tri]] += plane[:, None] * f_loc
            own_cl[F[tri]] += close[:, None] * f_loc
        fmax = max(fmax, np.abs(f).max())
        worst = [max(worst[0], np.abs(f - own).max()), max(worst[1], np.abs(f - own_cl).max())]
        tot = max(tot, np.abs(f.sum(0) - own.sum(0)).max())
    res["B1_vertex_force_err_rel"] = worst[0] / fmax
    res["B1_same_with_clamped_barycentrics"] = worst[1] / fmax
    res["B1_total_force_err_N"] = tot
    res["B1_max_vertex_force_N"], res["B1_final_total_N"] = fmax, out[-1][0].sum(0).round(3).tolist()
    res["B1_contacts"], res["B1_max_point_to_mesh_mm"] = len(out[-1][1][0]), off * 1e3
    res["B2_anchor_err_m"] = anchor_err
    res["B2_anchor_changes"], res["B2_anchored_points"] = len(jumps), len(anchor)
    res["B2_changes_point_mm_before_after"] = [(i, round(a * 1e3, 2), round(b * 1e3, 2)) for i, a, b in jumps[:6]]

    # d f / d K : the matrix used by the estimators against finite differences of new simulations
    est = PointVSFEstimator(PointVSFEstimatorConfig(), GaussianVSFPriorFactory(0.0, 100.0))
    est.vsf, est.vsf_sim = vsf, sim
    lin = est.linearize_observation(sim.state(), "punyo_force")
    ids, W = lin.state_indices.numpy(), lin.matrix.numpy()
    errs = []
    for col in np.random.default_rng(1).choice(len(ids), 6, replace=False):
        d = 0.1 * K[ids[col]]
        Kp, Km = K.copy(), K.copy()
        Kp[ids[col]] += d
        Km[ids[col]] -= d
        fd = (run_press(Kp, poses)[2][-1][0] - run_press(Km, poses)[2][-1][0]).reshape(-1) / (2 * d)
        errs.append(np.linalg.norm(fd - W[:, col]) / np.linalg.norm(W[:, col]))
    res["B3_jacobian_fd_err_rel"] = max(errs)

    raw.update(B_rest=rest, B_K=K, B_poses=np.array(poses), B_forces=np.array([o[0] for o in out]),
               B_last_idx=out[-1][1][0], B_last_pts=out[-1][1][1], mesh_V=V, mesh_F=F)

    # reported: friction cone after a lateral drag, pose equivariance, deformable control
    drag = poses[:14] + [poses[13] + np.outer([1, 0, 0, 0], [0, 0, 0, x]) for x in np.arange(0.001, 0.0101, 0.001)]
    for slide in (False, True):
        _, s, o = run_press(K, drag, slide)
        body = s.vsf_objects["vsf"]
        i, p, _ = o[-1][1]
        u = p - rest[i]
        n = body.anchor_normal_local[i] @ drag[-1][:3, :3].T
        L = np.linalg.norm(u, axis=1)
        big = L > 1e-3
        cos = np.abs((u * n).sum(1))[big] / L[big]
        res[f"B4_slide_{slide}_share_inside_cone"] = float((cos >= 1 / np.sqrt(1.25) - 1e-6).mean())
        res[f"B4_slide_{slide}_contacts_median_angle_deg"] = [len(i), float(np.degrees(np.arccos(np.median(cos))))]
        res[f"B4_slide_{slide}_tangential_N"] = float(o[-1][0].sum(0)[0])
    M = np.eye(4)
    M[:3, 3] = [0.3, 0.1, 0.2]
    for slide in (False, True):
        base = run_press(K, drag, slide)[2][-1][0].sum(0)
        sim = C.make_sim(C.make_vsf(K), slide)
        for T in drag:
            sim.step({"punyo": M @ T, "vsf": M}, 0.1)
        moved = sim.measurements()["punyo_force"].numpy().reshape(-1, 3).sum(0)
        res[f"B5_slide_{slide}_force_at_origin_vs_all_translated"] = [base.round(3).tolist(), moved.round(3).tolist()]

    # deformable mesh as in kinova_punyo_world.yaml: the link moves the frame, the control gives local vertices
    h = V @ C.AXIS
    dented = V - np.outer(np.maximum(h - (h.max() - 0.010), 0), C.AXIS)
    for tag, verts in (("undeformed", V), ("apex_dented_10mm", dented)):
        sim = C.make_sim(C.make_vsf(K), kind="deformable")
        for T in poses:
            sim.klampt_world_wrapper.bodies_dict["punyo"].setTransform(T[:3, :3].T.reshape(-1).tolist(), T[:3, 3].tolist())
            sim.step({"punyo": verts}, 0.1)
        got = np.array(sim.klampt_world_wrapper.bodies_dict["punyo"].geometry().getTriangleMesh().getVertices())
        res["B6_" + tag] = [int(sim.vsf_objects["vsf"].num_contacts),
                            sim.measurements()["punyo_force"].numpy().reshape(-1, 3).sum(0).round(3).tolist(),
                            "mesh updated" if np.allclose(got, verts, atol=1e-6) else "mesh NOT updated"]


def joint_torque(res):
    world = klamptWorldWrapper()
    world.add_robot("kinova", C.ROOT + "/knowledge/robot_model/kinova_gen3.urdf")
    world.setup_local_pcd_lst("open3d", num_of_pts=3000)
    world.setup_local_sdf_lst(0.01)
    robot = world.world.robot(0)
    q0 = np.array([0.1, 0.5, 0.2, 1.8, 0.1, 0.84, 0.0])
    robot.setConfig(robot.configFromDrivers(q0.tolist()))
    names = [robot.link(i).name for i in range(1, 8)]
    lo, hi = robot.link("Bracelet_Link").geometry().getBBTight()
    top = lo[2] - 0.003
    box = np.array([[lo[0] - 0.03, lo[1] - 0.03, top - 0.05], [hi[0] + 0.03, hi[1] + 0.03, top]])
    from vsf import PointVSF
    vsf = PointVSF(bbox=box, voxel_size=0.01)
    vsf.rest_points = vsf.rest_points.double()
    vsf.stiffness = torch.full((vsf.num_points,), 20.0, dtype=torch.double)
    sim = QuasistaticVSFSimulator(world, [JointTorqueSensor("tau", "kinova", names)])
    sim.add_deformable("vsf", vsf, C.params())
    for a in np.linspace(0, 0.05, 26):
        q = q0 + a * np.array([0, 1, 0, 0, 0, 0, 0])
        sim.step({"kinova": q}, 0.1)
    st = sim.state()
    tau = sim.measurements()["tau"].numpy()
    grav = sim.sensors[0].predict(type(st)(st.body_transforms, st.body_states)).numpy()
    own, n = np.zeros(7), 0
    cfg = np.array(robot.getConfig())
    for (a, b), cs in st.contacts.items():
        if b != "vsf":
            continue
        link, pts = robot.link(a), cs.points.numpy()
        rest = vsf.rest_points[cs.elems2].numpy()
        f = -20.0 * (pts - rest)
        loc = [link.getLocalPosition(p.tolist()) for p in pts]
        n += len(pts)
        for j in range(7):
            shifted = []
            for s in (1e-5, -1e-5):
                q = cfg.copy()
                q[j if len(cfg) == 7 else robot.link(names[j]).index] += s
                robot.setConfig(q.tolist())
                shifted.append(np.array([link.getWorldPosition(p) for p in loc]))
            robot.setConfig(cfg.tolist())
            own[j] += (f * (shifted[0] - shifted[1]) / 2e-5).sum()
    got = tau - grav
    res["B7_contacts"], res["B7_tau_library"], res["B7_tau_own"] = n, got.round(4).tolist(), own.round(4).tolist()
    res["B7_joint_torque_err_rel"] = float(np.linalg.norm(got - own) / np.linalg.norm(own))


class PrescribedField(torch.nn.Module):
    """Analytic stiffness K(p) that takes the place of the network; it has nothing to fit."""
    sdf = None

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, p):
        box = torch.tensor(C.SLAB, dtype=p.dtype)
        inside = ((p > box[0]) & (p < box[1])).all(-1, keepdim=True)
        c = torch.tensor([0.01, 0.0, 0.028], dtype=p.dtype)
        return inside * 1e4 * (1 + 4 * torch.exp(-((p - c) ** 2).sum(-1, keepdim=True) / (2 * 0.012 ** 2)))


def continuous(res, raw):
    field = PrescribedField()
    for step in (0.001, 0.00025):
        torch.manual_seed(0)
        vsf = NeuralVSF(NeuralVSFConfig(aabb=C.SLAB.tolist()))
        vsf.vsfNetwork = field
        sim = C.make_sim(C.make_vsf())
        sim.vsf_objects.clear()
        sim.add_deformable("vsf", vsf)
        poses = C.press(0.0, 0.0, 0.0165, step=step)
        for T in poses:
            sim.step({"punyo": T}, 0.1)
        lib = sim.measurements()["punyo_force"].numpy().reshape(-1, 3)
        V, F = np.array(sim.sensors[0].vertices), np.array(sim.sensors[0].triangles)
        T = poses[-1]
        vw = V @ T[:3, :3].T + T[:3, 3]
        cr = np.cross(vw[F[:, 1]] - vw[F[:, 0]], vw[F[:, 2]] - vw[F[:, 0]]) / 2
        nrm, area = np.zeros_like(vw), np.zeros(len(vw))
        for k in range(3):
            np.add.at(nrm, F[:, k], cr / 3)
            np.add.at(area, F[:, k], np.linalg.norm(cr, axis=1) / 3)
        s = nrm / np.linalg.norm(nrm, axis=1, keepdims=True) * area[:, None]
        h = poses[0][2, 3] - T[2, 3]
        n = 8000
        z = (np.arange(n) + 0.5) * h / n                      # distance above the final position
        ref = np.zeros_like(vw)
        for k in range(len(vw)):
            p = np.repeat(vw[k:k + 1], n, 0)
            p[:, 2] += z
            K = field(torch.tensor(p))[:, 0].numpy()
            # eq. 4: -K u (s . dv), u = v(t) - v(tau) = (0, 0, -z), dv = (0, 0, -h/n)
            ref[k, 2] = np.sum(-K * (-z) * (s[k, 2] * -h / n))
        ref = ref @ T[:3, :3]                                 # sensor frame
        front = s[:, 2] < 0
        c = (lib[front] * ref[front]).sum() / (ref[front] ** 2).sum()
        err = np.linalg.norm(lib[front] / c - ref[front]) / np.linalg.norm(ref[front])
        tag = f"C_step_{step * 1e3:g}mm"
        res[tag + "_constant"], res[tag + "_err_rel"] = float(c), float(err)
        res[tag + "_back_facing_ref_share"] = float(np.linalg.norm(ref[~front]) / np.linalg.norm(ref))
        raw[tag + "_lib"], raw[tag + "_ref"] = lib, ref


def run(res, raw):
    dense_force(res, raw)
    joint_torque(res)
    continuous(res, raw)
    klampt_version = getattr(klampt, "__version__", "?")
    return {
        "B": bool(res["B1_vertex_force_err_rel"] < 1e-3 and res["B2_anchor_err_m"] < 1e-5
                  and res["B3_jacobian_fd_err_rel"] < 1e-3 and res["B7_joint_torque_err_rel"] < 1e-3),
        "C": bool(res["C_step_1mm_err_rel"] < 0.02)}, klampt_version
