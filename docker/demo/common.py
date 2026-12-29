"""Shared set-up of the OpenVSF replication: Punyo mesh pressed into a synthetic slab."""
import numpy as np
import torch

from vsf import PointVSF
from vsf.sensor.punyo_dense_force_sensor import PunyoDenseForceSensor
from vsf.sensor.punyo_pressure_sensor import PunyoPressureSensor
from vsf.sim import QuasistaticVSFSimulator, klamptWorldWrapper
from vsf.sim.point_vsf_body import ContactParams

ROOT = "/opt/openvsf"
# watertight Punyo mesh of configs/worlds/kinova_punyo_world.yaml (390 vertices)
MESH = ROOT + "/knowledge/robot_model/punyo_mesh_complete.ply"
SLAB = np.array([[-0.06, -0.06, 0.0], [0.06, 0.06, 0.04]])
VOXEL = 0.0075
TILT = np.radians(20.0)                     # the dome axis of this mesh is tilted (kinova_punyo_world.yaml)
AXIS = np.array([-np.sin(TILT), 0.0, np.cos(TILT)])
APEX = np.array([0.00498, 0.0, 0.09430])    # highest vertex along AXIS
K_SOFT, K_STIFF = 5.0, 50.0


def params(slide=False):
    """Contact parameters of configs/point_vsf.yaml."""
    return ContactParams(friction_mu=0.5, sim_slide=slide, slide_step=0.0001,
                         geometry_padding1=0.001, geometry_padding2=0.001)


def pose(x, y, depth):
    """Sensor pose: dome facing down, apex `depth` metres below the slab top, over (x, y)."""
    x_axis = np.array([np.cos(TILT), 0.0, np.sin(TILT)])
    T = np.eye(4)
    T[:3, :3] = np.stack([x_axis, np.cross(-AXIS, x_axis), -AXIS])   # AXIS -> world -z
    T[:3, 3] = [x, y, SLAB[1, 2] - depth] - T[:3, :3] @ APEX
    return T


def press(x, y, depth=0.020, gap=0.0035, step=0.001):
    return [pose(x, y, d) for d in np.arange(-gap, depth + 1e-9, step)]


def make_vsf(K=None, dtype=torch.double):
    vsf = PointVSF(bbox=SLAB, voxel_size=VOXEL)
    vsf.rest_points = vsf.rest_points.to(dtype)
    vsf.stiffness = torch.zeros(vsf.num_points, dtype=dtype)
    if K is not None:
        vsf.stiffness[:] = torch.as_tensor(K)
    return vsf


def make_world(kind="rigid", seed=0):
    import open3d as o3d
    o3d.utility.random.seed(seed)
    world = klamptWorldWrapper()
    world.add_geometry_from_file("punyo", MESH, kind)
    world.setup_local_pcd_lst("open3d", num_of_pts=1000)
    world.setup_local_sdf_lst(0.01)
    return world


def make_sim(vsf, slide=False, kind="rigid", pressure=False):
    if pressure:
        sensor = PunyoPressureSensor("punyo_pressure", "punyo")
    else:
        sensor = PunyoDenseForceSensor("punyo_force", "punyo")
    sim = QuasistaticVSFSimulator(make_world(kind), [sensor])
    sim.add_deformable("vsf", vsf, params(slide))
    return sim


def true_stiffness(pts, rng):
    """Soft slab with a stiff cylinder (radius 2 cm) below an 8 mm soft cover."""
    c = rng.uniform(-0.025, 0.025, 2)
    inside = (np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) < 0.02) & (pts[:, 2] > 0.01) & (pts[:, 2] < 0.034)
    return np.where(inside, K_STIFF, K_SOFT), inside, c
