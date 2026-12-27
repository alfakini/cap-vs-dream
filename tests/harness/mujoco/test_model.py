"""The MJCF of a task file: the arms move as the IK plans, the cameras see as their lenses say, and Arena's object
library, which MuJoCo has not, is refused."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("mujoco")  # the dependency group mujoco: this Mac only, never the instance's Arena venv

from yam_arena import ik, station, task_file
from yam_arena.constants import TCP_OFFSET
from yam_arena.rig import Camera, Lens
from yam_arena.urdf import quat_xyzw_to_matrix

from phd_cap.harness.mujoco import model
from phd_cap.harness.mujoco.embodiment import load_mujoco
from phd_cap.harness.runs import TASKS

T1 = TASKS / "T1" / "task.py"

mujoco = load_mujoco()


def test_the_arms_move_as_the_ik_plans():
    """Both arms' TCP poses equal yam_arena.ik's forward kinematics, which every scripted and CaP motion plans on."""
    m = mujoco.MjModel.from_xml_string(model.build(task_file.load(T1), station.rig()).xml)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    for _ in range(50):
        for side, base in station.BASES.items():
            q = rng.uniform(ik.LOWER, ik.UPPER)
            for i, angle in enumerate(q):
                d.joint(f"{side}_joint{i + 1}").qpos[0] = angle
            mujoco.mj_kinematics(m, d)
            gripper = d.body(f"{side}_gripper")
            rot = gripper.xmat.reshape(3, 3)
            want_pos, want_rot = ik.tcp_pose(q, base)
            assert np.allclose(gripper.xpos + rot @ np.array(TCP_OFFSET), want_pos, atol=1e-6)
            assert np.allclose(rot, want_rot, atol=1e-6)


# A point 0.15 m to the right of a camera, 0.08 m up and 1 m ahead, in the camera's own frame by each of Isaac Lab's
# conventions. Written out here and not read from the model's table of conventions, which is what the test checks.
RIGHT, UP, AHEAD = 0.15, 0.08, 1.0
SEEN = {
    "opengl": (RIGHT, UP, -AHEAD),  # x right, y up, looking along -z
    "ros": (RIGHT, -UP, AHEAD),  # x right, y down, looking along +z
    "world": (AHEAD, -RIGHT, UP),  # looking along +x, y left, z up
}


@pytest.mark.parametrize("convention", list(SEEN))
def test_a_camera_of_any_convention_sees_a_point_where_its_lens_puts_it(convention):
    """A small red ball, rendered through an off-centre lens with unequal focal lengths, lands on its pinhole pixel."""
    lens = Lens(fx=300.0, fy=260.0, cx=210.0, cy=60.0, width=320, height=176)
    rot_xyzw = (0.2, -0.1, 0.3, 0.927)
    camera = Camera((0.1, 0.2, 1.0), rot_xyzw, convention, lens)
    root = ET.Element("mujoco")
    ET.SubElement(ET.SubElement(root, "visual"), "global", offwidth="320", offheight="176")
    ET.SubElement(ET.SubElement(root, "asset"), "material", name="glow", rgba="1 0 0 1", emission="1")  # unshaded
    world = ET.SubElement(root, "worldbody")
    model._camera(world, "cam", camera)
    rot = quat_xyzw_to_matrix(np.array(rot_xyzw) / np.linalg.norm(rot_xyzw))
    ball = model._f(np.array(camera.pos) + rot @ np.array(SEEN[convention]))
    ET.SubElement(world, "geom", type="sphere", size="0.008", pos=ball, material="glow")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, lens.height, lens.width) as renderer:
        renderer.update_scene(d, camera="cam")
        image = renderer.render().astype(int)
    rows, cols = np.nonzero((image[..., 0] > 150) & (image[..., 1] < 80))
    pinhole = (lens.cx + lens.fx * RIGHT / AHEAD, lens.cy - lens.fy * UP / AHEAD)
    assert np.allclose((cols.mean() + 0.5, rows.mean() + 0.5), pinhole, atol=0.5)


def test_arenas_object_library_is_refused(tmp_path):
    path = tmp_path / "bowl.py"
    path.write_text(
        '"""A bowl."""\nfrom yam_arena.task_file import Asset\n'
        'OBJECTS = [Asset("bowl", asset="bowl_ycb_robolab", xy=(0.4, 0.0), extent=0.16)]\n'
    )
    with pytest.raises(ValueError, match="object library"):
        model.build(task_file.load(path), station.rig())


PROPS = '''"""A spark plug with the options, and a battery without."""
from yam_arena.task_file import TABLE_TOP
from phd_cap.harness.simready import SimReady
TOP = TABLE_TOP["station"]
OBJECTS = [
    SimReady("spark_plug", pos=(0.3, 0.1, TOP), size=(0.0785, 0.0138, 0.0158), mass=0.05,
             package="engineComponent_spark_plug_b01", usd="sm_engineComponent_spark_plug_b01_01.usd",
             convex=True, box=True, friction=(1.2, 1.0), angular_damping=4.0),
    SimReady("battery", pos=(0.3, -0.1, TOP), size=(0.0175, 0.027, 0.0534), mass=0.045,
             package="power_battery_9v_a01", usd="sm_power_battery_9v_a01_01.usd", convex=True),
]
'''


@pytest.fixture(scope="module")
def props(tmp_path_factory):
    path = tmp_path_factory.mktemp("props") / "props.py"
    path.write_text(PROPS)
    return task_file.load(path)


def collision_geoms(xml: str, body: str) -> list[ET.Element]:
    found = ET.fromstring(xml).find(f".//body[@name='{body}']")
    return [g for g in found.findall("geom") if g.get("class") == "object_collision"]


def test_a_prop_with_box_collides_as_the_box_that_bounds_its_meshes(props):
    built = model.build(props, station.rig())
    (box,) = collision_geoms(built.xml, "spark_plug")  # the box alone: no hull of its meshes
    assert box.get("type") == "box"
    points = built.bounds["spark_plug"].points  # its render meshes' hull, what is seen
    low, high = points.min(axis=0), points.max(axis=0)
    assert np.allclose([float(v) for v in box.get("size").split()], (high - low) / 2, atol=1e-6)
    assert np.allclose([float(v) for v in box.get("pos").split()], (low + high) / 2, atol=1e-6)
    assert np.allclose(high - low, (0.0785, 0.0138, 0.0158), atol=2e-4)  # the nominal size, as in Isaac Sim
    hulls = collision_geoms(built.xml, "battery")
    assert hulls and all(g.get("type") == "mesh" for g in hulls)


def test_a_props_friction_is_its_colliders_sliding_friction_and_the_fingers_keep_theirs(props):
    built = model.build(props, station.rig())
    m = mujoco.MjModel.from_xml_string(built.xml)
    geoms = {
        body: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(body).id and m.geom_contype[g]]
        for body in ("spark_plug", "battery")
    }
    assert geoms["spark_plug"] and geoms["battery"]
    assert all(np.allclose(m.geom_friction[g], (1.2, *model.FRICTION[1:])) for g in geoms["spark_plug"])
    assert all(np.allclose(m.geom_friction[g], model.FRICTION) for g in geoms["battery"])  # no friction: the default
    tip = m.geom("left_tip_left_collision_0").id
    assert np.allclose(m.geom_friction[tip], model.FINGER_FRICTION) and m.geom_priority[tip] > 0


def test_angular_damping_slows_a_props_spin_at_physxs_rate(props):
    from phd_cap.harness.mujoco.embodiment import YamMujocoEmbodiment

    built = model.build(props, station.rig())
    assert set(built.angular_damping) == {"spark_plug"}
    emb = YamMujocoEmbodiment(task=str(props.path), cam_width=64, cam_height=64)
    emb._ensure_sim()
    m, d = emb._model, emb._data
    plug, battery = m.joint("spark_plug").dofadr[0], m.joint("battery").dofadr[0]
    assert np.allclose(m.dof_damping[plug : plug + 3], 0.0)  # its slides are not damped
    assert np.allclose(m.dof_damping[plug + 3 : plug + 6], 4.0 * m.body_inertia[m.body("spark_plug").id])
    assert np.allclose(m.dof_damping[battery : battery + 6], 0.0)
    m.opt.gravity[:] = 0.0
    mujoco.mj_resetData(m, d)
    adr = m.joint("spark_plug").qposadr[0]
    d.qpos[adr : adr + 3] = (0.3, 0.0, 3.0)  # far above everything: no contact
    d.qvel[plug + 3 : plug + 6] = (0.0, 0.0, 2.0)  # spinning about its own z
    seconds = 0.5
    mujoco.mj_step(m, d, nstep=round(seconds / m.opt.timestep))
    assert d.qvel[plug + 5] == pytest.approx(2.0 * np.exp(-4.0 * seconds), rel=0.02)
    emb.close()
