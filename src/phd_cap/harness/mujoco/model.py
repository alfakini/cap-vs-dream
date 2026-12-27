"""The MuJoCo model (MJCF) of a task file: the two YAM arms, the room, the cameras and the task's objects. Pure Python:
it writes XML and imports nothing of MuJoCo.

- The arms come from yam_arena's own URDF (``yam_arm.urdf``, the one ``yam_arena.ik`` plans on), so a joint target puts
  the gripper where the IK says. Each link collides as the URDF's convex parts. Joints 1 to 6 are position servos with
  i2rt's gains and torque limits (``yam_arena.constants``), as in Isaac Sim, plus gravity compensation. Each finger is
  a position servo on its slide. An arm does not collide with itself (Isaac Sim's arms have self-collision off), but
  it does with the other arm, the room and the objects.
- The room is the task's scene: Dream's station (``yam_arena.station``: table, floor, camera stand, lamp) or the
  built-in tabletop. The cameras are the rig's, with their calibrated intrinsics.
- A task file's ``Box``, ``Cylinder`` and ``Sphere`` are MuJoCo's own shapes. A SimReady prop
  (``phd_cap.harness.simready``) is its USD converted to meshes on first use (:mod:`.meshes`): it shows its render
  meshes and collides as the box that bounds them with ``box=True`` (as Isaac Sim's box collider), as their hulls with
  ``convex=True``, and as its convex decomposition otherwise (the bin, which must keep its inside). Its ``friction``
  sets its colliders' sliding friction (the static value: MuJoCo has one coefficient) and its ``angular_damping`` the
  damping of its free joint's rotations, scaled by its inertia so the spin decays at PhysX's rate. Without them it
  has this model's defaults (the USD's own materials are not read). An object with a mass is free, one without is
  fixed. Arena's object library (``Asset``) is not available here.

Contacts and friction are MuJoCo's, tuned for grasping, not matched to PhysX: this model checks code paths, not success
rates. The fingers (``FINGER_FRICTION``, class ``finger``) win every contact they make by their priority, so a prop's
``friction`` changes how it slides on the table, the bin and other props, and not how it slips in the fingers. Their
6.0 is optimistic: a grasp that holds here can slip in Isaac Sim.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from yam_arena import ASSET_DIR, YAM_URDF, station
from yam_arena.constants import (
    ARM_JOINTS,
    D435_BOX_POS,
    D435_BOX_ROT_XYZW,
    D435_SIZE_XYZ,
    FINGER_CLOSED,
    FINGER_JOINTS,
    FINGER_OPEN,
    GRIPPER,
    SHOULDER,
    TABLE_CENTER_X,
    TABLE_HEIGHT,
    TABLE_SIZE,
    WRIST,
)
from yam_arena.ik import matrix_to_quat_xyzw
from yam_arena.rig import Camera, Rig
from yam_arena.task_file import Asset, Box, Cylinder, ObjectSpec, Sphere, TaskFile
from yam_arena.urdf import quat_xyzw_to_matrix, rpy_matrix

from phd_cap.harness.mujoco import meshes
from phd_cap.harness.simready import SimReady

ARMS = ("left", "right")
TIMESTEP = 0.002  # s: 500 Hz physics (Isaac Sim runs 240 Hz)
# Joint armature (kg m^2, rotor inertia), from MuJoCo Menagerie's i2rt_yam: DM4340 on joints 1 to 3, DM4310 on 4 to 6.
SHOULDER_ARMATURE = 0.032
WRIST_ARMATURE = 0.0018
# Contacts: soft enough for 2 ms steps. The finger links grip harder (and with torsional friction), as in Dream's MuJoCo
# station (dreamlabs, dream_examples/yam_mujoco).
FRICTION = (1.0, 0.005, 0.0001)  # sliding, torsional, rolling (Isaac Sim: GRIPPY_FRICTION, 1.2 static, 1.0 dynamic)
SOLREF = (0.015, 1.0)
SOLIMP = (0.9, 0.95, 0.001)
FINGER_FRICTION = (6.0, 0.08, 0.008)
FINGER_SOLREF = (0.012, 1.0)
FINGER_SOLIMP = (0.95, 0.99, 0.001)
# Collision bits: the room and the objects, the left arm, the right arm. Each arm touches the world and the other arm.
WORLD, LEFT, RIGHT = 1, 2, 4
CONTACT = {"world": (WORLD, WORLD | LEFT | RIGHT), "left": (LEFT, WORLD | RIGHT), "right": (RIGHT, WORLD | LEFT)}
# The look: colours in sRGB, as MuJoCo renders them.
URDF_ARM = (0.12, 0.12, 0.13)
URDF_TIPS = (0.70, 0.70, 0.72)
STATION_TABLE = (0.72, 0.67, 0.57)  # rendered as Isaac Sim renders the station's table and floor
STATION_FLOOR = (0.50, 0.51, 0.52)
TABLETOP_TABLE = (0.55, 0.42, 0.30)
STAND = station.STAND
HOUSING = station.HOUSING
SENSOR_PIXEL = 1e-5  # m: a nominal pixel pitch, as only focal length over pitch (fx, fy in pixels) matters
CYLINDER_SIDES = 64  # points per rim when a cylinder's bounds are measured


@dataclass(frozen=True)
class Bounds:
    """How to measure an object's world-aligned bounding box: ``points`` in its body frame, each grown by ``radius``
    in every direction (a sphere is its centre and radius)."""

    points: np.ndarray
    radius: float = 0.0


@dataclass(frozen=True)
class Model:
    """The MJCF and what the embodiment reads back: each object's body and bounds, the free objects, and the damping
    of a free object's three rotations (about its body's axes) where its spec asks for some. MJCF damps all six of a
    free joint's degrees of freedom alike, so the embodiment sets these on the compiled model."""

    xml: str
    bounds: dict[str, Bounds]
    free: tuple[str, ...]
    angular_damping: dict[str, tuple[float, float, float]] = field(default_factory=dict)


def _f(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in np.ravel(values))


def _wxyz(rot: np.ndarray) -> str:
    x, y, z, w = matrix_to_quat_xyzw(rot)
    return _f((w, x, y, z))


def _yaw(angle: float) -> str:
    return _f((math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)))


def _xyzw(q) -> str:
    x, y, z, w = q
    return _f((w, x, y, z))


def _rgba(rgb, alpha: float = 1.0) -> str:
    return _f((*rgb, alpha))


# -- the arms ----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Origin:
    xyz: np.ndarray
    rot: np.ndarray


def _origin(element: ET.Element | None) -> _Origin:
    if element is None:
        return _Origin(np.zeros(3), np.eye(3))
    xyz = np.array([float(v) for v in element.get("xyz", "0 0 0").split()])
    rpy = np.array([float(v) for v in element.get("rpy", "0 0 0").split()])
    return _Origin(xyz, rpy_matrix(rpy))


def _urdf() -> tuple[dict[str, ET.Element], dict[str, list[ET.Element]]]:
    """The URDF's links by name, and its joints by parent link."""
    root = ET.parse(YAM_URDF).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    children: dict[str, list[ET.Element]] = {}
    for joint in root.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    return links, children


def _mesh_file(element: ET.Element) -> Path:
    return ASSET_DIR / element.find("geometry/mesh").get("filename")


def _arm_assets(asset: ET.Element, links: dict[str, ET.Element]) -> None:
    """One mesh per URDF visual and collision part, shared by both arms, and Dream's black and white covers."""
    for name, link in links.items():
        for kind in ("visual", "collision"):
            for i, part in enumerate(link.findall(kind)):
                ET.SubElement(asset, "mesh", name=f"yam_{name}_{kind}_{i}", file=str(_mesh_file(part)), inertia="shell")
    for link, parts in station.ARM_PARTS.items():
        for color, stl in parts.items():
            ET.SubElement(asset, "mesh", name=f"dream_{link}_{color}", file=str(stl), inertia="shell")


def _inertial(body: ET.Element, link: ET.Element) -> None:
    inertial = link.find("inertial")
    origin = _origin(inertial.find("origin"))
    i = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
    tensor = np.array([[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]])
    tensor = origin.rot @ tensor @ origin.rot.T  # MJCF takes a full tensor in the body's frame, not turned
    full = [tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]
    mass = float(inertial.find("mass").get("value"))
    ET.SubElement(body, "inertial", pos=_f(origin.xyz), mass=_f([mass]), fullinertia=_f(full))


def _link_geoms(body: ET.Element, side: str, name: str, link: ET.Element, dream_look: bool) -> None:
    contype, conaffinity = CONTACT[side]
    tip = name.startswith("tip_")
    for i, part in enumerate(link.findall("collision")):
        origin = _origin(part.find("origin"))
        attrs = {
            "class": "finger" if tip else "arm_collision",
            "contype": str(contype),
            "conaffinity": str(conaffinity),
        }
        ET.SubElement(
            body,
            "geom",
            name=f"{side}_{name}_collision_{i}",
            type="mesh",
            mesh=f"yam_{name}_collision_{i}",
            pos=_f(origin.xyz),
            quat=_wxyz(origin.rot),
            **attrs,
        )
    if dream_look and name in station.ARM_PARTS:
        for color in station.ARM_PARTS[name]:
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=f"dream_{name}_{color}",
                pos=_f(station.ARM_PART_POS[name]),
                quat=_wxyz(station.ARM_PART_ROT),
                rgba=_rgba(station.ARM_BLACK if color == "black" else station.ARM_WHITE),
                **{"class": "visual"},
            )
        return
    color = station.ARM_BLACK if dream_look else (URDF_TIPS if tip else URDF_ARM)
    for i, part in enumerate(link.findall("visual")):
        origin = _origin(part.find("origin"))
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=f"yam_{name}_visual_{i}",
            pos=_f(origin.xyz),
            quat=_wxyz(origin.rot),
            rgba=_rgba(color),
            **{"class": "visual"},
        )


def _motor(jname: str) -> tuple[dict, float]:
    """An arm joint's servo gains and rotor armature: the shoulder's on joints 1 to 3, the wrist's on 4 to 6."""
    return (SHOULDER, SHOULDER_ARMATURE) if ARM_JOINTS.index(jname) < 3 else (WRIST, WRIST_ARMATURE)


def _arm(world: ET.Element, side: str, base, rig: Rig, links, children) -> None:
    """One arm: the URDF's tree under a body at its base, joints named ``<side>_joint1`` ... ``<side>_joint8``."""

    def build(parent: ET.Element, name: str) -> None:
        _inertial(parent, links[name])
        _link_geoms(parent, side, name, links[name], rig.dream_look)
        if name == "gripper":
            _camera(parent, f"{side}_cam", rig.wrist_cams[side])
        for joint in children.get(name, []):
            child = joint.find("child").get("link")
            origin = _origin(joint.find("origin"))
            body = ET.SubElement(
                parent, "body", name=f"{side}_{child}", pos=_f(origin.xyz), quat=_wxyz(origin.rot), gravcomp="1"
            )
            limit = joint.find("limit")
            axis = joint.find("axis").get("xyz")
            jname = joint.get("name")
            kind = {"revolute": "hinge", "prismatic": "slide"}[joint.get("type")]
            if jname in ARM_JOINTS:
                gains, armature = _motor(jname)
                extra = {"frictionloss": _f([gains["friction"]]), "armature": _f([armature])}
            else:
                extra = {}
            ET.SubElement(
                body,
                "joint",
                name=f"{side}_{jname}",
                type=kind,
                axis=axis,
                range=_f([float(limit.get("lower")), float(limit.get("upper"))]),
                **extra,
            )
            build(body, child)

    base_body = ET.SubElement(world, "body", name=f"{side}_base", pos=_f(base))
    build(base_body, "base")


def _actuators(actuator: ET.Element, children: dict[str, list[ET.Element]]) -> None:
    joints = {j.get("name"): j for js in children.values() for j in js}
    for side in ARMS:
        for jname in ARM_JOINTS:
            gains, _ = _motor(jname)
            limit = joints[jname].find("limit")
            ET.SubElement(
                actuator,
                "position",
                name=f"{side}_{jname}",
                joint=f"{side}_{jname}",
                kp=_f([gains["stiffness"]]),
                kv=_f([gains["damping"]]),
                ctrlrange=_f([float(limit.get("lower")), float(limit.get("upper"))]),
                forcerange=_f([-gains["effort"], gains["effort"]]),
            )
        for jname in FINGER_JOINTS:
            ET.SubElement(
                actuator,
                "position",
                name=f"{side}_{jname}",
                joint=f"{side}_{jname}",
                kp=_f([GRIPPER["stiffness"]]),
                kv=_f([GRIPPER["damping"]]),
                ctrlrange=_f([min(FINGER_OPEN, FINGER_CLOSED), max(FINGER_OPEN, FINGER_CLOSED)]),
                forcerange=_f([-GRIPPER["effort"], GRIPPER["effort"]]),
            )


# -- cameras -----------------------------------------------------------------------------------------------------------

# A rig camera's frame in its convention, turned into MuJoCo's (OpenGL: x right, y up, looking along -z).
_TO_OPENGL = {
    "opengl": np.eye(3),
    "ros": np.diag([1.0, -1.0, -1.0]),  # x right, y down, looking along +z
    "world": np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),  # looking along +x, z up
}


def _camera(parent: ET.Element, name: str, camera: Camera) -> None:
    """A rig camera with its pinhole intrinsics. MuJoCo takes the principal point as an offset from the image centre,
    measured so that a lens with its cx right of the centre has a negative x offset, and its cy above the centre (rows
    count down) a positive y offset (tests/harness/test_mujoco.py renders a point to check)."""
    lens = camera.lens
    rot = quat_xyzw_to_matrix(np.asarray(camera.rot_xyzw, dtype=float)) @ _TO_OPENGL[camera.convention]
    ET.SubElement(
        parent,
        "camera",
        name=name,
        pos=_f(camera.pos),
        quat=_wxyz(rot),
        resolution=f"{lens.width} {lens.height}",
        sensorsize=_f((lens.width * SENSOR_PIXEL, lens.height * SENSOR_PIXEL)),
        focalpixel=_f((lens.fx, lens.fy)),
        principalpixel=_f((lens.width / 2 - lens.cx, lens.height / 2 - lens.cy)),
    )


# -- the room ----------------------------------------------------------------------------------------------------------


def _static(world: ET.Element, name: str, kind: str, size, pos, rgb, rot_xyzw=(0.0, 0.0, 0.0, 1.0)) -> None:
    ET.SubElement(
        world,
        "geom",
        name=name,
        type=kind,
        size=_f(size),
        pos=_f(pos),
        quat=_xyzw(rot_xyzw),
        rgba=_rgba(rgb),
        **{"class": "object"},
    )


def _room(world: ET.Element, scene: str, rig: Rig) -> None:
    if scene == "station":
        _static(world, "floor", "plane", (0, 0, 0.05), (0.0, 0.0, station.FLOOR_Z), STATION_FLOOR)
        _static(world, "table", "box", np.array(station.TABLE_SIZE) / 2, station.TABLE_CENTER, STATION_TABLE)
        for name, (kind, size, pos, rot) in station.camera_stand(rig.top_cam).items():
            color = HOUSING if name == "camera_housing" else STAND
            half = np.array(size) / 2 if kind == "box" else (size[0], size[1] / 2)
            _static(world, name, kind, half, pos, color, rot)
        target = np.array(station.TABLE_CENTER) + np.array([0.0, 0.0, 0.03])
        lamp = np.array(station.LAMP_POS)
        # A spotlight only as wide as the table, so its shadow map is spent on the table.
        ET.SubElement(
            world,
            "light",
            name="lamp",
            pos=_f(lamp),
            dir=_f(target - lamp),
            diffuse="0.7 0.7 0.7",
            castshadow="true",
            cutoff="22",
            exponent="1",
        )
    else:
        _static(world, "ground_plane", "plane", (0, 0, 0.05), (0.0, 0.0, 0.0), STATION_FLOOR)
        center = (TABLE_CENTER_X, 0.0, TABLE_HEIGHT - TABLE_SIZE[2] / 2)
        _static(world, "table", "box", np.array(TABLE_SIZE) / 2, center, TABLETOP_TABLE)
        _static(world, "d435", "box", np.array(D435_SIZE_XYZ) / 2, D435_BOX_POS, (0.08, 0.08, 0.09), D435_BOX_ROT_XYZW)
        ET.SubElement(world, "light", name="lamp", pos="0.3 -0.5 2.5", dir="0 0.2 -1", castshadow="true")
    _camera(world, "top_cam", rig.top_cam)


# -- the task's objects ------------------------------------------------------------------------------------------------


def _simready(asset: ET.Element, body: ET.Element, spec: SimReady) -> np.ndarray:
    """The prop's meshes in ``body`` (its frame is the file's origin), and the hull of its render meshes, scaled. A
    prop with ``box=True`` collides as the box that bounds its render meshes in the file's axes, one with
    ``convex=True`` as its render meshes' hulls, any other as its convex parts. Its ``friction``, if any, is its
    colliders' sliding friction."""
    prop = meshes.prop(spec.package, spec.usd, parts=not (spec.convex or spec.box))
    hull = prop.hull * spec.scale
    scale = _f([spec.scale] * 3)
    collision = {"class": "object_collision"}
    if spec.friction is not None:
        collision["friction"] = _f((spec.friction[0], *FRICTION[1:]))  # MuJoCo slides with one coefficient
    for i, (file, rgb) in enumerate(prop.visual):
        mesh = f"{spec.name}_visual_{i}"
        ET.SubElement(asset, "mesh", name=mesh, file=str(prop.folder / file), scale=scale, inertia="shell")
        ET.SubElement(body, "geom", type="mesh", mesh=mesh, rgba=_rgba(rgb), **{"class": "visual"})
        if spec.convex and not spec.box:
            ET.SubElement(body, "geom", type="mesh", mesh=mesh, **collision)
    for i, file in enumerate(prop.parts):
        mesh = f"{spec.name}_part_{i}"
        ET.SubElement(asset, "mesh", name=mesh, file=str(prop.folder / file), scale=scale)
        ET.SubElement(body, "geom", type="mesh", mesh=mesh, **collision)
    if spec.box:
        low, high = hull.min(axis=0), hull.max(axis=0)
        ET.SubElement(body, "geom", type="box", size=_f((high - low) / 2), pos=_f((low + high) / 2), **collision)
    return hull


def _box_inertia(mass: float, size) -> np.ndarray:
    x, y, z = size
    return np.array([mass * (y * y + z * z) / 12, mass * (x * x + z * z) / 12, mass * (x * x + y * y) / 12])


def _object(asset: ET.Element, world: ET.Element, spec: ObjectSpec, damping: dict) -> Bounds:
    """One task object as a body (free with a mass, fixed without) and the way to measure its bounds. A free SimReady
    prop with an ``angular_damping`` adds its rotations' damping to ``damping``."""
    if isinstance(spec, Asset):
        raise ValueError(
            f"{spec.name}: Arena's object library ({spec.asset}) is not available in MuJoCo. Use a Box, Cylinder, "
            "Sphere or SimReady prop"
        )
    if isinstance(spec, SimReady):
        gap = station.REST_GAP if spec.free else 0.0  # a loose prop spawns this far up and settles onto its surface
        pos = np.array(spec.pos) + np.array([0.0, 0.0, gap])
    else:
        pos = np.array(spec.pos)
    body = ET.SubElement(world, "body", name=spec.name, pos=_f(pos), quat=_yaw(spec.yaw))
    if spec.free:
        ET.SubElement(body, "freejoint", name=spec.name)
    look = {"rgba": _rgba(spec.color), "class": "object"}
    if isinstance(spec, SimReady):
        points = _simready(asset, body, spec)
        if spec.free:
            low, high = points.min(axis=0), points.max(axis=0)
            mass = float(spec.mass)
            inertia = _box_inertia(mass, high - low)
            ET.SubElement(body, "inertial", pos=_f((low + high) / 2), mass=_f([mass]), diaginertia=_f(inertia))
            if spec.angular_damping is not None:
                # PhysX's angular damping is a rate (1/s): torque -c I w about each axis decays w at that rate
                damping[spec.name] = tuple(float(spec.angular_damping * i) for i in inertia)
        return Bounds(points)
    mass = {"mass": _f([spec.mass])} if spec.free else {}
    if isinstance(spec, Box):
        ET.SubElement(body, "geom", name=spec.name, type="box", size=_f(np.array(spec.size) / 2), **look, **mass)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        return Bounds(corners * np.array(spec.size) / 2)
    if isinstance(spec, Cylinder):
        ET.SubElement(
            body, "geom", name=spec.name, type="cylinder", size=_f((spec.radius, spec.height / 2)), **look, **mass
        )
        angles = np.linspace(0.0, 2 * math.pi, CYLINDER_SIDES, endpoint=False)
        ring = np.stack([spec.radius * np.cos(angles), spec.radius * np.sin(angles)], axis=1)
        return Bounds(np.concatenate([np.c_[ring, np.full(len(ring), z)] for z in (-spec.height / 2, spec.height / 2)]))
    if isinstance(spec, Sphere):
        ET.SubElement(body, "geom", name=spec.name, type="sphere", size=_f([spec.radius]), **look, **mass)
        return Bounds(np.zeros((1, 3)), spec.radius)
    raise TypeError(f"{spec.name}: no MuJoCo shape for {type(spec).__name__}")


# -- the model ---------------------------------------------------------------------------------------------------------


def _defaults(root: ET.Element) -> None:
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction=_f(FRICTION), solref=_f(SOLREF), solimp=_f(SOLIMP))
    visual = ET.SubElement(default, "default", **{"class": "visual"})
    ET.SubElement(visual, "geom", contype="0", conaffinity="0", group="2", density="0")
    collision = ET.SubElement(default, "default", **{"class": "arm_collision"})
    ET.SubElement(collision, "geom", group="3", density="0", rgba="0.9 0.3 0.3 0.4")
    finger = ET.SubElement(default, "default", **{"class": "finger"})
    ET.SubElement(
        finger,
        "geom",
        group="3",
        density="0",
        rgba="0.3 0.3 0.9 0.4",
        condim="6",
        priority="1",
        friction=_f(FINGER_FRICTION),
        solref=_f(FINGER_SOLREF),
        solimp=_f(FINGER_SOLIMP),
    )
    contype, conaffinity = CONTACT["world"]
    obj = ET.SubElement(default, "default", **{"class": "object"})
    ET.SubElement(obj, "geom", group="0", contype=str(contype), conaffinity=str(conaffinity))
    obj_collision = ET.SubElement(default, "default", **{"class": "object_collision"})
    ET.SubElement(
        obj_collision,
        "geom",
        group="3",
        density="0",
        contype=str(contype),
        conaffinity=str(conaffinity),
        rgba="0.3 0.9 0.3 0.4",
    )


def build(task: TaskFile, rig: Rig, image_size: tuple[int, int] = (640, 360)) -> Model:
    """The MJCF of ``task``'s objects in its scene's room, with ``rig``'s arms and cameras. ``image_size`` (width,
    height) is the largest image the embodiment renders."""
    root = ET.Element("mujoco", model=f"yam_mujoco_{task.name}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(
        root,
        "option",
        timestep=_f([TIMESTEP]),
        integrator="implicitfast",
        cone="elliptic",
        impratio="10",
        noslip_iterations="3",
    )
    ET.SubElement(root, "size", memory="256M")
    ET.SubElement(root, "statistic", center="0.3 0 0.8", extent="2")
    visual = ET.SubElement(root, "visual")
    width, height = image_size
    ET.SubElement(visual, "global", offwidth=str(max(width, 640)), offheight=str(max(height, 480)))
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "map", znear="0.002", zfar="50")
    ET.SubElement(visual, "headlight", ambient="0.35 0.35 0.35", diffuse="0.45 0.45 0.45", specular="0.1 0.1 0.1")
    _defaults(root)

    asset = ET.SubElement(root, "asset")
    sky = station.SKY if task.scene == "station" else (0.9, 0.9, 0.9)
    ET.SubElement(asset, "texture", type="skybox", builtin="flat", rgb1=_f(sky), rgb2=_f(sky), width="32", height="32")
    links, children = _urdf()
    _arm_assets(asset, links)

    world = ET.SubElement(root, "worldbody")
    _room(world, task.scene, rig)
    for side in ARMS:
        _arm(world, side, rig.bases[side], rig, links, children)
    damping: dict[str, tuple[float, float, float]] = {}
    bounds = {spec.name: _object(asset, world, spec, damping) for spec in task.objects}

    _actuators(ET.SubElement(root, "actuator"), children)
    ET.indent(root)
    return Model(ET.tostring(root, encoding="unicode"), bounds, task.free_objects, damping)
