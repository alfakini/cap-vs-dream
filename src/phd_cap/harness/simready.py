"""NVIDIA SimReady props (OpenUSD) in a yam_arena task file: ``from phd_cap.harness.simready import SimReady``.

yam_arena's task files spawn primitives and models from Arena's object library by name. This module adds
:class:`SimReady`, a prop from NVIDIA's SimReady library (``nvidia/simready-assets`` on Hugging Face). The files are
vendored in ``phd_cap.assets`` at the revision of its manifest (``scripts/vendor_simready.py``, Git LFS), so nothing is
downloaded at run time: a prop that isn't vendored fails when the task file is loaded, before Isaac Sim starts. The
props are © NVIDIA, CC-BY 4.0 (each package's ``.metadata/LICENSE.txt``).

``SimReady`` subclasses ``yam_arena.task_file.Box`` only so the task-file checks accept it. Importing this module
hooks ``yam_arena.scene.task_object`` when that module is imported (after Isaac Sim starts), without changing
yam_arena. ``success()`` and ``score()`` get the usual ``ObjectState`` for these props.

At spawn, each prop's single rigid body is set up for the task:

- ``mass=None``: the body is kinematic (fixed where it is placed), like a fixed ``Asset``.
- a ``mass``: the body gets that mass, and its authored inertia is scaled to match (or left for PhysX to compute
  when the file authors no mass).
- its ``Grasp`` guide curves (invisible annotations) are deactivated, so they don't count in its bounds.
- ``convex=True``: its meshes collide as convex hulls instead of signed distance fields (SDF), with contacts starting
  5 mm out. Use it for a convex prop that is gripped: an SDF body pinched by the finger pads can stick to them.
- ``box=True``: it collides as one box instead of its meshes, the box that bounds them in the file's axes, with
  contacts starting 5 mm out (the meshes are still what is seen). Use it for a small part that is gripped and whose
  hull the rigid pads cannot hold, such as a spark plug: its hull lying on its side rolls onto a flat of the hex nut,
  so the pads close on two corners of the hex, and it squeezes out of them.
- ``friction=(static, dynamic)``: its colliders get a physics material with that friction instead of the file's.
  The files author their own, bound to the rigid body (static 0.3 for the battery and the relay, 0.4 for the
  multimeter and the spark plug, 0.61 for the mega fuse, 1.2 for the small fuses, 0.7 for the cardboard boxes), while
  yam_arena gives its own graspable objects ``yam_arena.constants.GRIPPY_FRICTION``. The new material is bound to
  the rigid body too, stronger than any binding below it, and keeps the restitution and density of the file's. No
  vendored file binds a physics material below the body (its collider meshes and their subsets bind only looks).
- ``angular_damping``: PhysX's angular damping of the body (``PhysxRigidBodyAPI``, 1/s), for a loose prop that
  rocks or rolls too long after it is let go. Unset, PhysX's default applies.

``friction`` and ``angular_damping`` are opt in, so a task file that sets neither spawns its props as before.

Every reset writes a prop's initial pose to its rigid body, and some files put the body above their origin (the fuses,
the relay and the spark plug, at the middle of their height). So the initial pose is the body's (:func:`body_offset`),
and the file's origin lands where ``pos`` says, not sunk into the table.

Pure Python at import time: everything that needs Isaac Sim is imported lazily.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

from yam_arena.station import REST_GAP
from yam_arena.task_file import Box

from phd_cap.assets import simready_usd
from phd_cap.harness.hooks import when_imported

__all__ = ["SimReady"]


@dataclass(frozen=True)
class SimReady(Box):
    """A SimReady prop: ``package`` is its folder in the dataset (e.g. ``"power_battery_9v_a01"``) and ``usd`` its
    root file in ``simready_usd/``. ``pos`` puts the file's origin (for these props, the centre of the bottom) on the
    surface the prop stands on: a fixed prop stands on it, and a loose one (with a ``mass``) spawns yam_arena's
    ``REST_GAP`` above it and settles. ``yaw`` turns it about the vertical and ``scale`` scales it uniformly. ``size``
    is only nominal. ``convex`` collides its meshes as convex hulls, and ``box`` collides it as their bounding box.
    ``friction`` (static, dynamic) replaces the file's friction, and ``angular_damping`` (1/s) damps a loose prop's
    spin. Unset, each keeps what the file has."""

    package: str = ""
    usd: str = ""
    scale: float = 1.0
    convex: bool = False
    box: bool = False
    friction: tuple[float, float] | None = None
    angular_damping: float | None = None

    def _check(self) -> None:
        super()._check()
        if not self.package or "/" in self.package or not self.usd.endswith((".usd", ".usda", ".usdc")):
            raise ValueError(f"{self.name}: give the SimReady package folder and its root .usd file")
        if not self.scale > 0:
            raise ValueError(f"{self.name}.scale must be positive")
        if self.friction is not None:
            values = tuple(self.friction)
            if len(values) != 2 or not all(math.isfinite(v) and v >= 0 for v in values):
                raise ValueError(f"{self.name}.friction must be (static, dynamic), two numbers >= 0")
        if self.angular_damping is not None:
            if not self.free:
                raise ValueError(f"{self.name}.angular_damping needs a mass: a fixed prop does not move")
            if not (math.isfinite(self.angular_damping) and self.angular_damping >= 0):
                raise ValueError(f"{self.name}.angular_damping must be a number >= 0")
        simready_usd(self.package, self.usd)  # fail at load time, not after Isaac Sim has started


# -- spawning --------------------------------------------------------------------------------------------------------

_SPECS: dict[str, SimReady] = {}
PHYSICS = "physics"  # the material purpose PhysX reads (material:binding:physics)


def _prepare(prim, spec: SimReady) -> None:
    """Deactivate the guide curves and set up the prop's one rigid body (kinematic, or with the spec's mass)."""
    from pxr import Usd, UsdPhysics

    # Instance proxies (the instanced meshes) are not traversed. Collect first: deactivating expires descendants.
    for guide in [p for p in Usd.PrimRange(prim) if p.GetName() == "Grasp"]:
        guide.SetActive(False)
    if spec.convex:
        _convex_colliders(prim)
    bodies = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(bodies) != 1:
        raise ValueError(f"{spec.name}: expected one rigid body in {spec.usd}, found {len(bodies)}")
    body = bodies[0]
    if spec.box:
        _box_collider(prim, body)
    if spec.friction is not None:
        _friction(prim, body, spec.friction)
    if spec.mass is None:
        UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr(True)
        ccd = body.GetAttribute("physxRigidBody:enableCCD")
        if ccd:
            ccd.Set(False)  # PhysX ignores CCD on kinematic bodies, with an error
        return
    if spec.angular_damping is not None:
        _angular_damping(body, spec.angular_damping)
    mass = UsdPhysics.MassAPI.Apply(body)
    authored = mass.GetMassAttr().Get()
    mass.CreateMassAttr(float(spec.mass))
    inertia = mass.GetDiagonalInertiaAttr().Get()
    if inertia is None:
        return
    # Without an authored mass there is nothing to scale by: zero inertia lets PhysX compute it for the new mass.
    ratio = float(spec.mass) / float(authored) * spec.scale**2 if authored else 0.0
    mass.GetDiagonalInertiaAttr().Set(type(inertia)(*(float(v) * ratio for v in inertia)))


def _make_local(prim) -> None:
    """Make the prop's instances local: instanced meshes are read-only."""
    from pxr import Usd

    while instances := [p for p in Usd.PrimRange(prim) if p.IsInstance()]:
        for p in instances:
            p.SetInstanceable(False)


def _contacts_from_5_mm(collider) -> None:
    """Contacts start 5 mm out and rest at zero separation, as yam_arena's own loose objects."""
    from pxr import PhysxSchema

    contact = PhysxSchema.PhysxCollisionAPI.Apply(collider)
    contact.CreateContactOffsetAttr(0.005)
    contact.CreateRestOffsetAttr(0.0)


def _convex_colliders(prim) -> None:
    """Collide every mesh as its convex hull, contacts from 5 mm out."""
    from pxr import Usd, UsdPhysics

    _make_local(prim)
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI(p).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
            _contacts_from_5_mm(p)


def _box_collider(prim, body) -> None:
    """Collide as one box instead of the meshes, contacts from 5 mm out: the box that bounds the meshes, in the body's
    frame (the file's axes). The meshes stay what is seen, and the box is a guide, never rendered."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    _make_local(prim)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bound = Gf.Range3d()
    for p in [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)]:
        UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
        bound.UnionWith(cache.ComputeRelativeBound(p, body).ComputeAlignedRange())
    box = UsdGeom.Cube.Define(prim.GetStage(), body.GetPath().AppendChild("BoxCollider"))
    box.CreateSizeAttr(1.0)
    box.CreatePurposeAttr(UsdGeom.Tokens.guide)
    box.AddTranslateOp().Set(bound.GetMidpoint())
    box.AddScaleOp().Set(Gf.Vec3f(*bound.GetSize()))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    _contacts_from_5_mm(box.GetPrim())


def _friction(prim, body, friction: tuple[float, float]) -> None:
    """Bind a physics material with ``friction`` (static, dynamic) to the body, stronger than any binding below it, so
    every collider of the body (the box collider too) uses it. It keeps the restitution and density of the material
    the file binds. The material is a child of the prop, not of the body: the body can be an instance, and a child
    authored under an instance is ignored."""
    from pxr import UsdPhysics, UsdShade

    authored, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial(PHYSICS)
    material = UsdShade.Material.Define(prim.GetStage(), prim.GetPath().AppendChild("FrictionMaterial"))
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(float(friction[0]))
    physics.CreateDynamicFrictionAttr(float(friction[1]))
    if authored and authored.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        kept = UsdPhysics.MaterialAPI(authored.GetPrim())
        for value, create in [
            (kept.GetRestitutionAttr().Get(), physics.CreateRestitutionAttr),
            (kept.GetDensityAttr().Get(), physics.CreateDensityAttr),
        ]:
            if value is not None:
                create(float(value))
    UsdShade.MaterialBindingAPI.Apply(body).Bind(material, UsdShade.Tokens.strongerThanDescendants, PHYSICS)


def _angular_damping(body, damping: float) -> None:
    """PhysX's angular damping on the body. Authored by name rather than through ``PhysxSchema`` (Isaac Sim's), so a
    plain USD stage can check it: these are the schema's own API and attribute names."""
    from pxr import Sdf

    body.AddAppliedSchema("PhysxRigidBodyAPI")
    body.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float, custom=False).Set(float(damping))


def _spawn_raw(prim_path: str, cfg, *args, **kwargs):
    from isaaclab.sim.spawners.from_files import spawn_from_usd

    prim = spawn_from_usd.__wrapped__(prim_path, cfg, *args, **kwargs)
    _prepare(prim, _SPECS[prim_path.rstrip("/").rsplit("/", 1)[-1]])
    return prim


@functools.cache
def _spawner():
    from isaaclab.sim.utils import clone

    return clone(_spawn_raw)


@functools.cache
def body_offset(package: str, usd: str) -> tuple[float, float, float]:
    """Where the file's rigid body is in the file's own frame (m, unscaled): (0, 0, 0) when the body is the frame of
    the file's origin, as for the battery, the multimeter and the boxes. The fuses, the relay and the spark plug put
    their body at the middle of their height instead. Raises for a body turned within the file."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(simready_usd(package, usd)))
    root = stage.GetDefaultPrim()
    bodies = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(bodies) != 1:
        raise ValueError(f"expected one rigid body in {usd}, found {len(bodies)}")
    cache = UsdGeom.XformCache()
    relative = cache.GetLocalToWorldTransform(bodies[0]) * cache.GetLocalToWorldTransform(root).GetInverse()
    if not Gf.IsClose(relative.ExtractRotationMatrix(), Gf.Matrix3d(1.0), 1e-6):
        raise ValueError(f"the rigid body of {usd} is turned within the file")
    metres = UsdGeom.GetStageMetersPerUnit(stage)
    return tuple(float(v) * metres for v in relative.ExtractTranslation())  # type: ignore[return-value]


def _arena_object(spec: SimReady):
    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.utils.pose import Pose

    usd = simready_usd(spec.package, spec.usd)
    _SPECS[spec.name] = spec
    x, y, z = (float(v) for v in spec.pos)
    half = spec.yaw / 2
    # The initial pose is the rigid body's: every reset writes it to the body, not to the file's origin. A body that
    # sits above the origin in the file (at the middle of the part's height) would otherwise start each episode sunk
    # that far into the table, and PhysX would push it out with a kick that turns it and rolls the round fuses.
    dx, dy, dz = (v * spec.scale for v in body_offset(spec.package, spec.usd))
    c, s = math.cos(spec.yaw), math.sin(spec.yaw)
    return Object(
        name=spec.name,
        usd_path=str(usd),
        object_type=ObjectType.RIGID,
        scale=(float(spec.scale),) * 3,
        initial_pose=Pose(
            position_xyz=(
                x + c * dx - s * dy,
                y + s * dx + c * dy,
                z + dz + (REST_GAP if spec.free else 0.0),  # a loose prop settles onto its surface
            ),
            rotation_xyzw=(0.0, 0.0, math.sin(half), math.cos(half)),
        ),
        spawn_cfg_addon={"func": _spawner()},
    )


# -- hooking yam_arena -----------------------------------------------------------------------------------------------


def _patch_scene(scene) -> None:
    task_object = scene.task_object

    def task_object_hook(spec):
        return _arena_object(spec) if isinstance(spec, SimReady) else task_object(spec)

    scene.task_object = task_object_hook


# yam_arena.scene needs Isaac Sim, which starts after the task file is loaded: patched as it is imported.
when_imported("yam_arena.scene", _patch_scene)
