"""SimReady props' opt-in box collider, friction and angular damping, set up at spawn (here on a plain USD stage,
without Isaac Sim)."""

from __future__ import annotations

import pytest

from phd_cap.harness import simready
from phd_cap.harness.simready import SimReady

BATTERY = {
    "pos": (0.0, 0.0, 0.0),
    "size": (0.0175, 0.027, 0.0534),
    "mass": 0.045,
    "package": "power_battery_9v_a01",
    "usd": "sm_power_battery_9v_a01_01.usd",
}
BIN = {
    "pos": (0.0, 0.0, 0.0),
    "size": (0.2275, 0.275, 0.136),
    "package": "box_cardboard_open_a06",
    "usd": "sm_box_cardboard_open_a06_01.usd",
    "scale": 0.45,
}
GRIPPY = (1.2, 1.0)
SPARK_PLUG = {
    "pos": (0.0, 0.0, 0.0),
    "size": (0.0785, 0.0138, 0.0158),
    "mass": 0.05,
    "package": "engineComponent_spark_plug_b01",
    "usd": "sm_engineComponent_spark_plug_b01_01.usd",
}


def test_a_prop_is_not_boxed_unless_asked_and_a_boxed_one_passes_its_checks():
    assert SimReady("spark_plug", **SPARK_PLUG).box is False
    SimReady("spark_plug", **SPARK_PLUG, box=True)._check()


def test_the_box_bounds_the_meshes_in_the_files_axes_and_only_the_box_collides(monkeypatch):
    pytest.importorskip("pxr")  # the dependency group mujoco: this Mac only
    from pxr import Usd, UsdGeom, UsdPhysics

    from phd_cap.assets import simready_usd

    monkeypatch.setattr(simready, "_contacts_from_5_mm", lambda collider: None)  # PhysxSchema is Isaac Sim's
    stage = Usd.Stage.CreateInMemory()
    prop = stage.DefinePrim("/World/spark_plug", "Xform")
    prop.GetReferences().AddReference(str(simready_usd(SPARK_PLUG["package"], SPARK_PLUG["usd"])))
    (body,) = [p for p in Usd.PrimRange(prop) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    seen = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    meshes = seen.ComputeWorldBound(prop).ComputeAlignedRange()

    simready._box_collider(prop, body)

    colliders = [p for p in Usd.PrimRange(prop, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    enabled = [p for p in colliders if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
    assert [p.GetName() for p in enabled] == ["BoxCollider"] and len(colliders) > 1
    box = UsdGeom.Cube(enabled[0])
    assert box.GetPurposeAttr().Get() == UsdGeom.Tokens.guide  # never rendered
    every = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.guide])
    bound = every.ComputeWorldBound(box.GetPrim()).ComputeAlignedRange()
    assert list(bound.GetMin()) == pytest.approx(list(meshes.GetMin()), abs=1e-6)
    assert list(bound.GetMax()) == pytest.approx(list(meshes.GetMax()), abs=1e-6)
    assert list(meshes.GetSize()) == pytest.approx(SPARK_PLUG["size"], abs=2e-4)  # the task's nominal size
    seen.Clear()
    assert seen.ComputeWorldBound(prop).ComputeAlignedRange() == meshes  # what is seen is unchanged


@pytest.fixture
def spawn(monkeypatch):
    """``spawn(spec)``: the prop referenced into a new stage and set up as at spawn, as the prop's prim and its rigid
    body. The stages are kept for the length of the test: a prim does not keep its stage alive."""
    pytest.importorskip("pxr")  # the dependency group mujoco: this Mac only
    from pxr import Usd, UsdPhysics

    from phd_cap.assets import simready_usd

    monkeypatch.setattr(simready, "_contacts_from_5_mm", lambda collider: None)  # PhysxSchema is Isaac Sim's
    stages = []

    def spawn(spec: SimReady):
        stage = Usd.Stage.CreateInMemory()
        stages.append(stage)
        prop = stage.DefinePrim(f"/World/{spec.name}", "Xform")
        prop.GetReferences().AddReference(str(simready_usd(spec.package, spec.usd)))
        simready._prepare(prop, spec)
        (body,) = [p for p in Usd.PrimRange(prop) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        return prop, body

    return spawn


def physics_materials(prop) -> dict[str, tuple[float, float, float]]:
    """Each enabled collider's physics material, as PhysX resolves it: (static, dynamic, restitution)."""
    from pxr import Usd, UsdPhysics, UsdShade

    found = {}
    for p in Usd.PrimRange(prop, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
            continue
        material, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial(simready.PHYSICS)
        api = UsdPhysics.MaterialAPI(material.GetPrim())
        attrs = (api.GetStaticFrictionAttr(), api.GetDynamicFrictionAttr(), api.GetRestitutionAttr())
        found[p.GetName()] = tuple(round(float(a.Get()), 4) for a in attrs)
    return found


def test_friction_and_angular_damping_are_opt_in_and_checked():
    plain = SimReady("battery", **BATTERY)
    assert plain.friction is None and plain.angular_damping is None
    SimReady("battery", **BATTERY, friction=GRIPPY, angular_damping=2.0)._check()
    for friction in [(1.2,), (1.2, -0.1), (1.2, float("nan"))]:
        with pytest.raises(ValueError, match="friction"):
            SimReady("battery", **BATTERY, friction=friction)._check()
    with pytest.raises(ValueError, match="angular_damping"):
        SimReady("battery", **BATTERY, angular_damping=-1.0)._check()
    with pytest.raises(ValueError, match="needs a mass"):
        SimReady("picking_bin", **BIN, angular_damping=1.0)._check()


def test_without_friction_every_collider_keeps_the_files_material(spawn):
    battery, _ = spawn(SimReady("battery", **BATTERY, convex=True))
    assert set(physics_materials(battery).values()) == {(0.3, 0.3, 0.1)}  # the file's steel
    bin_, _ = spawn(SimReady("picking_bin", **BIN))
    assert set(physics_materials(bin_).values()) == {(0.7, 0.7, 0.4)}  # the file's cardboard


def test_friction_reaches_every_collider_and_keeps_the_files_restitution(spawn):
    battery, body = spawn(SimReady("battery", **BATTERY, convex=True, friction=GRIPPY))
    materials = physics_materials(battery)
    assert materials and set(materials.values()) == {(1.2, 1.0, 0.1)}
    from pxr import UsdShade

    binding = UsdShade.MaterialBindingAPI(body).GetDirectBindingRel(simready.PHYSICS)
    assert UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(binding) == UsdShade.Tokens.strongerThanDescendants


def test_friction_reaches_the_box_collider_and_a_body_that_is_still_an_instance(spawn):
    plug, _ = spawn(SimReady("spark_plug", **SPARK_PLUG, box=True, friction=GRIPPY))
    assert physics_materials(plug) == {"BoxCollider": (1.2, 1.0, 0.15)}  # restitution of the file's bronze
    plain, body = spawn(SimReady("battery", **BATTERY, friction=GRIPPY))  # no convex: not made local
    assert body.IsInstance()
    assert set(physics_materials(plain).values()) == {(1.2, 1.0, 0.1)}


def test_angular_damping_is_set_on_the_body_only_when_asked(spawn):
    _, body = spawn(SimReady("battery", **BATTERY, angular_damping=2.5))
    # PhysxSchema is not registered here, so GetAppliedSchemas() leaves it out: read what is authored
    assert "PhysxRigidBodyAPI" in body.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    assert body.GetAttribute("physxRigidBody:angularDamping").Get() == pytest.approx(2.5)
    _, plain = spawn(SimReady("battery", **BATTERY))
    assert not plain.GetAttribute("physxRigidBody:angularDamping")


def test_the_body_offset_is_how_far_above_its_origin_a_file_puts_its_rigid_body():
    pytest.importorskip("pxr")  # the dependency group mujoco: this Mac only
    # Every reset writes a prop's initial pose to its rigid body. The battery's body is the frame of the file's origin
    # (the middle of its bottom), and the spark plug's and the fuses' sit at the middle of their height.
    assert simready.body_offset(BATTERY["package"], BATTERY["usd"]) == pytest.approx((0.0, 0.0, 0.0))
    assert simready.body_offset(BIN["package"], BIN["usd"]) == pytest.approx((0.0, 0.0, 0.0))
    assert simready.body_offset(SPARK_PLUG["package"], SPARK_PLUG["usd"]) == pytest.approx((0.0, 0.0, 0.0081), abs=1e-4)
    mega = ("consumable_fuse_mega_orange_a01", "sm_consumable_fuse_mega_orange_a01_01.usd")
    assert simready.body_offset(*mega) == pytest.approx((0.0, 0.0, 0.0394 / 2), abs=1e-4)
