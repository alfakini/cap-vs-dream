"""The SimReady props as MuJoCo meshes, made on first use from the USD vendored in ``phd_cap.assets``, then cached.

MuJoCo collides every mesh as its convex hull, so a prop's own mesh would collide as a solid block (the picking bin
would have no inside). A prop gets:

- its render meshes, one binary STL per material, in the USD's frame (metres, z up, the origin where the prop stands),
  each coloured by the mean of its material's albedo texture (MuJoCo shows no SimReady textures). A material with more
  triangles than MuJoCo reads from one file (:data:`MAX_FACES`) is cut into slabs across its longest side, one file
  each, whose hulls together come close to its own. A prop with ``convex=True`` collides as their hulls, as Isaac Sim
  collides it;
- for a prop without ``convex=True``, a convex decomposition of all its meshes (CoACD), so it collides as its true
  shape, as Isaac Sim's signed distance fields do. This takes about 20 s for the bin, once.

The cache is ``~/.cache/phd-cap/mujoco/`` (``$XDG_CACHE_HOME`` if set), one folder per prop and settings, named by a
key of the USD's sha256 (from the vendored manifest), these settings, :data:`FORMAT` and the versions of usd-core,
CoACD and Pillow (pinned in uv.lock). A changed prop, setting or tool makes a new folder. A folder is written whole
and then renamed into place, so an interrupted conversion leaves nothing half made. Delete the cache to start over.
Nothing is downloaded: the USD and its textures are the vendored files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from phd_cap.assets import simready_manifest, simready_usd

FORMAT = 2  # bump when the conversion below changes what it writes
MAX_FACES = 200_000  # MuJoCo reads at most this many triangles from one STL
# CoACD: the concavity threshold (smaller: more, tighter parts), and a fixed seed so a conversion is repeatable.
THRESHOLD = 0.02
MAX_PARTS = 64
RESOLUTION = 2000
SEED = 42
TOOLS = ("usd-core", "coacd", "pillow")
GREY = (0.7, 0.7, 0.7)  # a material without an albedo texture


def cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "phd-cap" / "mujoco"


@dataclass(frozen=True)
class Prop:
    """A prop's MuJoCo meshes: ``visual`` is (file, sRGB colour) per material, ``parts`` the convex parts' files (none
    unless asked for), and ``hull`` the vertices of its render meshes' convex hull, in metres, unscaled."""

    folder: Path
    visual: tuple[tuple[str, tuple[float, float, float]], ...]
    parts: tuple[str, ...]
    hull: np.ndarray


def prop(package: str, usd: str, parts: bool) -> Prop:
    """SimReady ``package``'s file ``usd`` (in its ``simready_usd/``) as MuJoCo meshes, with its convex parts if
    ``parts``. Converted on the first call, read from the cache after. Raises if the prop is not vendored."""
    source = simready_usd(package, usd)  # vendored, complete, not a Git LFS pointer
    sha = simready_manifest()["packages"][package]["files"][f"simready_usd/{usd}"]["sha256"]
    settings = {"format": FORMAT, "parts": parts, "tools": {tool: version(tool) for tool in TOOLS}}
    if parts:
        settings["coacd"] = {
            "threshold": THRESHOLD,
            "max_convex_hull": MAX_PARTS,
            "resolution": RESOLUTION,
            "seed": SEED,
        }
    key = hashlib.sha256(json.dumps([sha, settings], sort_keys=True).encode()).hexdigest()[:16]
    folder = cache_dir() / package / f"{Path(usd).stem}-{key}"
    if not (folder / "prop.json").is_file():
        _convert(source, folder, parts, {"package": package, "usd": usd, "sha256": sha, **settings})
    meta = json.loads((folder / "prop.json").read_text())
    return Prop(
        folder=folder,
        visual=tuple((v["file"], tuple(v["rgb"])) for v in meta["visual"]),
        parts=tuple(meta["parts"]),
        hull=np.array(meta["hull"], dtype=float),
    )


# -- the conversion ----------------------------------------------------------------------------------------------------


def _convert(usd: Path, folder: Path, parts: bool, meta: dict) -> None:
    """Write the prop's meshes and ``prop.json`` to a new folder beside ``folder``, then rename it into place."""
    from scipy.spatial import ConvexHull

    folder.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{folder.name}-", dir=folder.parent))
    try:
        pieces = _read(usd)
        visual = []
        for piece in pieces:
            for faces in _slabs(piece["points"], piece["faces"]):
                name = f"visual_{len(visual)}.stl"
                _write_stl(work / name, piece["points"], faces)
                visual.append({"file": name, "material": piece["name"], "rgb": piece["rgb"]})
        used = np.concatenate([p["points"][np.unique(p["faces"])] for p in pieces])
        hull = used[ConvexHull(used).vertices]
        names = []
        if parts:
            offsets = np.cumsum([0] + [len(p["points"]) for p in pieces[:-1]])
            points = np.concatenate([p["points"] for p in pieces])
            faces = np.concatenate([p["faces"] + offset for p, offset in zip(pieces, offsets, strict=True)])
            for i, (v, f) in enumerate(_decompose(points, faces)):
                names.append(f"part_{i}.stl")
                _write_stl(work / names[-1], v, f)
        meta = {**meta, "visual": visual, "parts": names, "hull": hull.round(7).tolist()}
        (work / "prop.json").write_text(json.dumps(meta, indent=1) + "\n")
        try:
            work.rename(folder)
        except OSError:  # another process made it first: theirs is the same
            if not (folder / "prop.json").is_file():
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _read(usd: Path) -> list[dict]:
    """Every rendered mesh of the prop, split by material: points in metres in the root's frame (z up), triangles, and
    the material's mean albedo colour."""
    from pxr import Gf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(usd))
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise ValueError(f"{usd.name}: expected z up, got {UsdGeom.GetStageUpAxis(stage)}")
    pieces = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputePurpose() not in ("default", "render"):
            continue
        mesh = UsdGeom.Mesh(prim)
        world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        points = np.array([world.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()]) * meters
        subsets = UsdGeom.Subset.GetAllGeomSubsets(mesh)
        listed: set[int] = set()
        groups = []
        for subset in subsets:
            faces = list(subset.GetIndicesAttr().Get())
            listed.update(faces)
            groups.append((subset.GetPrim(), faces))
        rest = [f for f in range(len(mesh.GetFaceVertexCountsAttr().Get())) if f not in listed]
        if rest:
            groups.append((prim, rest if subsets else None))
        for owner, faces in groups:
            material = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()[0]
            texture = _albedo(material) if material else None
            rgb = _mean_rgb(texture) if texture and texture.is_file() else list(GREY)
            pieces.append({"name": owner.GetName(), "points": points, "faces": _triangles(mesh, faces), "rgb": rgb})
    if not pieces:
        raise ValueError(f"{usd.name}: no rendered meshes")
    return pieces


def _albedo(material) -> Path | None:
    """The diffuse texture a SimReady material's OmniPBR shader reads, if any."""
    from pxr import Usd, UsdShade

    for prim in Usd.PrimRange(material.GetPrim()):
        if prim.IsA(UsdShade.Shader):
            texture = UsdShade.Shader(prim).GetInput("diffuse_texture")
            if texture and texture.Get() is not None and texture.Get().resolvedPath:
                return Path(texture.Get().resolvedPath)
    return None


def _mean_rgb(texture: Path) -> list[float]:
    """The mean sRGB colour of an albedo texture, in 0..1."""
    from PIL import Image

    with Image.open(texture) as image:
        small = image.convert("RGB").resize((64, 64), Image.Resampling.BOX)
    return [round(float(c), 4) for c in np.asarray(small, dtype=float).reshape(-1, 3).mean(axis=0) / 255]


def _triangles(mesh, faces: list[int] | None = None) -> np.ndarray:
    """The mesh's polygons (or those listed in ``faces``) as triangles of point indices, fanned from each first corner,
    wound counterclockwise seen from outside."""
    from pxr import UsdGeom

    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    keep = range(len(counts)) if faces is None else faces
    out = [
        (indices[starts[f]], indices[starts[f] + k], indices[starts[f] + k + 1])
        for f in keep
        for k in range(1, counts[f] - 1)
    ]
    tris = np.asarray(out, dtype=int).reshape(-1, 3)
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        tris = tris[:, ::-1]
    return tris


def _slabs(points: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    """The triangles in pieces of at most :data:`MAX_FACES`, cut across the mesh's longest side by their centres, so
    each piece is a slab of the surface and the pieces' hulls together come close to the whole mesh's hull."""
    if len(faces) <= MAX_FACES:
        return [faces]
    axis = int(np.argmax(np.ptp(points[np.unique(faces)], axis=0)))
    order = np.argsort(points[faces, axis].mean(axis=1), kind="stable")
    return np.array_split(faces[order], -(-len(faces) // MAX_FACES))


def _decompose(points: np.ndarray, faces: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(points, faces),
        threshold=THRESHOLD,
        max_convex_hull=MAX_PARTS,
        resolution=RESOLUTION,
        preprocess_mode="auto",
        seed=SEED,
    )
    return [(np.asarray(v, dtype=float), np.asarray(f, dtype=int)) for v, f in parts]


def _write_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """A binary STL: 80-byte header, triangle count, then normal, three corners and a zero per triangle."""
    tri = vertices[faces].astype(np.float32)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(tri), dtype=record)
    data["n"], data["v"] = normals, tri
    with path.open("wb") as file:
        file.write(b"phd_cap mujoco".ljust(80, b"\0"))
        file.write(struct.pack("<I", len(tri)))
        file.write(data.tobytes())
