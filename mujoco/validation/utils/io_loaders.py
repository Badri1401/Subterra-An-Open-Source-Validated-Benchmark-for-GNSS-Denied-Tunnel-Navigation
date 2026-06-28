"""I/O helpers for the tunnel validation suite.

All loaders are pure functions. They never modify the source assets.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VALIDATION_ROOT = HERE.parent
MUJOCO_ROOT = VALIDATION_ROOT.parent


def load_config(config_path: Path | None = None) -> dict:
    """Load validation_config.json, resolving relative paths against the config dir."""
    if config_path is None:
        config_path = VALIDATION_ROOT / "config" / "validation_config.json"
    config_path = Path(config_path)
    with open(config_path) as f:
        cfg = json.load(f)
    # Path strings in validation_config.json are written relative to the
    # validation/ root (e.g. "mujoco_root": ".." => the mujoco/ dir), so they
    # are resolved against VALIDATION_ROOT, NOT the config sub-directory.
    base = VALIDATION_ROOT
    resolved = {}
    for k, v in cfg["paths"].items():
        resolved[k] = str((base / v).resolve())
    resolved["val_root"] = str(VALIDATION_ROOT)
    cfg["paths_resolved"] = resolved
    cfg["_config_dir"] = str(config_path.parent)
    return cfg


# ------------------------------------------------------------------------- OBJ


@dataclass
class Mesh:
    name: str
    vertices: np.ndarray  # (V,3) float64
    faces: np.ndarray  # (F,3) int64 (0-indexed)
    source: str = ""

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def extents(self) -> np.ndarray:
        lo, hi = self.bounds()
        return hi - lo

    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]  # (F,3,3)

    def face_normals(self) -> np.ndarray:
        tri = self.triangles()
        e1 = tri[:, 1] - tri[:, 0]
        e2 = tri[:, 2] - tri[:, 0]
        n = np.cross(e1, e2)
        norms = np.linalg.norm(n, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return n / norms

    def face_areas(self) -> np.ndarray:
        tri = self.triangles()
        e1 = tri[:, 1] - tri[:, 0]
        e2 = tri[:, 2] - tri[:, 0]
        return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)

    def face_centroids(self) -> np.ndarray:
        return self.triangles().mean(axis=1)

    def surface_area(self) -> float:
        return float(self.face_areas().sum())

    def to_trimesh(self):
        import trimesh

        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)


def load_obj(path: str | Path, name: str | None = None) -> Mesh:
    """Minimal but tolerant Wavefront OBJ reader.

    Supports v/f lines, ignores normals/texcoords/groups. Handles triangulation
    of quad/ngon faces by fan-triangulating around the first vertex.
    """
    p = Path(path)
    verts: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []
    with open(p) as f:
        for line in f:
            if not line:
                continue
            tag = line[:2]
            if tag == "v ":
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "f ":
                parts = line.split()[1:]
                idxs = []
                for tok in parts:
                    # Handle "v", "v/vt", "v/vt/vn", "v//vn"
                    first = tok.split("/", 1)[0]
                    idxs.append(int(first) - 1)
                if len(idxs) == 3:
                    faces.append(idxs)
                elif len(idxs) >= 4:
                    for k in range(1, len(idxs) - 1):
                        faces.append([idxs[0], idxs[k], idxs[k + 1]])
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    return Mesh(name=name or p.stem, vertices=V, faces=F, source=str(p))


# ------------------------------------------------------------------------- CSV


def load_centerline_csv(path: str | Path) -> np.ndarray:
    """Returns (N,3) float64 polyline."""
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    return arr.astype(np.float64)


# ------------------------------------------------------------------------- XML


@dataclass
class XMLScene:
    sleepers: np.ndarray  # (N,3) pos
    sleeper_quats: np.ndarray  # (N,4) w,x,y,z
    rail_L_foot_pos: np.ndarray
    rail_R_foot_pos: np.ndarray
    rail_L_head_fromto: np.ndarray  # (N,6) [x1y1z1x2y2z2]
    rail_R_head_fromto: np.ndarray
    fastener_pos: dict[str, np.ndarray]
    led_pos: np.ndarray  # (N,3)
    statistic_center: np.ndarray
    statistic_extent: float
    geom_counts: dict[str, int]
    site_counts: dict[str, int]
    material_names: list[str]
    mesh_names: list[str]
    raw_root: ET.Element = field(repr=False)


_FLOAT_RE = re.compile(r"-?\d+\.\d+|-?\d+")


def _parse_floats(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split()], dtype=np.float64)


def parse_tunnel_xml(path: str | Path) -> XMLScene:
    tree = ET.parse(str(path))
    root = tree.getroot()

    sleepers, sleeper_quats = [], []
    rail_L_foot, rail_R_foot = [], []
    rail_L_head, rail_R_head = [], []
    fasteners: dict[str, list[np.ndarray]] = {
        "L_in_base": [],
        "L_out_base": [],
        "R_in_base": [],
        "R_out_base": [],
        "L_in_clip": [],
        "L_out_clip": [],
        "R_in_clip": [],
        "R_out_clip": [],
    }
    led: list[np.ndarray] = []
    geom_counts: dict[str, int] = {}
    site_counts: dict[str, int] = {}

    for geom in root.iter("geom"):
        name = geom.get("name", "")
        cls = geom.get("class", "")
        key = cls or geom.get("type", "")
        geom_counts[key] = geom_counts.get(key, 0) + 1

        if name.startswith("sleeper_") and cls == "sleeper":
            sleepers.append(_parse_floats(geom.get("pos", "0 0 0")))
            sleeper_quats.append(_parse_floats(geom.get("quat", "1 0 0 0")))
        elif name.startswith("rail_L_foot_"):
            rail_L_foot.append(_parse_floats(geom.get("pos", "0 0 0")))
        elif name.startswith("rail_R_foot_"):
            rail_R_foot.append(_parse_floats(geom.get("pos", "0 0 0")))
        elif name.startswith("rail_L_head_"):
            rail_L_head.append(_parse_floats(geom.get("fromto", "0 0 0 0 0 0")))
        elif name.startswith("rail_R_head_"):
            rail_R_head.append(_parse_floats(geom.get("fromto", "0 0 0 0 0 0")))
        elif name.startswith("fastener_base_") or name.startswith("fastener_clip_"):
            kind = "base" if "_base_" in name else "clip"
            # Suffix like 0000_L_in
            tail = name.rsplit("_", 2)[-2:]
            tag = f"{tail[0]}_{tail[1]}_{kind}"
            if tag in fasteners:
                fasteners[tag].append(_parse_floats(geom.get("pos", "0 0 0")))

    for site in root.iter("site"):
        sname = site.get("name", "")
        site_counts[sname.rsplit("_", 1)[0]] = site_counts.get(sname.rsplit("_", 1)[0], 0) + 1
        if sname.startswith("led_"):
            led.append(_parse_floats(site.get("pos", "0 0 0")))

    materials = [m.get("name", "") for m in root.iter("material")]
    meshes = [m.get("name", "") for m in root.iter("mesh")]

    stat = root.find("statistic")
    if stat is not None:
        center = _parse_floats(stat.get("center", "0 0 0"))
        extent = float(stat.get("extent", "0"))
    else:
        center = np.zeros(3)
        extent = 0.0

    def _stack(xs):
        return np.vstack(xs) if xs else np.zeros((0, 3))

    return XMLScene(
        sleepers=_stack(sleepers),
        sleeper_quats=np.vstack(sleeper_quats) if sleeper_quats else np.zeros((0, 4)),
        rail_L_foot_pos=_stack(rail_L_foot),
        rail_R_foot_pos=_stack(rail_R_foot),
        rail_L_head_fromto=np.vstack(rail_L_head) if rail_L_head else np.zeros((0, 6)),
        rail_R_head_fromto=np.vstack(rail_R_head) if rail_R_head else np.zeros((0, 6)),
        fastener_pos={k: _stack(v) for k, v in fasteners.items()},
        led_pos=_stack(led),
        statistic_center=center,
        statistic_extent=extent,
        geom_counts=geom_counts,
        site_counts=site_counts,
        material_names=materials,
        mesh_names=meshes,
        raw_root=root,
    )


# ------------------------------------------------------------------------- PC


@dataclass
class PointCloud:
    xyz: np.ndarray
    intensity: np.ndarray | None
    voxel_m: float
    note: str

    @property
    def n_points(self) -> int:
        return int(self.xyz.shape[0])


def load_pointcloud(path: str | Path) -> PointCloud:
    d = np.load(path, allow_pickle=True)
    xyzr = np.asarray(d["xyzr"], dtype=np.float64)
    xyz = xyzr[:, :3]
    intensity = xyzr[:, 3] if xyzr.shape[1] >= 4 else None
    voxel_m = float(d["voxel_m"]) if "voxel_m" in d.files else 0.05
    note = str(d["note"]) if "note" in d.files else ""
    return PointCloud(xyz=xyz, intensity=intensity, voxel_m=voxel_m, note=note)


def load_metadata(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def load_cross_section_ref(path: str | Path) -> dict[str, np.ndarray | float]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] if d[k].shape else float(d[k]) for k in d.files}


# ----------------------------------------------------------------- JSON safety


def to_serializable(obj):
    """Recursively convert numpy objects to JSON-friendly Python primitives."""
    import numpy as _np

    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if isinstance(obj, (_np.floating,)):
        return float(obj)
    if isinstance(obj, (_np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(x) for x in obj]
    return str(obj)


def dump_json(obj, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(to_serializable(obj), f, indent=2)


def dump_csv(rows: Sequence[dict], path: str | Path) -> None:
    import csv

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(p).write_text("")
        return
    cols = sorted({k for r in rows for k in r.keys()})
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def dump_npz(path, **arrays) -> None:
    """Persist raw arrays (compressed) so figures can be regenerated later
    without recomputing the validation. Every validation script dumps its
    underlying per-sample data here in addition to the metrics JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
