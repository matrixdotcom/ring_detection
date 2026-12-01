"""
Load a ring model (GLB / glTF / OBJ) and put it in the try-on renderer's ring space.

    model = load_ring_model("ring_models/diamond_ring.glb")
    model.parts      -> [Part(positions, normals, indices, kind, base_color, metallic, roughness)]

Ring space: the hole's axis is +z, the centre of the hole is the origin, the inner radius is 1
and +y points to the ring's head (the setting with the stone), so the renderer only has to put
+z along the finger, +y on the back of the finger and scale by the finger's inner radius in
pixels. The axis, hole and head are found from the geometry, so any ring model works whatever
orientation and units it was exported with:

  * axis: the band's surfaces have normals perpendicular to the axis, so it is an eigenvector of
    the area-weighted covariance of the face normals; of the three candidates it is the one along
    which the model's outline has a hole (largest empty circle inside it).
  * hole: the largest empty circle of the vertices seen along the axis, refined by a circle fit
    to the inner surface.
  * head: the direction from the hole's centre to the surface's centroid (a plain band has none).

Materials become flat PBR factors (base colour, metallic, roughness): textures are averaged,
which loses nothing at the size a ring has on screen. Materials named like a stone (diamond, gem,
quartz, ...) are drawn as gems. Heavy meshes are simplified to MAX_FACES (stones are kept as they
are: their facets make the sparkle), and the result is cached next to the model, so loading a
69 MB model takes seconds only the first time.
"""
import dataclasses
import json
import os
import re
import struct
import warnings

import cv2 as cv
import numpy as np

CACHE_VERSION = 3
MAX_FACES = 150_000          # metal faces kept per model; a ring is ~150 px on screen
SMOOTH_ANGLE_DEG = 35.0      # edges sharper than this stay sharp in the shading
MODEL_EXTS = (".glb", ".gltf", ".obj", ".ply", ".stl")
GEM_NAMES = re.compile(r"diamond|gem|stone|crystal|quartz|ruby|sapphire|emerald|glass|pearl|zircon|"
                       r"jewel|amethyst|topaz|opal|garnet|cz\b", re.I)

# Metal presets (linear RGB base colours, as in physically based material libraries).
METALS = {
    "Yellow gold": (1.000, 0.710, 0.290),
    "Rose gold": (0.955, 0.637, 0.538),
    "White gold": (0.860, 0.850, 0.820),
    "Platinum": (0.672, 0.637, 0.585),
    "Silver": (0.972, 0.960, 0.915),
}
DEFAULT_METAL = "Yellow gold"


@dataclasses.dataclass
class Part:
    name: str
    kind: str                 # "metal", "gem" or "plain" (non-metal: enamel, plastic, ...)
    positions: np.ndarray     # (n, 3) float32, ring space
    normals: np.ndarray       # (n, 3) float32
    indices: np.ndarray       # (m, 3) uint32
    base_color: np.ndarray    # (3,) linear RGB
    metallic: float
    roughness: float


@dataclasses.dataclass
class RingModel:
    path: str
    name: str                 # short name shown in the UI
    credit: str               # "Title by Author (licence)" from the file, if any
    parts: list
    extent: float             # bounding radius around the origin, in inner radii
    outer_radius: float       # band outer radius (away from the head), in inner radii
    half_width: float         # half the band's width along the axis, in inner radii
    has_head: bool
    faces: int
    faces_original: int

    @property
    def key(self):
        return self.path


def list_models(folder):
    """Ring model files in `folder`, sorted by name."""
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(MODEL_EXTS) and not f.startswith("."))


GENERIC_NAMES = {"model", "scene", "untitled", "mesh", "object", "ring", "export", "default", "obj"}


def pretty_name(path, has_head=None):
    """Display name from the file name; files called e.g. "model.obj" get a descriptive one."""
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"[_\-]+", " ", stem).strip()
    if not stem or re.sub(r"\s*\d+$", "", stem.lower()) in GENERIC_NAMES:
        return "Plain band" if has_head is False else "Ring"
    return stem[:1].upper() + stem[1:]


# ----------------------------------------------------------------------------- materials

def _srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _mean_texture(img):
    """Mean of a PIL image as floats 0..1 per channel (RGB), or None."""
    if img is None:
        return None
    try:
        arr = np.asarray(img.convert("RGB"), np.float32) / 255.0
    except Exception:
        return None
    if arr.size == 0:
        return None
    small = cv.resize(arr, (64, 64), interpolation=cv.INTER_AREA) if max(arr.shape[:2]) > 64 else arr
    return small.reshape(-1, 3).mean(0)


def _factor(v, default):
    if v is None:
        return default
    v = np.asarray(v, np.float64).ravel()
    if v.size and v.max() > 1.0:   # trimesh keeps colour factors as uint8
        v = v / 255.0
    return v


def _material(visual):
    """(name, base colour (linear RGB), metallic, roughness, has_material) of a trimesh visual."""
    mat = getattr(visual, "material", None)
    if mat is None:
        return "default", None, None, None, False
    name = getattr(mat, "name", None) or "material"
    if hasattr(mat, "baseColorFactor") or hasattr(mat, "metallicFactor"):   # PBR (glTF)
        base = _factor(getattr(mat, "baseColorFactor", None), np.ones(4))[:3]
        tex = _mean_texture(getattr(mat, "baseColorTexture", None))
        if tex is not None:
            base = base * _srgb_to_linear(tex)
        metallic = float(_factor(getattr(mat, "metallicFactor", None), np.ones(1))[0])
        rough = float(_factor(getattr(mat, "roughnessFactor", None), np.ones(1))[0])
        mr = _mean_texture(getattr(mat, "metallicRoughnessTexture", None))
        if mr is not None:   # glTF: roughness in G, metalness in B
            rough *= float(mr[1])
            metallic *= float(mr[2])
        return name, np.clip(base, 0, 1), metallic, rough, True
    # OBJ / MTL material: no PBR data. Without an .mtl file trimesh invents "material_0"; either
    # way the renderer treats it as metal in the chosen colour unless it is named like a stone.
    diffuse = getattr(mat, "diffuse", None)
    has_mtl = diffuse is not None and not re.fullmatch(r"material_?\d*", name)
    base = _srgb_to_linear(_factor(diffuse, np.ones(4) * 0.8)[:3]) if has_mtl else None
    return name, base, None, None, has_mtl


def _classify(name, base, metallic, rough, has_material):
    """Kind and final PBR factors of a material."""
    if GEM_NAMES.search(name or ""):
        colour = np.ones(3) if base is None else base
        return "gem", colour, 0.0, min(0.25 if rough is None else rough, 0.25)
    if not has_material or metallic is None:
        return "metal", np.array(METALS[DEFAULT_METAL]), 1.0, 0.18
    if metallic >= 0.5:
        return "metal", base, 1.0, float(np.clip(rough, 0.04, 1.0))
    return "plain", base, float(metallic), float(np.clip(rough, 0.04, 1.0))


# ----------------------------------------------------------------------------- geometry

def _load_meshes(path):
    """[(trimesh.Trimesh in world units, material tuple)] with node transforms applied."""
    import trimesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scene = trimesh.load(path, force="scene")
    out = []
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        mesh = trimesh.Trimesh(vertices=geom.vertices.copy(), faces=geom.faces.copy(), process=False)
        mesh.apply_transform(transform)
        out.append((mesh, _material(geom.visual)))
    if not out:
        raise ValueError(f"no triangle meshes in {path}")
    return out


def _glb_credit(path):
    """'Title by Author (licence)' from a glTF/GLB file's asset extras, or ''."""
    try:
        if path.lower().endswith(".glb"):
            with open(path, "rb") as f:
                head = f.read(20)
                if head[:4] != b"glTF":
                    return ""
                length = struct.unpack_from("<I", head, 12)[0]
                gl = json.loads(f.read(length))
        elif path.lower().endswith(".gltf"):
            with open(path, encoding="utf8") as f:
                gl = json.load(f)
        else:
            return ""
    except Exception:
        return ""
    extras = (gl.get("asset") or {}).get("extras") or {}
    title, author, lic = extras.get("title"), extras.get("author"), extras.get("license")
    if not (title or author):
        return ""
    author = re.sub(r"\s*\(https?://[^)]*\)", "", author or "").strip()
    lic = re.sub(r"\s*\(https?://[^)]*\)", "", lic or "").strip()
    text = title or "Model"
    if author:
        text += f" by {author}"
    if lic:
        text += f" ({lic})"
    return text


def _face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area2 = np.linalg.norm(n, axis=1)
    return n / np.maximum(area2, 1e-30)[:, None], 0.5 * area2


def _hole(P, res=640):
    """Largest empty circle of 2D points P inside their convex hull: (centre, radius) in P's
    units, or None. The points are vertices plus points along the edges, so even a coarse band
    has its inner circle covered."""
    lo, hi = P.min(0), P.max(0)
    size = float((hi - lo).max())
    if size <= 0:
        return None
    s = (res - 9) / size
    q = np.round((P - lo) * s).astype(np.int32) + 4
    img = np.full((res, res), 255, np.uint8)
    img[q[:, 1], q[:, 0]] = 0
    dist = cv.distanceTransform(img, cv.DIST_L2, 5)
    hull = cv.convexHull(q.reshape(-1, 1, 2))
    mask = np.zeros_like(img)
    cv.fillConvexPoly(mask, hull, 255)
    dist[mask == 0] = 0
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    r = float(dist[y, x]) / s
    centre = (np.array([x, y], np.float64) - 4) / s + lo
    if r <= 0:
        return None
    # refine with an algebraic circle fit to the points near that circle (the inner surface)
    d = np.linalg.norm(P - centre, axis=1)
    near = P[(d > 0.97 * r) & (d < 1.06 * r + 1.5 / s)]
    if len(near) >= 8:
        A = np.column_stack([2 * near, np.ones(len(near))])
        b = (near ** 2).sum(1)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        c2 = sol[:2]
        r2 = float(np.sqrt(max(sol[2] + c2 @ c2, 0.0)))
        if np.linalg.norm(c2 - centre) < 0.2 * r and 0.85 * r < r2 < 1.15 * r:
            centre, r = c2, r2
    return centre, r


def _edge_points(V, F, n_max=400_000):
    """Vertices plus the midpoints and quarter points of the edges (a subset for huge meshes)."""
    pts = [V]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        A, B = V[F[:, a]], V[F[:, b]]
        for t in (0.25, 0.5, 0.75):
            pts.append(A + t * (B - A))
    P = np.concatenate(pts)
    if len(P) > n_max:
        P = P[np.random.default_rng(0).choice(len(P), n_max, replace=False)]
    return P


def ring_frame(V, F):
    """Ring space of the geometry: (origin, rotation 3x3 with rows x, y, z, inner radius, has_head).
    z = hole axis, y = toward the head."""
    normals, area = _face_normals(V, F)
    P = _edge_points(V, F)
    centroid = (V[F].mean(1) * area[:, None]).sum(0) / max(area.sum(), 1e-30)

    def basis(axis):
        a = axis / np.linalg.norm(axis)
        ref = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(a, ref)
        e1 /= np.linalg.norm(e1)
        return a, e1, np.cross(a, e1)

    def score(axis):
        a, e1, e2 = basis(axis)
        P2 = np.column_stack([P @ e1, P @ e2])
        hole = _hole(P2)
        if hole is None:
            return -1.0, None
        extent = float(np.linalg.norm(P2 - hole[0], axis=1).max())
        return hole[1] / max(extent, 1e-30), hole

    cov = (normals * area[:, None]).T @ normals
    _, vecs = np.linalg.eigh(cov)
    scored = [(score(v), v) for v in vecs.T]
    (best_score, _), axis = max(scored, key=lambda s: s[0][0])
    if best_score < 0.25:
        raise ValueError("could not find the ring's hole (is this a ring model?)")
    # refine: the axis is perpendicular to the normals of the band's curved surfaces
    for _ in range(3):
        side = np.abs(normals @ axis) < 0.35
        if side.sum() < 10:
            break
        c = (normals[side] * area[side, None]).T @ normals[side]
        w, v = np.linalg.eigh(c)
        new = v[:, 0] * np.sign(v[:, 0] @ axis or 1.0)
        if np.linalg.norm(new - axis) < 1e-6:
            break
        axis = new
    a, e1, e2 = basis(axis)
    P2 = np.column_stack([P @ e1, P @ e2])
    centre2, r_in = _hole(P2)
    # position along the axis: middle of the inner surface
    d2 = np.linalg.norm(P2 - centre2, axis=1)
    inner = P[d2 < 1.08 * r_in] @ a
    z_mid = 0.5 * (inner.min() + inner.max()) if len(inner) else float(P.mean(0) @ a)
    origin = centre2[0] * e1 + centre2[1] * e2 + z_mid * a
    # head: from the hole's centre toward the surface's centroid
    h = centroid - origin
    h -= (h @ a) * a
    has_head = np.linalg.norm(h) > 0.04 * r_in
    y = h / np.linalg.norm(h) if has_head else e2
    x = np.cross(y, a)
    rot = np.stack([x, y, a])            # rows: ring-space axes in model units
    return origin, rot, r_in, bool(has_head)


def _decimate(mesh, faces):
    try:
        return mesh.simplify_quadric_decimation(face_count=int(faces))
    except Exception as e:  # fast_simplification not installed, or it failed on this mesh
        print(f"  (mesh not simplified: {e})")
        return mesh


def _smooth(mesh):
    """Split the mesh at sharp edges and give it smooth vertex normals elsewhere."""
    import trimesh
    try:
        sm = trimesh.graph.smooth_shade(mesh, angle=np.radians(SMOOTH_ANGLE_DEG))
        return np.asarray(sm.vertices, np.float32), np.asarray(sm.vertex_normals, np.float32), \
            np.asarray(sm.faces, np.uint32)
    except Exception:
        return np.asarray(mesh.vertices, np.float32), np.asarray(mesh.vertex_normals, np.float32), \
            np.asarray(mesh.faces, np.uint32)


def _build(path):
    import trimesh
    meshes = _load_meshes(path)
    # one mesh per material
    groups = {}
    for mesh, mat in meshes:
        key = (mat[0],) + tuple(np.round(mat[1], 4)) if mat[1] is not None else (mat[0],)
        groups.setdefault(key, ([], mat))[0].append(mesh)
    parts = []
    for meshes_, mat in groups.values():
        merged = trimesh.util.concatenate(meshes_) if len(meshes_) > 1 else meshes_[0]
        merged.merge_vertices()
        kind, base, metallic, rough = _classify(*mat)
        parts.append([mat[0], kind, merged, base, metallic, rough])
    faces_original = sum(len(p[2].faces) for p in parts)
    heavy = sum(len(p[2].faces) for p in parts if p[1] != "gem")
    if heavy > MAX_FACES:
        keep = MAX_FACES / heavy
        for p in parts:
            if p[1] != "gem" and len(p[2].faces) > 2000:
                p[2] = _decimate(p[2], max(2000, len(p[2].faces) * keep))

    V = np.concatenate([np.asarray(p[2].vertices) for p in parts])
    offs = np.cumsum([0] + [len(p[2].vertices) for p in parts])
    F = np.concatenate([np.asarray(p[2].faces) + o for p, o in zip(parts, offs[:-1])])
    origin, rot, r_in, has_head = ring_frame(V, F)

    out = []
    for name, kind, mesh, base, metallic, rough in parts:
        mesh = mesh.copy()
        mesh.vertices = (np.asarray(mesh.vertices) - origin) @ rot.T / r_in
        if kind == "gem":   # flat-shaded in the shader; keep the facets as they are
            pos = np.asarray(mesh.vertices, np.float32)
            nrm = np.asarray(mesh.vertex_normals, np.float32)
            idx = np.asarray(mesh.faces, np.uint32)
        else:
            pos, nrm, idx = _smooth(mesh)
        out.append(Part(name, kind, pos, nrm, idx, np.asarray(base, np.float32), float(metallic), float(rough)))

    allv = np.concatenate([p.positions for p in out])
    below = allv[:, 1] < 0          # the half away from the head: plain band
    band = allv[below] if below.sum() > 10 else allv
    outer = float(np.percentile(np.linalg.norm(band[:, :2], axis=1), 98))
    half_width = float(np.percentile(np.abs(band[:, 2]), 99))
    return RingModel(path=path, name=pretty_name(path), credit=_glb_credit(path), parts=out,
                     extent=float(np.linalg.norm(allv, axis=1).max()), outer_radius=max(outer, 1.02),
                     half_width=max(half_width, 0.05), has_head=has_head,
                     faces=int(sum(len(p.indices) for p in out)), faces_original=int(faces_original))


def _cache_path(path):
    st = os.stat(path)
    folder = os.path.join(os.path.dirname(os.path.abspath(path)), ".cache")
    stem = os.path.basename(path)
    return os.path.join(folder, f"{stem}.v{CACHE_VERSION}.{int(st.st_mtime)}.{st.st_size}.npz")


def _save(model, file):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    arrays = {}
    meta = dict(name=model.name, credit=model.credit, extent=model.extent, outer_radius=model.outer_radius,
                half_width=model.half_width, has_head=model.has_head, faces=model.faces,
                faces_original=model.faces_original, parts=[])
    for i, p in enumerate(model.parts):
        arrays[f"pos{i}"], arrays[f"nrm{i}"], arrays[f"idx{i}"] = p.positions, p.normals, p.indices
        meta["parts"].append(dict(name=p.name, kind=p.kind, base_color=p.base_color.tolist(),
                                  metallic=p.metallic, roughness=p.roughness))
    tmp = file + ".part.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, file)


def _load_cached(path, file):
    with np.load(file) as z:
        meta = json.loads(str(z["meta"]))
        parts = [Part(pm["name"], pm["kind"], z[f"pos{i}"], z[f"nrm{i}"], z[f"idx{i}"],
                      np.array(pm["base_color"], np.float32), pm["metallic"], pm["roughness"])
                 for i, pm in enumerate(meta["parts"])]
    return RingModel(path=path, name=meta["name"], credit=meta["credit"], parts=parts, extent=meta["extent"],
                     outer_radius=meta["outer_radius"], half_width=meta["half_width"],
                     has_head=meta["has_head"], faces=meta["faces"], faces_original=meta["faces_original"])


_LOADED = {}


def load_ring_model(path, verbose=True):
    """The ring model at `path` in ring space (cached in memory and on disk)."""
    path = os.path.abspath(path)
    if path in _LOADED:
        return _LOADED[path]
    cache = _cache_path(path)
    model = None
    if os.path.exists(cache):
        try:
            model = _load_cached(path, cache)
        except Exception:
            model = None
    if model is None:
        if verbose:
            print(f"Preparing ring model {os.path.basename(path)} (first time only)...")
        model = _build(path)
        try:
            _save(model, cache)
        except OSError as e:
            print(f"  (could not cache the model: {e})")
        if verbose:
            print(f"  {model.faces_original} -> {model.faces} faces, head: {model.has_head}, "
                  f"outer radius {model.outer_radius:.2f}, band half width {model.half_width:.2f}")
    model.name = pretty_name(path, model.has_head)
    _LOADED[path] = model
    return model


if __name__ == "__main__":
    import sys
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ring_models")
    for f in sys.argv[1:] or list_models(folder):
        m = load_ring_model(f)
        print(f"{m.name}: {m.faces} faces (from {m.faces_original}), extent {m.extent:.2f}, "
              f"outer {m.outer_radius:.2f}, half width {m.half_width:.2f}, head {m.has_head}, credit: {m.credit!r}")
        for p in m.parts:
            print(f"   {p.kind:5s} {p.name!r}: {len(p.indices)} faces, colour {np.round(p.base_color, 3)}, "
                  f"metallic {p.metallic:.2f}, roughness {p.roughness:.2f}")
