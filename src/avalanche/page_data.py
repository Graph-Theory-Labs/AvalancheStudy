"""Read and write the files in ``app/public/data/``, which the browser and the Python code share.

The 10 m surface, the release areas and the stored results of every run live there, so both solvers start from the same
numbers. docs/data.md describes each file.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from .terrain import Grid

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "app" / "public" / "data"
OUT = ROOT / "data"  # results of the commands, not in git

# the results kept for each release area, under these names with "atlas_" in front
STORED = (
    "volume_m3", "mu", "xi", "drop_m", "reach_m", "far_m", "alpha_deg", "max_speed",
    "duration_s", "steps", "left", "stopped", "mass_kept", "footprint_m2",
)  # fmt: skip


def manifest() -> dict:
    return json.loads((PAGE / "manifest.json").read_text(encoding="utf-8"))


def shuffled(a: np.ndarray) -> bytes:
    """Little-endian bytes of ``a`` with each byte plane stored after the other, which compresses better."""
    b = np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
    return np.frombuffer(b, np.uint8).reshape(-1, a.dtype.itemsize).T.copy().tobytes()


def unshuffled(data: bytes, dtype: str) -> np.ndarray:
    """Undo ``shuffled``."""
    d = np.dtype(dtype)
    return np.frombuffer(np.frombuffer(data, np.uint8).reshape(d.itemsize, -1).T.copy().tobytes(), d)


def _read(name: str) -> bytes:
    return gzip.decompress((PAGE / name).read_bytes())


def write_gz(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, 9, mtime=0))


def surface() -> Grid:
    """The 10 m surface of the whole mountain."""
    m = manifest()
    g, t = m["grid"], m["tiles"]
    size = t["size"]
    z = np.empty((g["ny"], g["nx"]), np.float32)
    for ty in range(t["ny"]):
        for tx in range(t["nx"]):
            part = z[ty * size : (ty + 1) * size, tx * size : (tx + 1) * size]
            part[:] = unshuffled(_read(t["pattern"].format(ty=ty, tx=tx)), "<f4").reshape(part.shape)
    return Grid(z, g["dx"], g["left"], g["top"])


def labels() -> np.ndarray:
    """Release areas on the 10 m grid: 0 outside, otherwise the area's id, from 1."""
    m = manifest()["labels"]
    return unshuffled(_read(m["file"]), "<u2").reshape(m["ny"], m["nx"]).astype(np.int32)


def slopes() -> dict[str, np.ndarray]:
    """One float32 column per field for the release areas, in id order."""
    m = manifest()["slopes"]
    table = unshuffled(_read(m["file"]), "<f4").reshape(len(m["fields"]), m["count"])
    return dict(zip(m["fields"], table, strict=True))


def release_areas() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The label grid, and the parts of the release-area table the atlas needs."""
    s = slopes()
    box = np.stack([s["box_r0"], s["box_r1"], s["box_c0"], s["box_c1"]], axis=1).astype(np.int64)
    return labels(), {"id": np.arange(1, len(box) + 1), "box": box, "zmax": s["zmax"]}


def case(name: str) -> tuple[Grid, np.ndarray, dict]:
    """A documented avalanche: the surface around it, the slab's vertical thickness (m), and its manifest entry."""
    c = manifest()["cases"][name]
    z = unshuffled(_read(c["crop_file"]), "<f4").reshape(c["ny"], c["nx"])
    h0 = np.frombuffer(_read(c["h0_file"]), "<f4").reshape(c["h0_shape"])
    return Grid(z, c["dx"], c["left"], c["top"]), h0, c


def write_release_areas(lab: np.ndarray, tab: dict, atlas: dict, out: Path = PAGE) -> None:
    """Write ``labels.bin.gz`` and ``slopes.bin.gz`` from a release-area run and an atlas run of all of its areas, and
    ``manifest.json`` with the number of areas."""
    m = manifest()
    g = m["grid"]
    n = len(tab["id"])
    cols = list(atlas["cols"])
    stats = atlas["stats"]
    k = stats[:, cols.index("k")].astype(np.int64)
    order = np.argsort(k)
    if not np.array_equal(k[order], np.arange(n)):
        raise ValueError("the atlas must hold one run of every release area")
    path = np.zeros((n, 4), np.int64)  # bounding box of each run's path: r0, r1 (exclusive), c0, c1
    for row in range(n):
        cells = atlas["idx"][atlas["ptr"][row] : atlas["ptr"][row + 1]].astype(np.int64)
        r, c = cells // g["nx"], cells % g["nx"]
        path[k[row]] = (r.min(), r.max() + 1, c.min(), c.max() + 1) if len(cells) else tab["box"][k[row]]
    fields = {f"box_{e}": tab["box"][:, i] for i, e in enumerate(("r0", "r1", "c0", "c1"))}
    fields |= {"x": tab["x"] - g["left"], "y": g["top"] - tab["y"]}  # m east and south of the grid's northwest corner
    fields |= {f: tab[f] for f in ("z", "zmin", "zmax", "slope", "aspect", "area_m2", "cells")}
    fields |= {f"path_{e}": path[:, i] for i, e in enumerate(("r0", "r1", "c0", "c1"))}
    fields |= {f"atlas_{c}": stats[order, cols.index(c)] for c in STORED}
    table = np.stack([np.asarray(fields[f], np.float64).astype(np.float32) for f in m["slopes"]["fields"]])
    write_gz(out / m["labels"]["file"], shuffled(lab.astype(np.uint16)))
    write_gz(out / m["slopes"]["file"], shuffled(table))
    m["slopes"]["count"] = n
    (out / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
