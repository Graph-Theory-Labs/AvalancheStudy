"""Release areas: every open slope steep and smooth enough to hold a slab and let it go.

The rules follow Bühler and others 2018 (NHESS 18, 3235), simplified:

- slope 30 to 60 degrees on the 10 m surface;
- vector ruggedness (50 m window) under 0.06, which drops cliffs, icefalls and broken rock;
- tree cover under 30%;
- patches under 1,000 m2 dropped.

What is left is cut into units of about ``TARGET_M2`` that are compact and face one way, by SLIC clustering on position,
aspect and slope. Each unit is one release area: one slab that could let go as a piece. Real crowns follow the snow, not
the terrain alone, so these are candidates, not predictions.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from . import page_data
from . import terrain as T

SLOPE_MIN, SLOPE_MAX = 30.0, 60.0
RUGGED_MAX = 0.06
TREE_MAX = 0.30
MIN_M2 = 1000.0
TARGET_M2 = 15000.0

# inputs/canopy_cover.bin.gz: tree cover (0 to 255) in 2,048 square texels centered here (UTM zone 10N, m)
CANOPY_N, CANOPY_HALF_M = 2048, 13985.0
CANOPY_CENTER = (594536.3015635555, 5189611.378066985)


def tree_cover(g: T.Grid) -> np.ndarray:
    """Share of the ground under trees (0 to 1) on the grid. Cells outside the canopy layer are NaN."""
    path = page_data.ROOT / "inputs" / "canopy_cover.bin.gz"
    cover = np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8).reshape(CANOPY_N, CANOPY_N).astype(np.float32)
    cover /= 255.0
    px = 2 * CANOPY_HALF_M / CANOPY_N
    ny, nx = g.z.shape
    x, y = g.xy(*np.mgrid[0:ny, 0:nx])
    col = np.floor((x - (CANOPY_CENTER[0] - CANOPY_HALF_M)) / px).astype(int)
    row = np.floor(((CANOPY_CENTER[1] + CANOPY_HALF_M) - y) / px).astype(int)
    ok = (col >= 0) & (col < CANOPY_N) & (row >= 0) & (row < CANOPY_N)
    out = np.full((ny, nx), np.nan, np.float32)
    out[ok] = cover[row[ok], col[ok]]
    return out


def release_mask(g: T.Grid) -> tuple[np.ndarray, dict]:
    from scipy.ndimage import binary_opening, label

    sl, asp = T.slope_aspect(g.z, g.dx)
    rug = T.ruggedness(g.z, g.dx, 5)
    tc = tree_cover(g)
    steep = (sl >= SLOPE_MIN) & (sl <= SLOPE_MAX)
    smooth = rug < RUGGED_MAX
    open_ = np.nan_to_num(tc, nan=1.0) < TREE_MAX  # outside the canopy layer counts as forest
    m = steep & smooth & open_
    m = binary_opening(m, np.ones((2, 2), bool))
    lab, n = label(m)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= MIN_M2 / g.dx**2
    keep[0] = False
    m = keep[lab]
    info = {
        "steep_km2": float(steep.sum() * g.dx**2 / 1e6),
        "steep_open_km2": float((steep & open_).sum() * g.dx**2 / 1e6),
        "steep_open_smooth_km2": float((steep & open_ & smooth).sum() * g.dx**2 / 1e6),
        "release_km2": float(m.sum() * g.dx**2 / 1e6),
    }
    return m, {"slope": sl, "aspect": asp, "rugged": rug, "tree": tc, **info}


def segment(g: T.Grid, m: np.ndarray, sl: np.ndarray, asp: np.ndarray) -> np.ndarray:
    """Label grid (0 outside): SLIC over the masked cells, block by block so the clustering stays local and quick."""
    from scipy.ndimage import label
    from skimage.segmentation import slic

    a = np.radians(asp)
    feat = np.stack([np.sin(a), np.cos(a), (sl - 30.0) / 30.0 * 0.6], axis=-1).astype(np.float64)
    out = np.zeros(m.shape, np.int32)
    nxt = 1
    comp, nc = label(m, structure=np.ones((3, 3), bool))
    from scipy.ndimage import find_objects

    per = TARGET_M2 / g.dx**2
    for k, sl_ in enumerate(find_objects(comp), start=1):
        mk = comp[sl_] == k
        n = int(mk.sum())
        nseg = int(round(n / per))
        if nseg <= 1:
            out[sl_][mk] = nxt
            nxt += 1
            continue
        lab = slic(
            feat[sl_],
            n_segments=nseg,
            compactness=0.35,
            mask=mk,
            start_label=1,
            channel_axis=-1,
            convert2lab=False,
            enforce_connectivity=True,
            max_num_iter=10,
        )
        # relabel connected pieces so every unit is one piece
        for v in range(1, int(lab.max()) + 1):
            piece, npiece = label(lab == v, structure=np.ones((3, 3), bool))
            for q in range(1, npiece + 1):
                out[sl_][piece == q] = nxt
                nxt += 1
    return out


def absorb_small(lab: np.ndarray, min_cells: int) -> np.ndarray:
    """Merge units under ``min_cells`` into the touching unit they share the longest edge with; drop them if alone."""
    from scipy.ndimage import find_objects, maximum_filter

    lab = lab.copy()
    for _ in range(3):
        sizes = np.bincount(lab.ravel())
        small = np.nonzero((sizes < min_cells) & (sizes > 0))[0]
        small = small[small != 0]
        if not len(small):
            break
        objs = find_objects(lab)
        for v in small:
            s = objs[v - 1]
            if s is None:
                continue
            r0, r1 = max(0, s[0].start - 1), min(lab.shape[0], s[0].stop + 1)
            c0, c1 = max(0, s[1].start - 1), min(lab.shape[1], s[1].stop + 1)
            w = lab[r0:r1, c0:c1]
            me = w == v
            ring = maximum_filter(me, 3) & ~me & (w > 0)
            if ring.any():
                nb = np.bincount(w[ring])
                w[me] = int(nb.argmax())
            else:
                w[me] = 0
    # compact the labels
    u, inv = np.unique(lab, return_inverse=True)
    return inv.reshape(lab.shape).astype(np.int32) if u[0] == 0 else (inv.reshape(lab.shape) + 1).astype(np.int32)


def table(g: T.Grid, lab: np.ndarray, sl: np.ndarray, asp: np.ndarray) -> dict:
    from scipy.ndimage import find_objects

    n = int(lab.max())
    idx = np.arange(1, n + 1)
    cnt = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    f = lambda a: (
        np.bincount(lab.ravel(), weights=a.ravel().astype(np.float64), minlength=n + 1)[1:] / np.maximum(cnt, 1)
    )  # noqa: E731
    a = np.radians(asp)
    rr, cc = np.mgrid[0 : lab.shape[0], 0 : lab.shape[1]]
    x, y = g.xy(rr, cc)
    cosl = np.cos(np.radians(sl))
    true_area = np.bincount(lab.ravel(), weights=(g.dx**2 / cosl).ravel(), minlength=n + 1)[1:]
    zmin = np.full(n + 1, np.inf)
    zmax = np.full(n + 1, -np.inf)
    np.minimum.at(zmin, lab.ravel(), g.z.ravel())
    np.maximum.at(zmax, lab.ravel(), g.z.ravel())
    objs = find_objects(lab)
    box = np.array([[o[0].start, o[0].stop, o[1].start, o[1].stop] for o in objs], np.int32)
    return {
        "id": idx.astype(np.int32),
        "cells": cnt.astype(np.int32),
        "area_m2": true_area.astype(np.float32),  # along the slope
        "slope": f(sl).astype(np.float32),
        "aspect": (np.degrees(np.arctan2(f(np.sin(a)), f(np.cos(a)))) % 360).astype(np.float32),
        "z": f(g.z).astype(np.float32),
        "zmin": zmin[1:].astype(np.float32),
        "zmax": zmax[1:].astype(np.float32),
        "x": f(x).astype(np.float64),
        "y": f(y).astype(np.float64),
        "box": box,
    }


def build(g: T.Grid) -> tuple[np.ndarray, dict]:
    """The label grid (0 outside, ids from 1) and one row per release area."""
    m, info = release_mask(g)
    lab = absorb_small(segment(g, m, info["slope"], info["aspect"]), int(MIN_M2 / g.dx**2))
    return lab, table(g, lab, info["slope"], info["aspect"])


def save(path: Path, lab: np.ndarray, tab: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, lab=lab, **{f"tab_{k}": v for k, v in tab.items()})


def load(path: Path | None = None) -> tuple[np.ndarray, dict]:
    """Release areas saved by ``save``, or by default the ones in the page's data."""
    if path is None:
        return page_data.release_areas()
    d = np.load(path)
    return d["lab"], {k[4:]: d[k] for k in d.files if k.startswith("tab_")}
