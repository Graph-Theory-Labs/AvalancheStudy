"""The Ingraham Direct avalanche of 5 June 2010, re-run on a 5 m winter surface.

The National Park Service account gives the crown's height, the slab's width and depth, and the height the debris
reached. It doesn't say where along the headwall the slab was or how long it was down the slope, so those are assumed.
The slab is a rectangle on the map, laid down the fall line from the crown. No setting is fitted to the result.
"""

from __future__ import annotations

import numpy as np

from . import atlas, flow, page_data
from .terrain import Grid, slope_aspect

CROWN_Z = 3810.0  # 12,500 ft
TOE_Z = 3414.0  # 11,200 ft
WIDTH_M = 140.0  # reported as 100 to 200 yards: 91 to 183 m
DEPTH_M = 1.5  # reported as one to two meters
LENGTH_M = 100.0  # assumed
# assumed: where the 3,810 m contour crosses a smooth 150 m stretch of 33 to 40 degree snow on the headwall
NEAR = (595625.0, 5188975.0)

PUBLISHED = "published Swiss values, cohesion 50 Pa"


def settings(volume_m3: float) -> list[tuple[str, float, float, float]]:
    """(label, mu, xi, cohesion in Pa): the published values for this volume, then a spread around them."""
    mu, xi, coh = atlas.friction(volume_m3)
    mu300, xi300, _ = atlas.friction(volume_m3, atlas.EXTREME)
    return [
        (PUBLISHED, mu, xi, coh),
        ("published, no cohesion", mu, xi, 0.0),
        ("published 300-year values, 50 Pa", mu300, xi300, coh),
        ("dry friction 0.20", 0.20, 2000.0, 0.0),
        ("dry friction 0.30", 0.30, 1500.0, 0.0),
        ("0.26 with cohesion 100 Pa", 0.26, 1750.0, 100.0),
        ("0.30 with cohesion 300 Pa", 0.30, 1500.0, 300.0),
    ]


def crown_point(g: Grid, near: tuple[float, float] = NEAR, crown_z: float = CROWN_Z) -> tuple[int, int]:
    """The cell at the crown's height closest to ``near``."""
    r0, c0 = g.rc(*near)
    w = 60
    sub = g.z[r0 - w : r0 + w, c0 - w : c0 + w]
    rr, cc = np.mgrid[-w:w, -w:w]
    ok = np.abs(sub - crown_z) < 3.0
    i = int(np.where(ok, np.hypot(rr, cc), np.inf).argmin())
    return int(r0 - w + i // (2 * w)), int(c0 - w + i % (2 * w))


def slab(g: Grid, crown: tuple[int, int], width_m: float = WIDTH_M, len_m: float = LENGTH_M, depth_m: float = DEPTH_M):
    """Vertical thickness (m) of a slab ``depth_m`` thick normal to the slope, and its top-left cell."""
    sl, asp = slope_aspect(g.z, g.dx, smooth_m=max(30.0, 0.7 * width_m))
    r0, c0 = crown
    a = np.radians(float(asp[r0, c0]))
    de, dn = np.sin(a), np.cos(a)  # downhill unit vector (east, north)
    lh = len_m * np.cos(np.radians(float(sl[r0, c0])))
    w = int((max(width_m, lh) + 20) / g.dx)
    rr, cc = np.mgrid[r0 - w : r0 + w + 1, c0 - w : c0 + w + 1]
    e = (cc - c0) * g.dx
    n = -(rr - r0) * g.dx
    along = e * de + n * dn
    across = -e * dn + n * de
    m = (along >= -0.5 * g.dx) & (along <= lh) & (np.abs(across) <= width_m / 2)
    steep = slope_aspect(g.z, g.dx)[0][r0 - w : r0 + w + 1, c0 - w : c0 + w + 1]
    return np.where(m, depth_m / np.cos(np.radians(steep)), 0.0).astype(np.float32), (r0 - w, c0 - w)


def measure(g: Grid, r: flow.Result) -> dict:
    """Where a run stopped, and how fast it went."""
    z = g.z[r.i0 : r.i1, r.j0 : r.j1]
    debris = r.h >= 0.3  # m
    return {
        "lowest_point_m": float(z[r.peak_h >= atlas.FOOT_MIN].min()),
        "debris_toe_m": float(z[debris].min()) if debris.any() else float("nan"),
        "max_speed_m_s": r.max_speed,
        "duration_s": r.t,
        "stopped": r.stopped,
    }


def run() -> list[dict]:
    """Run the slab with each friction setting and measure the result."""
    g, h0, c = page_data.case("ingraham2010")
    ter = flow.Terrain.from_dem(g.z, g.dx, curvature_sigma_m=20.0)
    vol = float(h0.sum() * g.dx**2)
    rows = []
    for label, mu, xi, coh in settings(vol):
        r = flow.simulate(
            ter, h0, mu=mu, xi=xi, cohesion_pa=coh, stop_frac=0.05, origin=tuple(c["h0_origin_in_crop"]), margin=60
        )
        rows.append({"setting": label, "mu": mu, "xi": xi, "cohesion_pa": coh, **measure(g, r)})
    return rows
