"""One simulated avalanche from every release area.

Each area lets go as a slab of one thickness, measured normal to the slope, and the solver runs it to rest on the 10 m
surface. Every run is alone on the mountain, so paths never merge. This answers "if this slope let go, where would it
run?" and nothing about when a slope is likely to.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")  # the atlas runs one avalanche per process

import numba
import numpy as np

from . import flow, page_data, release_areas

FOOT_MIN = 0.10  # m: thinner than this doesn't count as reached

# Voellmy friction (mu, xi) by release volume: the "frequent" and "extreme" sets of Bühler and others 2018 (NHESS 18,
# 3235, Table 4). The frequent set equals RAMMS's table for open slopes above 1,500 m at a 10-year return period. The
# 50 Pa of cohesion is from Bühler and others 2022 (NHESS 22, 1825). Nothing is tuned.
COHESION_PA = 50.0
FREQUENT = ((5e3, 0.29, 1500.0), (25e3, 0.26, 2000.0), (60e3, 0.225, 2500.0), (float("inf"), 0.18, 3000.0))
EXTREME = ((5e3, 0.275, 1500.0), (25e3, 0.235, 2000.0), (60e3, 0.195, 2500.0), (float("inf"), 0.155, 3000.0))

COLS = (
    "k", "volume_m3", "mu", "xi", "drop_m", "reach_m", "far_m", "alpha_deg", "max_speed",
    "duration_s", "steps", "left", "stopped", "mass_kept", "footprint_m2", "seconds",
)  # fmt: skip


def friction(volume_m3: float, table=FREQUENT) -> tuple[float, float, float]:
    """(mu, xi, cohesion in Pa) for a release of this volume."""
    for limit, mu, xi in table:
        if volume_m3 < limit:
            return mu, xi, COHESION_PA
    raise ValueError(volume_m3)


class Atlas:
    """Everything a run needs: the surface, the release areas and the settings shared by every run."""

    def __init__(self, areas: Path | None = None, depth: float = 1.0, t_max: float = 600.0, fixed=None):
        self.g = page_data.surface()
        self.lab, self.tab = release_areas.load(areas)
        self.ter = flow.Terrain.from_dem(self.g.z, self.g.dx, curvature_sigma_m=20.0)
        self.cos = self.ter.cos_slope.astype(np.float32)
        self.depth, self.t_max, self.fixed = depth, t_max, fixed

    def release_patch(self, k: int):
        """Vertical thickness (m) of the slab over release area row ``k``, and the patch's top-left cell."""
        r0, r1, c0, c1 = (int(v) for v in self.tab["box"][k])
        m = self.lab[r0:r1, c0:c1] == self.tab["id"][k]
        return np.where(m, self.depth / self.cos[r0:r1, c0:c1], 0.0).astype(np.float32), (r0, c0)

    def run(self, k: int):
        """Run release area row ``k``. Returns its numbers (``COLS``), the cells reached, and the fields there."""
        t0 = time.time()
        g = self.g
        h0, origin = self.release_patch(k)
        vol = float(h0.sum()) * g.dx**2
        mu, xi, coh = self.fixed or friction(vol)
        r = flow.simulate(self.ter, h0, mu=mu, xi=xi, cohesion_pa=coh, t_max=self.t_max, stop_frac=0.05, origin=origin)
        foot = r.peak_h >= FOOT_MIN
        rr, cc = np.nonzero(foot)
        rows, cols = rr + r.i0, cc + r.j0
        z = g.z[rows, cols]
        # the highest released cell and the lowest cell reached
        rel = np.nonzero(h0 > 0)
        z_rel = g.z[rel[0] + origin[0], rel[1] + origin[1]]
        top = int(z_rel.argmax())
        ti, tj = rel[0][top] + origin[0], rel[1][top] + origin[1]
        low = int(z.argmin())
        reach = float(np.hypot(rows[low] - ti, cols[low] - tj)) * g.dx
        drop = float(z_rel[top] - z[low])
        stats = (
            k, vol, mu, xi, drop, reach,
            float(np.hypot(rows - ti, cols - tj).max()) * g.dx,
            float(np.degrees(np.arctan2(drop, max(reach, 1.0)))),
            r.max_speed, r.t, r.steps, int(r.left_domain), int(r.stopped),
            r.volume / max(r.volume0, 1e-9),
            float(foot.sum()) * g.dx**2,
            time.time() - t0,
        )  # fmt: skip
        idx = (rows.astype(np.int64) * g.z.shape[1] + cols).astype(np.uint32)
        fields = (a[rr, cc].astype(np.float16) for a in (r.peak_h, r.peak_u, r.h))
        return stats, idx, *fields


_atlas: Atlas | None = None  # shared with the worker processes by fork


def _run(k: int):
    return _atlas.run(k)


def _threads_started() -> bool:
    try:
        numba.threading_layer()
    except ValueError:
        return False
    return True


def run_many(atlas: Atlas, ks: np.ndarray, workers: int, progress=print) -> dict:
    """Run release area rows ``ks`` in ``workers`` processes, or in this one if ``workers`` is 1.

    Worker processes are forked, and a fork hangs once this process has used the solver's threads.
    """
    global _atlas
    if workers > 1 and _threads_started():
        raise RuntimeError("the solver has already run in this process: use workers=1, or start the atlas first")
    _atlas = atlas
    ks = ks[np.argsort(-atlas.tab["zmax"][ks])]  # the highest take longest, so the pool ends on short runs
    t0 = time.time()
    done = []
    pool = mp.get_context("fork").Pool(workers) if workers > 1 else None
    try:
        results = pool.imap_unordered(_run, ks.tolist(), chunksize=2) if pool else map(_run, ks.tolist())
        for i, res in enumerate(results, start=1):
            done.append(res)
            if i % 1000 == 0 or i == len(ks):
                progress(f"{i:,} of {len(ks):,} avalanches, {time.time() - t0:.0f} s")
    finally:
        if pool:
            pool.terminate()
    stats, idx, peak_h, peak_u, deposit = zip(*done, strict=True)
    return {
        "stats": np.array(stats, np.float64),
        "cols": np.array(COLS),
        "ptr": np.cumsum([0, *map(len, idx)]),
        "idx": np.concatenate(idx),
        "peak_h": np.concatenate(peak_h),
        "peak_u": np.concatenate(peak_u),
        "deposit": np.concatenate(deposit),
        "depth": atlas.depth,
    }


def compare_with_page(a: dict) -> dict[str, float]:
    """The largest difference of each number from the results stored in the page's data, as a share of them."""
    stored = page_data.slopes()
    k = a["stats"][:, 0].astype(np.int64)
    out = {}
    for c in page_data.STORED:
        ref = stored[f"atlas_{c}"][k].astype(np.float64)
        got = a["stats"][:, COLS.index(c)].astype(np.float32)
        out[c] = float((np.abs(got - ref) / np.maximum(np.abs(ref), 1e-9)).max())
    return out
