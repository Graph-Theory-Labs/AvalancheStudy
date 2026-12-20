"""The ``avalanche`` command."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


def cmd_run(a) -> None:
    from . import atlas

    at = atlas.Atlas(depth=a.depth)
    n = len(at.tab["id"])
    if not 1 <= a.slope <= n:
        raise SystemExit(f"release areas are numbered 1 to {n:,}")
    r = dict(zip(atlas.COLS, at.run(a.slope - 1)[0], strict=True))
    end = "stopped" if r["stopped"] else "still moving"
    print(f"Release area {a.slope:,}: a {a.depth:g} m slab of {r['volume_m3']:,.0f} m3, mu {r['mu']:g}, xi {r['xi']:g}")
    print(f"  fall {r['drop_m']:.0f} m, reach {r['reach_m']:.0f} m, runout angle {r['alpha_deg']:.1f} degrees")
    print(f"  fastest {r['max_speed']:.1f} m/s, {end} after {r['duration_s']:.0f} s")
    print(f"  footprint {r['footprint_m2'] / 1e4:.1f} ha")


def cmd_case(a) -> None:
    from . import ingraham

    print("Ingraham Direct, 5 June 2010")
    print(f"  reported: crown at {ingraham.CROWN_Z:.0f} m, debris down to {ingraham.TOE_Z:.0f} m")
    print(f"  {'friction':40s} {'debris toe':>10s} {'fall':>6s} {'fastest':>9s} {'time':>6s}")
    for r in ingraham.run():
        fall = ingraham.CROWN_Z - r["lowest_point_m"]
        where = f"{r['debris_toe_m']:8.0f} m {fall:4.0f} m"
        print(f"  {r['setting']:40s} {where} {r['max_speed_m_s']:5.1f} m/s {r['duration_s']:4.0f} s")


def cmd_areas(a) -> None:
    from . import page_data, release_areas

    lab, tab = release_areas.build(page_data.surface())
    release_areas.save(a.out, lab, tab)
    print(f"{len(tab['id']):,} release areas, {tab['area_m2'].sum() / 1e6:.0f} km2 along the slope")
    stored, _ = page_data.release_areas()
    print("the same as the page's" if np.array_equal(lab, stored) else "different from the page's")
    print("wrote", a.out)


def cmd_atlas(a) -> None:
    from . import atlas

    at = atlas.Atlas(areas=a.areas, depth=a.depth)
    n = len(at.tab["id"])
    ks = np.arange(n) if not a.sample else np.unique(np.linspace(0, n - 1, a.sample).astype(int))
    res = atlas.run_many(at, ks, a.workers)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **res)
    c = {k: res["stats"][:, i] for i, k in enumerate(atlas.COLS)}
    print(
        f"{c['seconds'].sum() / 3600:.2f} core-hours; {int((c['stopped'] == 0).sum())} still moving at the time limit"
    )
    cell_km2 = at.g.dx**2 / 1e6
    reached = np.unique(res["idx"]).size * cell_km2
    released = np.bincount(at.lab.ravel())[at.tab["id"][ks]].sum() * cell_km2
    print(f"{reached:.0f} km2 reached in all, from release areas covering {released:.0f} km2 on the map")
    print("10th, 50th and 90th percentiles:")
    for k, unit in (
        ("drop_m", "m fall"),
        ("reach_m", "m reach"),
        ("alpha_deg", "degrees runout angle"),
        ("max_speed", "m/s"),
    ):
        print("  " + ", ".join(f"{v:.0f}" for v in np.percentile(c[k], [10, 50, 90])), unit)
    if a.areas is None and a.depth == 1.0:
        worst = atlas.compare_with_page(res)
        name = max(worst, key=worst.get)
        print(f"largest difference from the page's stored results: {100 * worst[name]:.3g}% ({name})")
    print("wrote", a.out)


def cmd_export(a) -> None:
    from . import page_data, release_areas

    lab, tab = release_areas.load(a.areas)
    page_data.write_release_areas(lab, tab, dict(np.load(a.atlas)), a.out)
    print("wrote labels.bin.gz, slopes.bin.gz and manifest.json to", a.out)


def main() -> None:
    from .page_data import OUT, PAGE

    p = argparse.ArgumentParser(prog="avalanche", description="Run avalanches on Mount Rainier's terrain.")
    sub = p.add_subparsers(required=True, metavar="command")

    s = sub.add_parser("run", help="run one release area and print where it went")
    s.add_argument("slope", type=int, help="the release area's number, from 1")
    s.add_argument("--depth", type=float, default=1.0, help="slab thickness normal to the slope, m (default 1)")
    s.set_defaults(f=cmd_run)

    s = sub.add_parser("case", help="re-run the Ingraham Direct avalanche of 5 June 2010")
    s.set_defaults(f=cmd_case)

    s = sub.add_parser("release-areas", help="find the release areas from the terrain and the tree cover")
    s.add_argument("--out", type=Path, default=OUT / "release_areas.npz")
    s.set_defaults(f=cmd_areas)

    s = sub.add_parser("atlas", help="run an avalanche from every release area")
    s.add_argument("--depth", type=float, default=1.0, help="slab thickness normal to the slope, m (default 1)")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    s.add_argument("--sample", type=int, default=0, help="run only this many release areas, spread over the list")
    s.add_argument("--areas", type=Path, help="release areas from 'release-areas' (default: the page's)")
    s.add_argument("--out", type=Path, default=OUT / "atlas.npz")
    s.set_defaults(f=cmd_atlas)

    s = sub.add_parser("export", help="write release areas and atlas results into the page's data")
    s.add_argument("--areas", type=Path, default=OUT / "release_areas.npz")
    s.add_argument("--atlas", type=Path, default=OUT / "atlas.npz")
    s.add_argument("--out", type=Path, default=PAGE)
    s.set_defaults(f=cmd_export)

    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
