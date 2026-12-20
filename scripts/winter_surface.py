"""Build the 5 m winter surface of the 2010 Ingraham Direct case from the 2022 lidar.

    uv run --group lidar python scripts/winter_surface.py rainier_2022_dtm.tif [--write]

The lidar was flown in late summer, when crevasses are open. In June they are mostly bridged and drifted over, so a gray
closing fills every hollow narrower than 20 m without raising the ridges, and the result is averaged to 5 m.

The input is a GeoTIFF of the bare-earth surface at 1 m in UTM zone 10N, cut from the "Rainier Wali 2022" project at
https://lidarportal.dnr.wa.gov (dataset 1693). Its window must line up with the one used here, whose northwest corner
is at 589271.894 m east, 5194855.958 m north. Without --write, the script compares its surface and slab with the ones
in the page's data and changes nothing.
"""

from __future__ import annotations

import argparse

import numpy as np
import rasterio
from scipy.ndimage import grey_closing

from avalanche import ingraham, page_data
from avalanche.terrain import Grid

CLOSE_M = 20.0
HALF = 320  # cells of 5 m kept on each side of the crown


def winter_surface(z: np.ndarray, left: float, top: float) -> Grid:
    """``z`` is the 1 m surface. Returns the closed surface averaged to 5 m."""
    ny, nx = (z.shape[0] // 10) * 10, (z.shape[1] // 10) * 10
    z2 = z[:ny, :nx].reshape(ny // 2, 2, nx // 2, 2).mean(axis=(1, 3))  # close at 2 m, to keep it quick
    k = max(3, round(CLOSE_M / 2.0) | 1)
    closed = grey_closing(z2, size=(k, k))
    z1 = np.repeat(np.repeat(closed, 2, axis=0), 2, axis=1)  # back through a 1 m copy to whole 5 m boxes
    return Grid(z1.reshape(ny // 5, 5, nx // 5, 5).mean(axis=(1, 3)).astype(np.float32), 5.0, left, top)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("lidar", help="GeoTIFF of the 1 m bare-earth surface")
    p.add_argument("--write", action="store_true", help="replace the files in app/public/data/cases/")
    a = p.parse_args()
    with rasterio.open(a.lidar) as d:
        if d.crs.to_epsg() != 32610 or d.res != (1.0, 1.0):
            raise SystemExit(f"expected 1 m cells in EPSG:32610, got {d.res} in {d.crs}")
        g = winter_surface(d.read(1).astype(np.float32), float(d.bounds.left), float(d.bounds.top))
    crown = ingraham.crown_point(g)
    h0, origin = ingraham.slab(g, crown)
    r0, c0 = crown[0] - HALF, crown[1] - HALF
    crop = np.ascontiguousarray(g.z[r0 : r0 + 2 * HALF, c0 : c0 + 2 * HALF])
    if crop.shape != (2 * HALF, 2 * HALF) or np.isnan(crop).any():
        raise SystemExit("the lidar doesn't cover the 3.2 km square around the crown")

    stored, stored_h0, case = page_data.case("ingraham2010")
    same = np.array_equal(crop, stored.z) and np.array_equal(h0, stored_h0)
    same &= [origin[0] - r0, origin[1] - c0] == case["h0_origin_in_crop"]
    print("the surface and the slab are", "the same as" if same else "different from", "the page's")
    if a.write:
        page_data.write_gz(page_data.PAGE / case["crop_file"], page_data.shuffled(crop))
        page_data.write_gz(page_data.PAGE / case["h0_file"], np.ascontiguousarray(h0, "<f4").tobytes())
        print("wrote", case["crop_file"], "and", case["h0_file"])


if __name__ == "__main__":
    main()
