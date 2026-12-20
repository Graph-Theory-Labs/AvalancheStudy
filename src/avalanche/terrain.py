"""Grids, and the slope, aspect and ruggedness of a surface.

Grids are north-up arrays: row 0 is the north edge, and columns run east. ``Grid.xy`` and ``Grid.rc`` convert between
UTM zone 10N (EPSG:32610) and cell indices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid:
    z: np.ndarray  # float32 [ny, nx], row 0 north
    dx: float  # cell size, m
    left: float  # west edge, m
    top: float  # north edge, m

    def xy(self, r, c):
        """Cell center in UTM meters."""
        return self.left + (np.asarray(c) + 0.5) * self.dx, self.top - (np.asarray(r) + 0.5) * self.dx

    def rc(self, x, y):
        """Row and column of the cell that holds a UTM point."""
        row = np.floor((self.top - np.asarray(y)) / self.dx).astype(int)
        col = np.floor((np.asarray(x) - self.left) / self.dx).astype(int)
        return row, col


def slope_aspect(z: np.ndarray, dx: float, smooth_m: float = 0.0):
    """Slope in degrees, and the downhill direction as a compass bearing (90 means the slope faces east)."""
    if smooth_m > 0:
        from scipy.ndimage import gaussian_filter

        z = gaussian_filter(z.astype(np.float64), smooth_m / dx, mode="nearest")
    dzdr, dzdc = np.gradient(z.astype(np.float64), dx)  # rows run south, columns east
    east = -dzdc  # downhill components
    north = dzdr
    slope = np.degrees(np.arctan(np.hypot(dzdr, dzdc)))
    aspect = np.degrees(np.arctan2(east, north)) % 360.0
    return slope.astype(np.float32), aspect.astype(np.float32)


def ruggedness(z: np.ndarray, dx: float, win: int = 5) -> np.ndarray:
    """Vector ruggedness measure (Sappington and others 2007): 0 on a plane, toward 1 on broken ground."""
    from scipy.ndimage import uniform_filter

    dzdr, dzdc = np.gradient(z.astype(np.float64), dx)
    n = 1.0 / np.sqrt(1.0 + dzdr**2 + dzdc**2)
    nx, ny, nz = -dzdc * n, dzdr * n, n
    sx, sy, sz = (uniform_filter(a, win, mode="nearest") for a in (nx, ny, nz))
    return (1.0 - np.sqrt(sx**2 + sy**2 + sz**2)).astype(np.float32)
