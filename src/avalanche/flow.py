"""Dense-flow avalanche solver: depth-averaged Voellmy flow over real terrain.

A finite-volume scheme on the terrain's own horizontal grid. The unknowns are the flow's vertical
thickness ``h`` (m) and its horizontal discharge ``qx, qy`` (m2/s), so mass per unit map area is
exactly ``rho * h`` and no curvilinear mesh is needed.

Equations (a Savage-Hutter layer written in map coordinates; b = bed height, c2 = cos^2 of the
slope angle = 1 / (1 + |grad b|^2)):

    dh/dt + div q = 0
    dq/dt + div(q q / h) + div(0.5 * G * h^2) = -geff * c2 * h * grad b - friction

- ``G = g c2 (I - c2 grad b grad b^T)`` is the thickness-gradient ("pressure") tensor: pressure is
  hydrostatic normal to the bed, so on a slope it pushes less along the fall line (cos^4) than
  along the contour (cos^2).
- ``geff = g + u^T H u`` adds the centripetal load where the bed curves under the flow (H is the
  bed's Hessian, taken from a smoothed surface). It is clamped to [0, GEFF_MAX * g]; zero means
  the flow has left the bed.
- Friction is Voellmy's: a dry part ``mu * N`` and a speed-squared part ``g |U|^2 / (xi h_n)``,
  with N the normal load per unit mass, U the full along-bed velocity and h_n = h * cos(slope) the
  thickness normal to the bed. It is applied implicitly, so a flow can stop exactly and a deposit
  on ground flatter than atan(mu) stays put.

Numerics: MUSCL (minmod) reconstruction of h, u, v; Rusanov fluxes; Heun's two-stage time step;
friction by operator splitting. Faces between two cells at rest get no numerical diffusion, so
deposits don't creep. Thickness below ``H_DRY`` carries no momentum.

The solver has no snow layers, entrainment or powder cloud. tests/test_flow.py checks it against exact answers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

G0 = 9.81
H_DRY = 1e-4  # m of vertical thickness below which a cell carries no momentum (the film left on the track)
GEFF_MAX = 3.0  # cap on the centripetal load, in units of g
CFL = 0.35
H_BOX = 5e-5  # m; the active box follows cells thicker than this


@dataclass
class Terrain:
    """Bed and the geometry terms the solver needs, all float32 arrays [ny, nx]; row 0 is y = 0."""

    b: np.ndarray
    dx: float
    bx: np.ndarray = field(default=None)
    by: np.ndarray = field(default=None)
    bxx: np.ndarray = field(default=None)
    bxy: np.ndarray = field(default=None)
    byy: np.ndarray = field(default=None)

    @classmethod
    def from_dem(cls, b: np.ndarray, dx: float, curvature_sigma_m: float = 20.0, curvature: bool = True) -> Terrain:
        """Gradients from the bed itself; second derivatives from the bed smoothed at ``curvature_sigma_m``."""
        from scipy.ndimage import gaussian_filter

        b = np.ascontiguousarray(b, dtype=np.float64)
        by, bx = np.gradient(b, dx)
        if curvature:
            bs = gaussian_filter(b, curvature_sigma_m / dx, mode="nearest") if curvature_sigma_m > 0 else b
            sy, sx = np.gradient(bs, dx)
            bxy, bxx = np.gradient(sx, dx)
            byy, _ = np.gradient(sy, dx)
        else:
            bxx = np.zeros_like(b)
            bxy = np.zeros_like(b)
            byy = np.zeros_like(b)
        f = lambda a: np.ascontiguousarray(a, dtype=np.float32)  # noqa: E731
        return cls(f(b), float(dx), f(bx), f(by), f(bxx), f(bxy), f(byy))

    def window(self, i0: int, i1: int, j0: int, j1: int) -> Terrain:
        s = (slice(i0, i1), slice(j0, j1))
        c = np.ascontiguousarray
        return Terrain(
            c(self.b[s]), self.dx, c(self.bx[s]), c(self.by[s]), c(self.bxx[s]), c(self.bxy[s]), c(self.byy[s])
        )

    @property
    def cos_slope(self) -> np.ndarray:
        return 1.0 / np.sqrt(1.0 + self.bx.astype(np.float64) ** 2 + self.by.astype(np.float64) ** 2)


@njit(cache=True, inline="always")
def _minmod(a, b):
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


@njit(cache=True, parallel=True, fastmath=False)
def _rhs(
    h, qx, qy, bx, by, bxx, bxy, byy, dx, i0, i1, j0, j1, order, rh, rqx, rqy, fxh, fxu, fxv, fyh, fyu, fyv, rowmax
):
    """Flux divergence plus gravity for rows i0..i1-1, cols j0..j1-1. Returns the largest wave speed.

    Faces: fx*[i, j] is the flux through the face between (i, j-1) and (i, j); fy*[i, j] between
    (i-1, j) and (i, j). The caller keeps a margin of at least 2 dry cells inside the arrays.
    """
    for i in range(i0, i1 + 1):
        rowmax[i] = 0.0
    # x-faces
    for i in prange(i0, i1):
        arow = 0.0
        for j in range(j0, j1 + 1):
            jl = j - 1
            hl = h[i, jl]
            hr = h[i, j]
            if hl <= 0.0 and hr <= 0.0:
                fxh[i, j] = 0.0
                fxu[i, j] = 0.0
                fxv[i, j] = 0.0
                continue
            ul = qx[i, jl] / hl if hl > H_DRY else 0.0
            vl = qy[i, jl] / hl if hl > H_DRY else 0.0
            ur = qx[i, j] / hr if hr > H_DRY else 0.0
            vr = qy[i, j] / hr if hr > H_DRY else 0.0
            ml = ul != 0.0 or vl != 0.0
            mr = ur != 0.0 or vr != 0.0
            hL, uL, vL, hR, uR, vR = hl, ul, vl, hr, ur, vr
            if order == 2:
                hll = h[i, jl - 1]
                hrr = h[i, j + 1]
                ull = qx[i, jl - 1] / hll if hll > H_DRY else 0.0
                vll = qy[i, jl - 1] / hll if hll > H_DRY else 0.0
                urr = qx[i, j + 1] / hrr if hrr > H_DRY else 0.0
                vrr = qy[i, j + 1] / hrr if hrr > H_DRY else 0.0
                hL = hl + 0.5 * _minmod(hl - hll, hr - hl)
                hR = hr - 0.5 * _minmod(hr - hl, hrr - hr)
                if hl > H_DRY:
                    uL = ul + 0.5 * _minmod(ul - ull, ur - ul)
                    vL = vl + 0.5 * _minmod(vl - vll, vr - vl)
                if hr > H_DRY:
                    uR = ur - 0.5 * _minmod(ur - ul, urr - ur)
                    vR = vr - 0.5 * _minmod(vr - vl, vrr - vr)
            sx = 0.5 * (bx[i, jl] + bx[i, j])
            sy = 0.5 * (by[i, jl] + by[i, j])
            c2 = 1.0 / (1.0 + sx * sx + sy * sy)
            gxx = G0 * c2 * (1.0 - c2 * sx * sx)
            gxy = -G0 * c2 * c2 * sx * sy
            cl = math.sqrt(gxx * hL) if hL > 0.0 else 0.0
            cr = math.sqrt(gxx * hR) if hR > 0.0 else 0.0
            if ml or mr:
                a = max(abs(uL) + cl, abs(uR) + cr)
            else:
                a = 0.0  # both cells at rest: no numerical diffusion, the deposit keeps its shape
            fh = 0.5 * (hL * uL + hR * uR) - 0.5 * a * (hR - hL)
            fu = 0.5 * (hL * uL * uL + hR * uR * uR) + 0.25 * gxx * (hL * hL + hR * hR) - 0.5 * a * (hR * uR - hL * uL)
            fv = 0.5 * (hL * uL * vL + hR * uR * vR) + 0.25 * gxy * (hL * hL + hR * hR) - 0.5 * a * (hR * vR - hL * vL)
            fxh[i, j] = fh
            fxu[i, j] = fu
            fxv[i, j] = fv
            if a > arow:
                arow = a
        rowmax[i] = arow
    # y-faces
    for i in prange(i0, i1 + 1):
        arow = rowmax[i]
        il = i - 1
        for j in range(j0, j1):
            hl = h[il, j]
            hr = h[i, j]
            if hl <= 0.0 and hr <= 0.0:
                fyh[i, j] = 0.0
                fyu[i, j] = 0.0
                fyv[i, j] = 0.0
                continue
            ul = qx[il, j] / hl if hl > H_DRY else 0.0
            vl = qy[il, j] / hl if hl > H_DRY else 0.0
            ur = qx[i, j] / hr if hr > H_DRY else 0.0
            vr = qy[i, j] / hr if hr > H_DRY else 0.0
            ml = ul != 0.0 or vl != 0.0
            mr = ur != 0.0 or vr != 0.0
            hL, uL, vL, hR, uR, vR = hl, ul, vl, hr, ur, vr
            if order == 2:
                hll = h[il - 1, j]
                hrr = h[i + 1, j]
                ull = qx[il - 1, j] / hll if hll > H_DRY else 0.0
                vll = qy[il - 1, j] / hll if hll > H_DRY else 0.0
                urr = qx[i + 1, j] / hrr if hrr > H_DRY else 0.0
                vrr = qy[i + 1, j] / hrr if hrr > H_DRY else 0.0
                hL = hl + 0.5 * _minmod(hl - hll, hr - hl)
                hR = hr - 0.5 * _minmod(hr - hl, hrr - hr)
                if hl > H_DRY:
                    uL = ul + 0.5 * _minmod(ul - ull, ur - ul)
                    vL = vl + 0.5 * _minmod(vl - vll, vr - vl)
                if hr > H_DRY:
                    uR = ur - 0.5 * _minmod(ur - ul, urr - ur)
                    vR = vr - 0.5 * _minmod(vr - vl, vrr - vr)
            sx = 0.5 * (bx[il, j] + bx[i, j])
            sy = 0.5 * (by[il, j] + by[i, j])
            c2 = 1.0 / (1.0 + sx * sx + sy * sy)
            gyy = G0 * c2 * (1.0 - c2 * sy * sy)
            gxy = -G0 * c2 * c2 * sx * sy
            cl = math.sqrt(gyy * hL) if hL > 0.0 else 0.0
            cr = math.sqrt(gyy * hR) if hR > 0.0 else 0.0
            if ml or mr:
                a = max(abs(vL) + cl, abs(vR) + cr)
            else:
                a = 0.0
            fh = 0.5 * (hL * vL + hR * vR) - 0.5 * a * (hR - hL)
            fu = 0.5 * (hL * uL * vL + hR * uR * vR) + 0.25 * gxy * (hL * hL + hR * hR) - 0.5 * a * (hR * uR - hL * uL)
            fv = 0.5 * (hL * vL * vL + hR * vR * vR) + 0.25 * gyy * (hL * hL + hR * hR) - 0.5 * a * (hR * vR - hL * vL)
            fyh[i, j] = fh
            fyu[i, j] = fu
            fyv[i, j] = fv
            if a > arow:
                arow = a
        rowmax[i] = arow
    amax = 0.0
    for i in range(i0, i1 + 1):
        if rowmax[i] > amax:
            amax = rowmax[i]
    inv = 1.0 / dx
    for i in prange(i0, i1):
        for j in range(j0, j1):
            dh = -(fxh[i, j + 1] - fxh[i, j] + fyh[i + 1, j] - fyh[i, j]) * inv
            du = -(fxu[i, j + 1] - fxu[i, j] + fyu[i + 1, j] - fyu[i, j]) * inv
            dv = -(fxv[i, j + 1] - fxv[i, j] + fyv[i + 1, j] - fyv[i, j]) * inv
            hh = h[i, j]
            if hh > H_DRY:
                sx = bx[i, j]
                sy = by[i, j]
                c2 = 1.0 / (1.0 + sx * sx + sy * sy)
                u = qx[i, j] / hh
                v = qy[i, j] / hh
                geff = G0 + u * u * bxx[i, j] + 2.0 * u * v * bxy[i, j] + v * v * byy[i, j]
                if geff < 0.0:
                    geff = 0.0
                elif geff > GEFF_MAX * G0:
                    geff = GEFF_MAX * G0
                du -= geff * c2 * hh * sx
                dv -= geff * c2 * hh * sy
            rh[i, j] = dh
            rqx[i, j] = du
            rqy[i, j] = dv
    return amax


@njit(cache=True, inline="always")
def _friction(u, v, hn, sx, sy, hxx, hxy, hyy, dt, mu, xi, coh):
    """Voellmy friction over dt, implicit in the speed. Returns (factor on u and v, along-bed speed after).

    ``coh`` is cohesion over density, N0 / rho (m2/s2). It adds RAMMS's yield term
    (1 - mu) N0 (1 - exp(-N / N0)) to the dry friction (Bartelt and others 2015), which matters
    only where the flow is thin: it lets a thinning sheet stop on ground steeper than atan(mu).
    """
    s = math.sqrt(u * u + v * v)
    if s <= 0.0:
        return 0.0, 0.0
    c2 = 1.0 / (1.0 + sx * sx + sy * sy)
    c = math.sqrt(c2)
    w = (sx * u + sy * v) / s  # vertical speed per unit horizontal speed
    r = math.sqrt(1.0 + w * w)  # along-bed speed per unit horizontal speed
    geff = G0 + u * u * hxx + 2.0 * u * v * hxy + v * v * hyy
    if geff < 0.0:
        geff = 0.0
    elif geff > GEFF_MAX * G0:
        geff = GEFF_MAX * G0
    nload = geff * c
    dry = mu * nload
    if coh > 0.0:
        hnorm = hn * c
        dry += (1.0 - mu) * (coh / hnorm) * (1.0 - math.exp(-hnorm * nload / coh))
    bb = s - dt * dry / r
    if bb <= 0.0:
        return 0.0, 0.0
    if xi > 0.0:
        aa = dt * G0 * r / (xi * hn * c)
        snew = (-1.0 + math.sqrt(1.0 + 4.0 * aa * bb)) / (2.0 * aa)
    else:
        snew = bb
    return snew / s, snew * r


@njit(cache=True, parallel=True)
def _advance(
    h,
    qx,
    qy,
    ho,
    qxo,
    qyo,
    rh,
    rqx,
    rqy,
    r2h,
    r2qx,
    r2qy,
    bx,
    by,
    bxx,
    bxy,
    byy,
    dt,
    mu,
    xi,
    coh,
    i0,
    i1,
    j0,
    j1,
    stage,
    rowmax,
):
    """Write (ho, qxo, qyo) = friction(U + dt R) for stage 1, or friction(U + dt/2 (R + R2)) for stage 2.

    Friction is applied in both stages so that a cell at rest stays exactly at rest in the
    predictor too. Returns summed along-bed momentum (m3/s per unit cell area), summed thickness,
    and the largest along-bed speed where the flow is over 5 cm thick.
    """
    mom = 0.0
    vol = 0.0
    w1 = 1.0 if stage == 1 else 0.5
    w2 = 0.0 if stage == 1 else 0.5
    for i in prange(i0, i1):
        um = 0.0
        for j in range(j0, j1):
            hn = h[i, j] + dt * (w1 * rh[i, j] + w2 * r2h[i, j])
            if hn < 0.0:
                hn = 0.0
            if hn <= H_DRY:
                ho[i, j] = hn
                qxo[i, j] = 0.0
                qyo[i, j] = 0.0
                vol += hn
                continue
            u = (qx[i, j] + dt * (w1 * rqx[i, j] + w2 * r2qx[i, j])) / hn
            v = (qy[i, j] + dt * (w1 * rqy[i, j] + w2 * r2qy[i, j])) / hn
            f, sp = _friction(u, v, hn, bx[i, j], by[i, j], bxx[i, j], bxy[i, j], byy[i, j], dt, mu, xi, coh)
            ho[i, j] = hn
            qxo[i, j] = hn * u * f
            qyo[i, j] = hn * v * f
            mom += hn * sp
            vol += hn
            if sp > um and hn > 0.05:
                um = sp
        rowmax[i] = um
    umax = 0.0
    for i in range(i0, i1):
        if rowmax[i] > umax:
            umax = rowmax[i]
    return mom, vol, umax


@njit(cache=True)
def _wet_box(h, i0, i1, j0, j1, thr):
    a0 = i1
    a1 = i0 - 1
    b0 = j1
    b1 = j0 - 1
    for i in range(i0, i1):
        for j in range(j0, j1):
            if h[i, j] > thr:
                if i < a0:
                    a0 = i
                if i > a1:
                    a1 = i
                if j < b0:
                    b0 = j
                if j > b1:
                    b1 = j
    return a0, a1, b0, b1


@njit(cache=True, parallel=True)
def _peaks(h, qx, qy, bx, by, pk_h, pk_u, t_arr, t, i0, i1, j0, j1):
    for i in prange(i0, i1):
        for j in range(j0, j1):
            hh = h[i, j]
            if hh > 0.05:
                if hh > pk_h[i, j]:
                    pk_h[i, j] = hh
                u = qx[i, j] / hh
                v = qy[i, j] / hh
                w = bx[i, j] * u + by[i, j] * v
                sp = math.sqrt(u * u + v * v + w * w)
                if sp > pk_u[i, j]:
                    pk_u[i, j] = sp
                if t_arr[i, j] < 0.0 and sp > 0.5:
                    t_arr[i, j] = t


@dataclass
class Result:
    """Fields cover the window [i0:i1, j0:j1] of the terrain the run ended in."""

    i0: int
    i1: int
    j0: int
    j1: int
    h: np.ndarray  # final vertical thickness, m
    peak_h: np.ndarray  # largest thickness seen, m
    peak_u: np.ndarray  # largest along-bed speed seen where the flow was over 5 cm, m/s
    arrival: np.ndarray  # time the moving flow first arrived, s (-1 where it never did)
    t: float
    steps: int
    volume0: float
    volume: float
    left_domain: bool
    stopped: bool
    max_speed: float
    frames: list  # (t, i0, i1, j0, j1, h, qx, qy) in terrain indices
    history: list  # (t, momentum m4/s, volume m3, max speed m/s)

    def full(self, name: str, shape: tuple[int, int], fill: float = 0.0) -> np.ndarray:
        out = np.full(shape, fill, np.float32)
        out[self.i0 : self.i1, self.j0 : self.j1] = getattr(self, name)
        return out


PAD = 3  # dry cells kept around the active box (the scheme reads two cells each side)
STATE = ("h", "qx", "qy", "pk_h", "pk_u", "t_arr")
TERR = ("bx", "by", "bxx", "bxy", "byy")


class _Window:
    """The solver's arrays over a window of the terrain; grows when the flow nears its edge."""

    def __init__(self, ter: Terrain, i0: int, i1: int, j0: int, j1: int):
        self.ter = ter
        self.NY, self.NX = ter.b.shape
        self.i0, self.i1, self.j0, self.j1 = max(0, i0), min(self.NY, i1), max(0, j0), min(self.NX, j1)
        self._alloc()
        for k in ("h", "qx", "qy", "pk_h", "pk_u"):
            setattr(self, k, np.zeros((self.ny, self.nx), np.float32))
        self.t_arr = np.full((self.ny, self.nx), -1.0, np.float32)

    def _alloc(self):
        self.ny, self.nx = self.i1 - self.i0, self.j1 - self.j0
        sl = (slice(self.i0, self.i1), slice(self.j0, self.j1))
        for k in TERR:
            setattr(self, k, np.ascontiguousarray(getattr(self.ter, k)[sl]))
        z = lambda *sh: np.zeros(sh, np.float32)  # noqa: E731
        ny, nx = self.ny, self.nx
        self.h1, self.qx1, self.qy1 = z(ny, nx), z(ny, nx), z(ny, nx)
        self.rh, self.rqx, self.rqy = z(ny, nx), z(ny, nx), z(ny, nx)
        self.r2h, self.r2qx, self.r2qy = z(ny, nx), z(ny, nx), z(ny, nx)
        self.fxh, self.fxu, self.fxv = z(ny, nx + 1), z(ny, nx + 1), z(ny, nx + 1)
        self.fyh, self.fyu, self.fyv = z(ny + 1, nx), z(ny + 1, nx), z(ny + 1, nx)
        self.rowmax = np.zeros(ny + 2, np.float64)

    def at_domain_edge(self) -> tuple[bool, bool, bool, bool]:
        return self.i0 == 0, self.i1 == self.NY, self.j0 == 0, self.j1 == self.NX

    def grow(self, need: tuple[bool, bool, bool, bool], step: int) -> bool:
        """Extend the sides flagged in ``need`` (top, bottom, left, right). False if none could grow."""
        gy = max(step, self.ny // 2)
        gx = max(step, self.nx // 2)
        n0 = max(0, self.i0 - gy) if need[0] else self.i0
        n1 = min(self.NY, self.i1 + gy) if need[1] else self.i1
        m0 = max(0, self.j0 - gx) if need[2] else self.j0
        m1 = min(self.NX, self.j1 + gx) if need[3] else self.j1
        if (n0, n1, m0, m1) == (self.i0, self.i1, self.j0, self.j1):
            return False
        old = {k: getattr(self, k) for k in STATE}
        oi, oj, ony, onx = self.i0 - n0, self.j0 - m0, self.ny, self.nx
        self.i0, self.i1, self.j0, self.j1 = n0, n1, m0, m1
        self._alloc()
        for k in STATE:
            a = np.full((self.ny, self.nx), -1.0 if k == "t_arr" else 0.0, np.float32)
            a[oi : oi + ony, oj : oj + onx] = old[k]
            setattr(self, k, a)
        return True


def simulate(
    ter: Terrain,
    h0: np.ndarray,
    mu: float = 0.25,
    xi: float = 2000.0,
    t_max: float = 600.0,
    stop_frac: float = 0.05,
    order: int = 2,
    frame_dt: float | None = None,
    u0: tuple[np.ndarray, np.ndarray] | None = None,
    min_time: float = 5.0,
    origin: tuple[int, int] | None = None,
    margin: int = 40,
    cohesion_pa: float = 0.0,
    rho: float = 300.0,
) -> Result:
    """Run one avalanche from an initial vertical thickness ``h0`` (m).

    ``h0`` is either a field over the whole terrain, or a patch whose top-left cell sits at
    ``origin`` (row, col); with a patch the solver works in a window that follows the flow, so a
    small avalanche on a large terrain costs only its own footprint.

    Stops when the summed momentum falls below ``stop_frac`` of its peak (RAMMS uses 5%), at
    ``t_max``, or when nothing moves. Flow that reaches the edge of the terrain leaves it.
    """
    NY, NX = ter.b.shape
    dx = ter.dx
    coh = cohesion_pa / rho
    h0 = np.asarray(h0, np.float32)
    if origin is None:
        if h0.shape != (NY, NX):
            raise ValueError("h0 must cover the terrain unless origin is given")
        w = _Window(ter, 0, NY, 0, NX)
        w.h[:] = h0
        if u0 is not None:
            w.qx[:] = h0 * u0[0]
            w.qy[:] = h0 * u0[1]
    else:
        oi, oj = origin
        w = _Window(ter, oi - margin, oi + h0.shape[0] + margin, oj - margin, oj + h0.shape[1] + margin)
        w.h[oi - w.i0 : oi - w.i0 + h0.shape[0], oj - w.j0 : oj - w.j0 + h0.shape[1]] = h0
        if u0 is not None:
            w.qx[oi - w.i0 : oi - w.i0 + h0.shape[0], oj - w.j0 : oj - w.j0 + h0.shape[1]] = h0 * u0[0]
            w.qy[oi - w.i0 : oi - w.i0 + h0.shape[0], oj - w.j0 : oj - w.j0 + h0.shape[1]] = h0 * u0[1]
    # the outermost PAD cells of the window are never updated; at the terrain's edge they are where flow leaves
    for sl in (
        (slice(0, PAD), slice(None)),
        (slice(w.ny - PAD, w.ny), slice(None)),
        (slice(None), slice(0, PAD)),
        (slice(None), slice(w.nx - PAD, w.nx)),
    ):
        w.h[sl] = 0
        w.qx[sl] = 0
        w.qy[sl] = 0
    vol0 = float(w.h.sum(dtype=np.float64)) * dx * dx
    a0, a1, b0, b1 = _wet_box(w.h, PAD, w.ny - PAD, PAD, w.nx - PAD, H_BOX)
    if a1 < a0:
        raise ValueError("no release thickness inside the terrain")
    t = 0.0
    steps = 0
    peak_mom = 0.0
    frames = []
    hist = []
    next_frame = 0.0
    left = False
    stopped = False
    max_speed = 0.0
    lost = 0.0

    def snap():
        i0 = max(PAD, a0 - PAD)
        i1 = min(w.ny - PAD, a1 + PAD + 1)
        j0 = max(PAD, b0 - PAD)
        j1 = min(w.nx - PAD, b1 + PAD + 1)
        frames.append(
            (
                t,
                w.i0 + i0,
                w.i0 + i1,
                w.j0 + j0,
                w.j0 + j1,
                w.h[i0:i1, j0:j1].copy(),
                w.qx[i0:i1, j0:j1].copy(),
                w.qy[i0:i1, j0:j1].copy(),
            )
        )

    while t < t_max:
        # follow the flow: enlarge the window before the flow reaches its rim
        near = (a0 <= 2 * PAD, a1 >= w.ny - 2 * PAD - 1, b0 <= 2 * PAD, b1 >= w.nx - 2 * PAD - 1)
        if any(near):
            oi, oj = w.i0, w.j0
            if w.grow(near, margin):
                a0 += oi - w.i0
                a1 += oi - w.i0
                b0 += oj - w.j0
                b1 += oj - w.j0
        lo_i, hi_i, lo_j, hi_j = PAD, w.ny - PAD, PAD, w.nx - PAD
        i0 = max(lo_i, a0 - PAD)
        i1 = min(hi_i, a1 + PAD + 1)
        j0 = max(lo_j, b0 - PAD)
        j1 = min(hi_j, b1 + PAD + 1)
        if frame_dt is not None and t >= next_frame:
            snap()
            next_frame += frame_dt
        amax = _rhs(
            w.h,
            w.qx,
            w.qy,
            w.bx,
            w.by,
            w.bxx,
            w.bxy,
            w.byy,
            dx,
            i0,
            i1,
            j0,
            j1,
            order,
            w.rh,
            w.rqx,
            w.rqy,
            w.fxh,
            w.fxu,
            w.fxv,
            w.fyh,
            w.fyu,
            w.fyv,
            w.rowmax,
        )
        # gravity can add up to g*dt of speed within the step, so bound dt * (amax + g dt) by CFL * dx
        dt = (-amax + math.sqrt(amax * amax + 4.0 * G0 * CFL * dx)) / (2.0 * G0)
        if t + dt > t_max:
            dt = t_max - t
        _advance(
            w.h,
            w.qx,
            w.qy,
            w.h1,
            w.qx1,
            w.qy1,
            w.rh,
            w.rqx,
            w.rqy,
            w.r2h,
            w.r2qx,
            w.r2qy,
            w.bx,
            w.by,
            w.bxx,
            w.bxy,
            w.byy,
            dt,
            mu,
            xi,
            coh,
            i0,
            i1,
            j0,
            j1,
            1,
            w.rowmax,
        )
        _rhs(
            w.h1,
            w.qx1,
            w.qy1,
            w.bx,
            w.by,
            w.bxx,
            w.bxy,
            w.byy,
            dx,
            i0,
            i1,
            j0,
            j1,
            order,
            w.r2h,
            w.r2qx,
            w.r2qy,
            w.fxh,
            w.fxu,
            w.fxv,
            w.fyh,
            w.fyu,
            w.fyv,
            w.rowmax,
        )
        mom, vol, umax = _advance(
            w.h,
            w.qx,
            w.qy,
            w.h,
            w.qx,
            w.qy,
            w.rh,
            w.rqx,
            w.rqy,
            w.r2h,
            w.r2qx,
            w.r2qy,
            w.bx,
            w.by,
            w.bxx,
            w.bxy,
            w.byy,
            dt,
            mu,
            xi,
            coh,
            i0,
            i1,
            j0,
            j1,
            2,
            w.rowmax,
        )
        t += dt
        steps += 1
        _peaks(w.h, w.qx, w.qy, w.bx, w.by, w.pk_h, w.pk_u, w.t_arr, t, i0, i1, j0, j1)
        max_speed = max(max_speed, umax)
        if steps % 10 == 0 or mom == 0.0:
            hist.append((t, mom * dx * dx, vol * dx * dx, umax))
        w0, w1, v0, v1 = _wet_box(w.h, i0, i1, j0, j1, H_BOX)
        if w1 >= w0:
            a0, a1, b0, b1 = w0, w1, v0, v1
        # flow in the outermost updated cells of a window that cannot grow has reached the terrain's edge: it leaves
        if a0 <= lo_i or a1 >= hi_i - 1 or b0 <= lo_j or b1 >= hi_j - 1:
            for sl in (
                (slice(lo_i, lo_i + 1), slice(None)),
                (slice(hi_i - 1, hi_i), slice(None)),
                (slice(None), slice(lo_j, lo_j + 1)),
                (slice(None), slice(hi_j - 1, hi_j)),
            ):
                gone = float(w.h[sl].sum(dtype=np.float64))
                if gone > 0:
                    left = True
                    lost += gone
                    w.h[sl] = 0
                    w.qx[sl] = 0
                    w.qy[sl] = 0
        peak_mom = max(peak_mom, mom)
        if t > min_time and (mom <= stop_frac * peak_mom):
            stopped = True
            break
    if frame_dt is not None:
        snap()
    return Result(
        w.i0,
        w.i1,
        w.j0,
        w.j1,
        w.h,
        w.pk_h,
        w.pk_u,
        w.t_arr,
        t,
        steps,
        vol0,
        float(w.h.sum(dtype=np.float64)) * dx * dx,
        left,
        stopped,
        max_speed,
        frames,
        hist,
    )
