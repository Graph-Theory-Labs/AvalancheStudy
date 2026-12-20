"""The flow solver against problems with exact answers."""

import math

import numpy as np
import pytest

from avalanche import flow

G = flow.G0


def plane(ny, nx, dx, theta_deg, az_deg=0.0):
    """A plane falling toward +x, turned by ``az_deg`` (counterclockwise)."""
    t = math.tan(math.radians(theta_deg))
    a = math.radians(az_deg)
    y, x = np.mgrid[0:ny, 0:nx] * dx
    return -(x * math.cos(a) + y * math.sin(a)) * t


def center_of_mass(h, dx):
    y, x = np.mgrid[0 : h.shape[0], 0 : h.shape[1]] * dx
    m = h.sum(dtype=np.float64)
    return float((h * x).sum(dtype=np.float64) / m), float((h * y).sum(dtype=np.float64) / m)


def block(ny, nx, cy, cx, half, depth):
    h = np.zeros((ny, nx), np.float32)
    h[cy - half : cy + half, cx - half : cx + half] = depth
    return h


def assert_volume_kept(r):
    assert r.volume == pytest.approx(r.volume0, rel=1e-6)


@pytest.mark.parametrize("az", [0.0, 20.0, 45.0])
def test_sliding_block(az):
    """With dry friction only, a block's center of mass moves as a point mass, whichever way the grid lies."""
    dx, theta, mu, t = 5.0, 35.0, 0.3, 12.0
    ny, nx = (160, 420) if az == 0 else (360, 360)
    ter = flow.Terrain.from_dem(plane(ny, nx, dx, theta, az), dx, curvature=False)
    h0 = block(ny, nx, ny // 2 if az == 0 else 60, 60, 10, 2.0)
    x0, y0 = center_of_mass(h0, dx)
    r = flow.simulate(ter, h0, mu=mu, xi=0.0, t_max=t, stop_frac=0.0)
    x1, y1 = center_of_mass(r.full("h", h0.shape), dx)
    th = math.radians(theta)
    exact = 0.5 * G * math.cos(th) * (math.sin(th) - mu * math.cos(th)) * t * t
    assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(exact, rel=0.005)
    assert math.degrees(math.atan2(y1 - y0, x1 - x0)) == pytest.approx(az, abs=0.05)
    assert_volume_kept(r)


def test_stopping_block():
    """A block thrown along a slope gentler than its friction angle stops where it should, then never creeps."""
    dx, theta, mu, v0 = 5.0, 10.0, 0.4, 25.0
    ny, nx = 140, 520
    ter = flow.Terrain.from_dem(plane(ny, nx, dx, theta), dx, curvature=False)
    h0 = block(ny, nx, ny // 2, 60, 10, 2.0)
    th = math.radians(theta)
    u = np.where(h0 > 0, v0 * math.cos(th), 0.0).astype(np.float32)
    r = flow.simulate(ter, h0, mu=mu, xi=0.0, t_max=60.0, stop_frac=0.0, u0=(u, np.zeros_like(u)))
    exact = v0 * v0 / (2 * G * (mu * math.cos(th) - math.sin(th))) * math.cos(th)
    assert center_of_mass(r.h, dx)[0] - center_of_mass(h0, dx)[0] == pytest.approx(exact, rel=0.01)
    assert_volume_kept(r)
    again = flow.simulate(ter, r.h, mu=mu, xi=0.0, t_max=60.0, stop_frac=0.0)
    assert np.array_equal(again.h, r.h)


def test_steady_voellmy_speed():
    """A long sheet settles at Voellmy's steady speed, sqrt(xi h (sin - mu cos))."""
    dx, theta, mu, xi, h = 5.0, 30.0, 0.2, 1500.0, 1.5
    ny, nx = 160, 1500  # wide enough that the edges never reach the center line
    ter = flow.Terrain.from_dem(plane(ny, nx, dx, theta), dx, curvature=False)
    h0 = np.zeros((ny, nx), np.float32)
    h0[10:-10, 20:420] = h
    r = flow.simulate(ter, h0, mu=mu, xi=xi, t_max=45.0, stop_frac=0.0, frame_dt=45.0)
    _, i0, _, _, _, hh, qx, _ = r.frames[-1]
    th = math.radians(theta)
    row = ny // 2 - i0
    body = np.abs(hh[row] - h) < 0.02 * h
    assert body.sum() > 100
    speed = float((qx[row][body] / hh[row][body]).mean()) / math.cos(th)
    assert speed == pytest.approx(math.sqrt(xi * h * math.cos(th) * (math.sin(th) - mu * math.cos(th))), rel=0.001)


def dam_break_error(theta, dx):
    """Mean error of a frictionless dam break's profile against Ritter's solution, as a share of it."""
    depth = 2.0
    ny, nx = int(280 / dx), int(2800 / dx)
    ter = flow.Terrain.from_dem(plane(ny, nx, dx, theta), dx, curvature=False)
    th = math.radians(theta)
    h0 = np.zeros((ny, nx), np.float32)
    dam = int(1000 / dx)
    h0[8:-8, 8:dam] = depth / math.cos(th)
    t = 8.0 if theta == 0 else 5.0
    r = flow.simulate(ter, h0, mu=0.0, xi=0.0, t_max=t, stop_frac=0.0)
    x = (np.arange(nx) + 0.5) * dx - dam * dx
    s = x / math.cos(th) - 0.5 * G * math.sin(th) * t * t  # distance along the slope, in a frame falling with it
    g = G * math.cos(th)
    c = math.sqrt(g * depth)
    exact = np.where(s < -c * t, depth, np.where(s > 2 * c * t, 0.0, (2 * c - s / t) ** 2 / (9 * g))) / math.cos(th)
    got = r.h[ny // 2].astype(np.float64)
    fan = (s > -c * t * 0.95) & (s < 2 * c * t * 1.1)
    return float(np.abs(got - exact)[fan].sum() / exact[fan].sum())


def test_dam_break_on_the_flat():
    assert dam_break_error(0.0, 2.0) < 0.03


def test_dam_break_on_a_slope_converges():
    coarse, middle, fine = (dam_break_error(35.0, dx) for dx in (4.0, 2.0, 1.0))
    assert fine < middle < coarse
    assert fine < 0.05


@pytest.mark.parametrize("centripetal", [False, True])
def test_block_down_a_curve(centripetal):
    """A block down a parabola onto a flat, against a point mass on the same curve."""
    dx, mu = 2.5, 0.25
    ny, nx = 280, 900
    x = (np.arange(nx) + 0.5) * dx
    length = 1200.0
    k = 500.0 / length**2
    b = np.repeat(np.where(x < length, k * (length - x) ** 2, 0.0)[None, :], ny, axis=0)
    ter = flow.Terrain.from_dem(b, dx, curvature=centripetal, curvature_sigma_m=0.0)
    h0 = np.zeros((ny, nx), np.float32)
    h0[ny // 2 - 12 : ny // 2 + 12, 40:56] = 3.0
    x0, _ = center_of_mass(h0, dx)
    r = flow.simulate(ter, h0, mu=mu, xi=0.0, t_max=200.0, stop_frac=0.0)

    xx, u, dt, t = x0, 0.0, 1e-3, 0.0
    while t < 400.0:
        s = -2 * k * (length - xx) if xx < length else 0.0
        curve = 2 * k if centripetal and xx < length else 0.0
        c2 = 1.0 / (1.0 + s * s)
        g = G + u * u * curve
        un = u - dt * g * c2 * s
        if un != 0.0:
            un = math.copysign(max(abs(un) - dt * mu * g * math.sqrt(c2) / math.sqrt(1.0 + s * s), 0.0), un)
        if un == 0.0 and t > 1.0:
            break
        xx += dt * 0.5 * (u + un)
        u = un
        t += dt
    assert center_of_mass(r.h, dx)[0] - x0 == pytest.approx(xx - x0, rel=0.006)
    assert_volume_kept(r)


def test_round_pile_stays_round():
    """A round pile on a cone spreads the same way along the grid's axes and nearly as far along its diagonals."""
    dx, n = 5.0, 241
    y, x = (np.mgrid[0:n, 0:n] - n // 2) * dx
    rad = np.hypot(x, y)
    ter = flow.Terrain.from_dem(-0.5 * rad, dx, curvature=False)
    r = flow.simulate(
        ter, np.where(rad < 60, 3.0, 0.0).astype(np.float32), mu=0.2, xi=1500.0, t_max=12.0, stop_frac=0.0
    )
    h = r.h.astype(np.float64)
    assert np.abs(h - np.rot90(h)).max() < 1e-4 * h.max()
    assert np.abs(h - h.T).max() < 1e-4 * h.max()
    wet = h > 0.05
    axes = rad[wet & (np.abs(y) < dx)].max()
    diagonals = rad[wet & (np.abs(np.abs(x) - np.abs(y)) < dx)].max()
    assert diagonals == pytest.approx(axes, rel=0.03)
