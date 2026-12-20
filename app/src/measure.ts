// What a finished run did, measured the way src/avalanche/atlas.py and ingraham.py measure it.

import type { Status } from "./solver";

export interface RunMeasure {
  drop: number; // m: from the highest released cell to the lowest cell reached
  reach: number; // m: horizontal distance between those two cells
  far: number; // m: farthest cell reached from the top of the release
  alpha: number; // degrees: the runout angle, atan(drop / reach)
  maxSpeed: number;
  duration: number;
  steps: number;
  left: boolean;
  stopped: boolean;
  massKept: number;
  footprint: number; // m2 reached by 10 cm or more
  toeZ: number; // lowest height reached
  debrisToeZ: number | null; // lowest height with 30 cm or more left lying
}

/**
 * ``z`` is the bed over the window, ``h0`` the release, ``U`` and ``PK`` the solver's final fields.
 * ``crown`` (row, col, height) replaces the highest released cell when given (the documented case).
 */
export function measure(
  nx: number, ny: number, dx: number, z: Float32Array, h0: Float32Array, U: Float32Array, PK: Float32Array,
  st: Status, vol0: number, footMin: number, crown?: [number, number, number],
): RunMeasure {
  let ti = -1, tj = -1, ztop = -Infinity;
  if (crown) {
    [ti, tj, ztop] = crown;
  } else {
    for (let i = 0; i < ny; i++) {
      for (let j = 0; j < nx; j++) {
        const k = i * nx + j;
        if (h0[k] > 0 && z[k] > ztop) {
          ztop = z[k];
          ti = i;
          tj = j;
        }
      }
    }
  }
  let zlow = Infinity, li = -1, lj = -1, far = 0, foot = 0, vol = 0, debrisToe = Infinity;
  for (let i = 0; i < ny; i++) {
    for (let j = 0; j < nx; j++) {
      const k = i * nx + j;
      vol += U[k * 4];
      if (U[k * 4] >= 0.3 && z[k] < debrisToe) debrisToe = z[k];
      if (PK[k * 4] < footMin) continue;
      foot++;
      if (z[k] < zlow) {
        zlow = z[k];
        li = i;
        lj = j;
      }
      const d = Math.hypot(i - ti, j - tj);
      if (d > far) far = d;
    }
  }
  const reach = li < 0 ? 0 : Math.hypot(li - ti, lj - tj) * dx;
  const drop = li < 0 ? 0 : ztop - zlow;
  return {
    drop,
    reach,
    far: far * dx,
    alpha: (Math.atan2(drop, Math.max(reach, 1)) * 180) / Math.PI,
    maxSpeed: st.maxSpeed,
    duration: st.t,
    steps: st.steps,
    left: st.left !== 0,
    stopped: st.done === 1,
    massKept: (vol * dx * dx) / Math.max(vol0, 1e-9),
    footprint: foot * dx * dx,
    toeZ: zlow,
    debrisToeZ: Number.isFinite(debrisToe) ? debrisToe : null,
  };
}
