// The solver in the browser against the results of the Python solver, and the made-up slopes run to rest.
//
//   node checks/check.mjs [url]
//
// - parity: 60 slopes spread over the list, and the 8 longest runs, against the stored atlas;
// - case: the 2010 Ingraham Direct slab against the stored Python run;
// - cone, gully: a slab on each made-up slope stops by itself.
//
// Writes checks/out/parity.json and case.json. Exits with 1 if a check fails or the page logs an error.

import { mkdirSync, writeFileSync } from "node:fs";
import { launch, open, serve } from "./browser.mjs";

const base = process.argv[2] ?? (await serve());
const out = new URL("out/", import.meta.url).pathname;
mkdirSync(out, { recursive: true });
let failed = false;
const fail = (msg) => { console.log("FAIL", msg); failed = true; };
const browser = await launch();

async function run(query, timeout = 300000) {
  const page = await open(browser, base + query, fail);
  await page.waitForFunction(() => window.__done === true, null, { timeout, polling: 500 });
  const rows = await page.evaluate(() => window.__rows);
  await page.close();
  return rows;
}

const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-9);

{
  const rows = await run("?test=parity&n=60&long=8", 900000);
  writeFileSync(`${out}parity.json`, JSON.stringify(rows, null, 1));
  // the largest difference allowed: none beyond rounding, except where the run's end falls on a different step
  const limits = { drop: 1e-5, reach: 1e-5, alpha: 1e-5, far: 1e-5, max_speed: 1e-4, mass_kept: 1e-4, duration: 0.005, steps: 0.005, footprint: 0.005 };
  console.log(`${rows.length} slopes against the atlas`);
  for (const [k, limit] of Object.entries(limits)) {
    const worst = Math.max(...rows.map((r) => rel(r[k], r["atlas_" + k])));
    console.log(`  ${k.padEnd(10)} largest difference ${(100 * worst).toFixed(4)}%`);
    if (!(worst <= limit)) fail(`${k} differs by more than ${100 * limit}%`);
  }
  const stops = rows.filter((r) => r.stopped !== r.atlas_stopped).length;
  console.log(`  ${stops} differ on whether the avalanche stopped`);
  if (stops) fail("some slopes differ on whether the avalanche stopped");
}

{
  const [r] = await run("?test=case");
  writeFileSync(`${out}case.json`, JSON.stringify(r, null, 1));
  console.log(`Ingraham Direct 2010: lowest point ${r.toe.toFixed(2)} m, debris toe ${r.debris_toe.toFixed(2)} m, fastest ${r.max_speed.toFixed(3)} m/s, ${r.duration.toFixed(2)} s`);
  for (const [k, want] of [["toe", "toe_reached_z"], ["debris_toe", "debris_toe_z"], ["max_speed", "max_speed"], ["duration", "time_s"]]) {
    if (rel(r[k], r.cpu[want]) > 1e-4) fail(`${k} is ${r[k]}, and the Python solver has ${r.cpu[want]}`);
  }
}

for (const scene of ["cone", "gully"]) {
  const [r] = await run(`?test=${scene}`);
  console.log(`${scene}: fell ${r.drop.toFixed(0)} m, fastest ${r.max_speed.toFixed(1)} m/s, ${r.stopped ? "stopped" : "still moving"} after ${r.duration.toFixed(0)} s`);
  if (!r.stopped) fail(`the avalanche on the ${scene} did not stop`);
}

await browser.close();
console.log(failed ? "FAILED" : "all good");
process.exit(failed ? 1 : 0);
