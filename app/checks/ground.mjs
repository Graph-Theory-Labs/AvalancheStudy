// The camera never goes into the ground: drive it with real input (the wheel, drags, right-drags) in every
// scene and, on every frame, measure the eye's height over the highest ground within 15 m of it. Fails if
// that ever drops under 10 m. Writes pictures of each scenario's lowest moment to checks/out-ground/.
//
//   node checks/ground.mjs [url]

import { mkdirSync } from "node:fs";
import { launch, open as openPage, serve } from "./browser.mjs";


const base = process.argv[2] ?? (await serve());
const out = new URL("out-ground", import.meta.url).pathname;
mkdirSync(out, { recursive: true });
let failed = false;
const fail = (msg) => { console.log("FAIL", msg); failed = true; };
const W = 1440, H = 900;
const SUMMIT = { x: 15232.7, z: 15327.4 };

const browser = await launch();

async function open(query) {
  const page = await openPage(browser, base + query, fail, { viewport: { width: W, height: H } });
  await page.addStyleTag({ content: "#bar,#panel,#hint,.place,#toast{display:none!important}" });
  await page.waitForTimeout(1500); // the scene's opening flight
  // every frame: the eye's height over the highest ground at it and 15 m around it
  await page.evaluate(() => {
    const rec = { min: Infinity, pose: null, eye: null, frames: 0 };
    window.__ground = rec;
    const tick = () => {
      const e = window.__cam.eye();
      let g = -Infinity;
      for (let k = 0; k < 9; k++) {
        const a = (k * Math.PI) / 4;
        const r = k === 8 ? 0 : 15;
        const h = window.__heightAt(e[0] + r * Math.cos(a), e[2] + r * Math.sin(a));
        if (h !== null) g = Math.max(g, h);
      }
      if (g > -Infinity) {
        rec.frames++;
        if (e[1] - g < rec.min) {
          rec.min = e[1] - g;
          rec.pose = JSON.parse(JSON.stringify(window.__cam.pose));
          rec.eye = e;
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
  return page;
}

const steps = async (page, n, fn, gap = 16) => { for (let i = 0; i < n; i++) { await fn(i); await page.waitForTimeout(gap); } };

async function drag(page, x0, y0, x1, y1, n = 40, button = "left") {
  await page.mouse.move(x0, y0);
  await page.mouse.down({ button });
  await steps(page, n, (i) => page.mouse.move(x0 + ((x1 - x0) * (i + 1)) / n, y0 + ((y1 - y0) * (i + 1)) / n));
  await page.mouse.up({ button });
}

async function wheel(page, n, dy, x = W / 2, y = H / 2) {
  await page.mouse.move(x, y);
  await steps(page, n, () => page.mouse.wheel(0, dy), 25);
}

// the lowest the eye got, and a picture of the view put back at that moment
async function report(page, name) {
  await page.waitForTimeout(400);
  const r = await page.evaluate(() => window.__ground);
  const p = r.pose;
  const pose = p ? `target ${p.target.map((v) => v.toFixed(0)).join(",")}, dist ${p.dist.toFixed(0)}, bearing ${p.bearing.toFixed(0)}, tilt ${p.tilt.toFixed(1)}` : "-";
  console.log(`${name.padEnd(22)} lowest ${r.min.toFixed(1).padStart(7)} m over the ground in ${r.frames} frames (${pose})`);
  if (r.min < 10) fail(`${name}: the eye came within ${r.min.toFixed(1)} m of the ground${r.min < 0 ? " (under it)" : ""}`);
  await page.screenshot({ path: `${out}/${name}-end.png` });
  if (p) {
    await page.evaluate((q) => { window.__cam.stop(); window.__cam.pose = q; }, p);
    await page.waitForTimeout(600);
    await page.screenshot({ path: `${out}/${name}-lowest.png` });
  }
  return r.min;
}

// A: zoom in from the opening view, at the middle of the screen
{
  const page = await open("");
  await wheel(page, 45, -150);
  await report(page, "A-zoom-opening");
  await page.close();
}

// B: below the summit, facing up the mountain; drag up to tilt the camera down to the slope, then
// sweep it round at that tilt
{
  const page = await open(`?cam=${SUMMIT.x},${SUMMIT.z + 2000},1500,0,25`);
  await drag(page, W / 2, H - 150, W / 2, 100);
  await report(page, "B1-tilt-down-uphill");
  await drag(page, 200, H / 2, W - 200, H / 2, 60);
  await report(page, "B2-sweep-round");
  await page.close();
}

// C: low and close, south of the summit; drag the view up the mountain with the right button (a
// drag down the screen carries the target away from the camera, here north, uphill)
{
  const page = await open(`?cam=${SUMMIT.x},${SUMMIT.z + 6000},800,180,10`);
  for (let i = 0; i < 8; i++) await drag(page, W / 2, 100, W / 2, H - 100, 30, "right");
  await report(page, "C-pan-uphill");
  await page.close();
}

// D: the made-up cone: zoom in, tilt down, sweep around
{
  const page = await open("?scene=cone");
  await wheel(page, 25, -150);
  await drag(page, W / 2, H - 150, W / 2, 100);
  await drag(page, 200, H / 2, W - 200, H / 2, 60);
  await report(page, "D-cone");
  await page.close();
}

// E: the 2010 case: zoom in, tilt down, sweep around while it runs
{
  const page = await open("?scene=ingraham");
  await wheel(page, 12, -150);
  await drag(page, W / 2, H - 150, W / 2, 100);
  await drag(page, 200, H / 2, W - 200, H / 2, 60);
  await report(page, "E-ingraham");
  await page.close();
}

// F: twenty seconds of random input from the opening view
{
  const page = await open("");
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const t0 = Date.now();
  while (Date.now() - t0 < 20000) {
    const k = rnd();
    const x = 200 + rnd() * (W - 400), y = 150 + rnd() * (H - 300);
    if (k < 0.35) await wheel(page, 1 + Math.floor(rnd() * 8), rnd() < 0.75 ? -150 : 150, x, y);
    else if (k < 0.8) await drag(page, x, y, x + (rnd() - 0.5) * 900, y + (rnd() - 0.6) * 700, 12);
    else await drag(page, x, y, x + (rnd() - 0.5) * 600, y + (rnd() - 0.5) * 600, 12, "right");
  }
  await report(page, "F-random");
  await page.close();
}

await browser.close();
console.log(failed ? "FAILED" : "all good");
process.exit(failed ? 1 : 0);
