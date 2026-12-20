// Checks the note shown when a run raised little or no powder cloud (under 20 of the cloud's 20 m cells). It
// should appear for a small, slow slope played through, and not for a slope that raised a cloud, a run skipped
// to its end, or a run with the cloud off for part of it.
//
//   node checks/no_cloud.mjs [url]

import { launch, open, serve } from "./browser.mjs";

const QUIET = 5716; // release areas
const LOUD = 7000;
const base = process.argv[2] ?? (await serve());
let failed = false;
const fail = (msg) => { console.log("FAIL", msg); failed = true; };
const browser = await launch();
const page = await open(browser, base, fail, { viewport: { width: 1280, height: 800 } });
await page.evaluate(() => { const el = document.getElementById("speed"); el.value = "16"; el.dispatchEvent(new Event("change")); });

const NOTE = "Little or no powder cloud on this one";
const tick = (on) => page.evaluate((on) => { const el = document.getElementById("cloud"); if (el.checked !== on) el.click(); }, on);

// Run slope k, call ``during`` shortly after it starts, wait for the results and a few seconds more, and check
// whether the note is shown.
async function run(name, k, want, during = null) {
  await page.evaluate((k) => window.__letgo(k), k);
  await page.waitForTimeout(400);
  if (during) await during();
  await page.waitForFunction(() => document.getElementById("results").innerText.length > 0, null, { timeout: 120000 });
  await page.waitForTimeout(4000);
  const txt = await page.evaluate(() => document.getElementById("results").innerText);
  const has = txt.includes(NOTE);
  const s = await page.evaluate(() => {
    const r = window.__run();
    const cs = window.__cloud.latest;
    return { most: r.cloudMax, missed: r.cloudMissed, skip: r.skip, t: r.status?.t ?? null, tCloud: cs?.tCloud ?? null, cells: cs?.cells ?? null };
  });
  console.log(`${name.padEnd(34)} note ${has ? "shown" : "not shown"} (want ${want ? "shown" : "not shown"}); cloud's most cells ${s.most}, off for a while ${s.missed}, skipped ${s.skip}, run ended at ${s.t?.toFixed(1)} s, cloud's clock ${s.tCloud?.toFixed(1)} s`);
  if (has !== want) fail(name);
}

await run(`slope ${QUIET}, played through`, QUIET, true);
await run(`slope ${LOUD}, played through`, LOUD, false);
await run(`slope ${QUIET}, skipped to the end`, QUIET, false, () => page.evaluate(() => document.getElementById("skip").click()));
await run(`slope ${QUIET}, cloud off for a while`, QUIET, false, async () => { await tick(false); await page.waitForTimeout(600); await tick(true); });
await browser.close();
console.log(failed ? "FAILED" : "all good");
process.exit(failed ? 1 : 0);
