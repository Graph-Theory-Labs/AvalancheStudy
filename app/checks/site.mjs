// The hosted copy of the page, under its server's own security headers.
//
//   node checks/site.mjs [url, default https://graphtheorylabs.com/avalanche/]
//
// At both addresses, with and without the closing slash: no failed request, HTTP error, content-security-policy
// report or page error; the files arrive with the headers the page needs; the search and link-preview tags name this
// address and their picture loads; the credits in about.txt can be reached; and a slope runs with its powder cloud.
// Exits with 1 if anything fails.

import { launch, loaded } from "./browser.mjs";

const base = process.argv[2] ?? "https://graphtheorylabs.com/avalanche/";
let failed = false;
const fail = (msg) => { console.log("FAIL", msg); failed = true; };

for (const f of ["", "main.js", "style.css", "about.txt", "og.jpg", "data/manifest.json", "data/overview.bin.gz", "data/z10/5_5.bin.gz", "data/cases/ingraham2010_z5.bin.gz"]) {
  const r = await fetch(base + f, { headers: { "accept-encoding": "gzip, br" } });
  const h = (k) => r.headers.get(k) ?? "-";
  console.log(`${String(r.status).padEnd(4)}${(f || "(page)").padEnd(36)} type ${h("content-type")}; encoding ${h("content-encoding")}; cache ${h("cache-control")}`);
  if (r.status !== 200) fail(`${f || "the page"}: HTTP ${r.status}`);
  if (f.endsWith(".gz") && r.headers.get("content-encoding")) fail(`${f} arrives with Content-Encoding ${h("content-encoding")}, so the page would unpack it twice`);
  await r.arrayBuffer();
}

const browser = await launch();
for (const addr of [base, base.replace(/\/$/, "")]) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  page.on("console", (m) => { if (m.type() === "error") fail(`${addr}: ${m.text()}`); });
  page.on("pageerror", (e) => fail(`${addr}: ${e.message}`));
  page.on("requestfailed", (r) => fail(`${addr}: ${r.url()} ${r.failure()?.errorText ?? ""}`));
  page.on("response", (r) => { if (r.status() >= 400) fail(`${addr}: HTTP ${r.status()} for ${r.url()}`); });
  await page.addInitScript(() => {
    window.__csp = [];
    document.addEventListener("securitypolicyviolation", (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
  });
  await page.goto(addr);
  await loaded(page);

  const info = await page.evaluate(() => {
    const meta = (k) => document.querySelector(`meta[name="${k}"], meta[property="${k}"]`)?.getAttribute("content") ?? null;
    return {
      description: meta("description"), robots: meta("robots"), about: document.querySelector('#title a[href="about.txt"]')?.href ?? null,
      canonical: document.querySelector('link[rel="canonical"]')?.getAttribute("href") ?? null, ogUrl: meta("og:url"), ogImage: meta("og:image"),
    };
  });
  for (const [k, want] of [["canonical", base], ["ogUrl", base], ["ogImage", base + "og.jpg"], ["about", base + "about.txt"]]) {
    if (info[k] !== want) fail(`${k} is ${info[k]}, not ${want}`);
  }
  if (!info.description) fail("no description");
  if (info.robots) fail(`the page has a robots tag: "${info.robots}"`);
  const credits = await (await fetch(base + "about.txt")).text();
  for (const s of ["Copernicus WorldDEM-30", "ESA WorldCover", "CC BY 4.0"]) if (!credits.includes(s)) fail(`about.txt lacks "${s}"`);

  if (addr === base) {
    await page.evaluate(() => { const el = document.getElementById("speed"); el.value = "8"; el.dispatchEvent(new Event("change")); window.__letgo(4479); });
    await page.waitForFunction(() => (window.__cloud?.latest?.cells ?? 0) > 500, null, { timeout: 60000 }).then(() => console.log("slope 4,479 runs with its powder cloud"), () => fail("no powder cloud on slope 4,479"));
  }
  const csp = await page.evaluate(() => window.__csp);
  if (csp.length) fail(`content-security-policy reports: ${csp.join("; ")}`);
  console.log(`${addr}: opened`);
  await page.close();
}
await browser.close();
console.log(failed ? "FAILED" : "all good");
process.exit(failed ? 1 : 0);
