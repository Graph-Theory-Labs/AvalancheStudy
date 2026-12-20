// Shared by the checks: Chromium with WebGPU on the real GPU, a local server for dist/, and the page opened in it.
import { spawn } from "node:child_process";
import { chromium } from "playwright";

export const GPU_ARGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU,VulkanFromANGLE,DefaultANGLEVulkan",
  "--use-vulkan=native", "--use-angle=vulkan", "--use-webgpu-adapter=default", "--ignore-gpu-blocklist",
  "--disable-vulkan-surface", "--no-sandbox", "--disable-gpu-sandbox"];

export const launch = (args = GPU_ARGS) =>
  chromium.launch({ headless: true, ignoreDefaultArgs: ["--enable-unsafe-swiftshader"], args });

/** Serve dist/ on a free port of 127.0.0.1 until this script exits. Returns its address. */
export async function serve() {
  const dir = new URL("../dist", import.meta.url).pathname;
  const server = spawn("python3", ["-u", "-m", "http.server", "0", "--bind", "127.0.0.1", "--directory", dir], { stdio: ["ignore", "pipe", "ignore"] });
  process.on("exit", () => server.kill());
  const port = await new Promise((res, rej) => {
    server.stdout.on("data", (b) => { const m = /port (\d+)/.exec(b); if (m) res(m[1]); });
    server.on("error", rej);
    server.on("exit", () => rej(new Error("the local server stopped")));
  });
  server.unref();
  server.stdout.unref();
  const base = `http://127.0.0.1:${port}/`;
  if (!(await fetch(base + "main.js")).ok) throw new Error('no build in dist/: run "npm run build" first');
  return base;
}

/** Wait until the page has loaded its terrain. */
export const loaded = (page) =>
  page.waitForFunction(() => document.getElementById("loader")?.classList.contains("gone"), null, { timeout: 120000 });

/** Open an address and wait for the page. ``onError`` is called with every console error and page error. */
export async function open(browser, url, onError, options = { viewport: { width: 1440, height: 900 } }) {
  const page = await browser.newPage(options);
  page.on("console", (m) => { if (m.type() === "error") onError(m.text()); });
  page.on("pageerror", (e) => onError(e.message));
  await page.goto(url);
  await loaded(page);
  const adapter = await page.evaluate(() => ({ vendor: window.__adapter?.vendor ?? "", software: !!window.__adapter?.isFallbackAdapter }));
  if (adapter.software || adapter.vendor === "google") onError("WebGPU is running in software, not on the GPU");
  return page;
}
