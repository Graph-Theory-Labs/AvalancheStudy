# Performance

The physics is a very small part of a frame. On an RTX 3090, the flow solver and the powder cloud's model take 0.05 ms of
GPU time per frame during a run. Everything else is drawing.

Most of the drawing cost grows with the number of pixels. The ground shader works out snow, rock and forest relief from
procedural noise, close in up to 26 octaves per pixel. A high-density laptop screen has four million of those pixels.

## Speed-ups

Six speed-ups are on by default. Each can be turned off with `?off=`, to compare them on any device.

| Name | What it does |
|---|---|
| `idle` | Draws nothing while nothing visible has changed |
| `pixels` | Limits desktop windows to 1.5 device pixels per CSS pixel, and skips multisampling where pixels are that small |
| `dyn` | Lowers the drawing resolution when frames run over budget, and raises it again when there is room |
| `noise` | Computes each kind of relief only where it shows |
| `shadows` | Redraws at most one shadow map per frame, and only when the view has moved far enough |
| `blocks` | Draws distant terrain in blocks, coarser where the difference stays within two pixels |

## Measurements

GPU time per frame, with every speed-up off and with all of them on except `idle`, so that still views are drawn too:

| View | Desktop window | Phone-sized window |
|---|--:|--:|
| Opening view | 3.05 → 0.75 ms | 0.70 → 0.38 ms |
| Close in, 1.5 km away | 4.01 → 1.19 ms | 0.83 → 0.40 ms |
| Panning, close in | 6.32 → 1.25 ms | 1.27 → 0.40 ms |
| During a run, at 4× speed | 7.48 → 2.45 ms | 1.84 → 1.01 ms |

The desktop window is 1,280 × 800 at a pixel ratio of 2. `pixels` lowers its canvas from 2,560 × 1,600 to 1,920 × 1,200. The
phone-sized window is 804 × 1,748 pixels.

These are medians from headless Chromium on an RTX 3090 held at about 1.9 GHz. There are no frame times from a phone, a laptop
or integrated graphics. To repeat a measurement:

```bash
cd app
node checks/perf.mjs near near.json target=9 q=off=idle inside=0
node checks/perf.mjs near near-off.json target=9 q=off=all inside=0
```

On any device, `?fps=1` shows the frame rate, the GPU's time per frame where the browser reports it, and the drawing size.
