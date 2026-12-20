# Mt. Rainier Avalanche Simulator

The Mt. Rainier Avalanche Simulator runs a slab avalanche from any of 10,668 slopes on Mount Rainier, in the browser, on the
graphics card. The solver is a depth-averaged Voellmy model on real terrain. It is written twice, in Python and as a WebGPU
compute shader, and the two are checked against each other.

This repository contains the Python solver, the results of one simulated avalanche from every slope, and the web page.

![A powder avalanche in the simulator, running down a snow slope on Mount Rainier](app/public/og.jpg)

[Live demo](https://graphtheorylabs.com/avalanche/) |
[Write-up](https://graphtheorylabs.com/lab/avalanche/webgpu-port/) |
[Model](docs/model.md) |
[Results](docs/results.md) |
[Known issues](KNOWN_ISSUES.md)

> [!WARNING]
> This is not a forecast. It shows where a slab would run if it released. It doesn't say whether or when one will. Don't use
> it to decide where or when to travel.

## Results

| Test | Result |
|---|---|
| Sliding and stopping blocks, and steady Voellmy speed, against analytical solutions | Within 1% |
| Dam break on a 35° slope, against the analytical profile | 12.5%, 8.8% and 4.8% off at 4, 2 and 1 m cells |
| Ingraham Direct, 5 June 2010: vertical fall, with no tuning | 431 m, against 396 m reported |
| Browser against Python, 68 slopes: fall, reach, runout angle and top speed | At most 0.0001% apart |
| Browser against Python, 68 slopes: footprint area | At most 0.31% apart |

One documented avalanche isn't enough to calibrate the model. [docs/results.md](docs/results.md) has the methods and the full
tables.

## Requirements

- For the page: a browser with WebGPU. To build it: Linux and Node.js 22 or newer
- For the Python solver: Python 3.12 and [uv](https://docs.astral.sh/uv/), on Linux. It runs on the CPU

## Run the page

```bash
git clone https://github.com/Graph-Theory-Labs/AvalancheStudy.git
cd AvalancheStudy/app
npm ci
npm run build
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Then open http://127.0.0.1:8000/. The terrain and the stored results are in the repository, so nothing else is needed.

The page has three kinds of terrain: Mount Rainier, the 2010 Ingraham Direct avalanche on a 5 m winter surface, and two
made-up slopes. The panel changes the slab's thickness and the friction. With the settings of the stored runs, it shows the
Python solver's numbers beside its own.

These can be added to the address:

| Parameter | Effect |
|---|---|
| `slope=4479` | Let this release area go (1 to 10,668) |
| `scene=ingraham`, `cone` or `gully` | Open another scene |
| `sun=16.5` | Set the time of day |
| `cam=x,z,distance,bearing,tilt` | Set the view, in meters from the grid's northwest corner and in degrees |
| `fps=1` | Show the frame rate and the GPU's time per frame |
| `off=all` | Turn the [drawing speed-ups](docs/performance.md) off, or name some: `idle,pixels,dyn,noise,shadows,blocks` |

## Run the Python solver

From the repository root:

```bash
uv sync
uv run avalanche run 4479        # one slope: its fall, reach, top speed, duration and footprint
uv run avalanche case            # the 2010 avalanche, under seven friction settings
uv run avalanche release-areas   # find the slopes again from the terrain and the tree cover
uv run avalanche atlas           # an avalanche from all 10,668 slopes: 3 minutes with 12 processes on 8 cores
```

`avalanche atlas --sample 200` runs a spread of the slopes instead. Results go to `data/`, which git ignores. With the
default settings, the last two commands report how their output compares with the stored results.

`uv run avalanche export` writes a new set of release areas and results into the page's data, for trying other release-area
rules in the browser.

## How it works

| Part | Where | What it does |
|---|---|---|
| Release areas | `src/avalanche/release_areas.py` | Cuts every open slope of 30 to 60 degrees into units that could slide as one slab |
| Flow solver | `src/avalanche/flow.py` | Finite volumes on the terrain's own grid, with Voellmy friction and curvature |
| Atlas | `src/avalanche/atlas.py` | Runs a 1 m slab from every release area, with the published Swiss friction for its size |
| Browser solver | `app/src/solver.wgsl`, `terrain.ts` | The same scheme, step for step, on the GPU |
| Powder cloud | `app/src/cloud.wgsl` | A second, simpler model driven by the flow, used only for drawing |
| Drawing | `app/src/render.ts`, `render.wgsl`, `sky.ts` | Terrain, snow, light and the cloud |

[docs/model.md](docs/model.md) has the equations, the numerical scheme and the sources.

## Limitations

- Each slab has one thickness and covers its whole release area. Real crowns depend on the snowpack, which isn't modeled.
- The flow has no layers, picks up no snow on its way, and isn't affected by the powder cloud.
- The powder cloud and the sound are illustrations. Neither has been checked against an avalanche.
- 441 of the 10,668 runs were still sliding slowly when they reached the 600 s limit.
- The page needs WebGPU. There is no fallback.

[KNOWN_ISSUES.md](KNOWN_ISSUES.md) has the full list.

## Repository layout

| Path | Contents |
|---|---|
| `src/avalanche/` | Python solver, release areas, atlas and the `avalanche` command |
| `app/` | The web page: TypeScript and WGSL, with no framework |
| `app/public/data/` | Terrain, release areas and stored results, read by both the page and the Python code |
| `app/checks/` | Headless browser checks |
| `inputs/` | The tree-cover layer used to find the release areas |
| `scripts/` | The 2010 case's winter surface, built from lidar |
| `tests/` | Python tests |
| `docs/` | Model, results, data and performance |

## Development

```bash
uv run pytest                 # the solver tests, and the stored results
cd app && npm run typecheck
```

The browser checks need Linux, a GPU and a build. They use [Playwright](https://playwright.dev/):

```bash
cd app
npx playwright install chromium
npm run build
node checks/check.mjs         # the browser solver against the Python one
node checks/ground.mjs        # the camera never goes underground
node checks/no_cloud.mjs      # the note for runs too small to raise a powder cloud
```

The simulator was developed with an AI coding assistant, Claude, which wrote much of the code and documentation.

## Contributing

Bug reports and corrections are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff).

## License

- Code: [MIT](LICENSE)
- Documents in `docs/`: [CC BY 4.0](docs/LICENSE.md)
- Data in `app/public/data/` and `inputs/`: from USGS, the Washington Geological Survey, Copernicus, ESA WorldCover, and Meta
  and the World Resources Institute, each under its own terms. [docs/data.md](docs/data.md) lists them, and
  [app/public/about.txt](app/public/about.txt) has the notices to pass on with the data.
