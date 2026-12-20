# Results

Each section names the command behind its numbers. Runs used Python 3.12 on a 16-thread desktop, and Chromium on an RTX 3090.

## Solver tests

`uv run pytest tests/test_flow.py` runs these. The tests check limits and don't print the values. The differences are from the
analytical solution, unless the row names something else.

| Problem | Difference |
|---|---|
| Block sliding for 12 s on a 35° plane, with the grid turned 0°, 20° and 45° | +0.3% in distance, and within 0.02° in heading |
| Block thrown at 25 m/s on a 10° slope, with friction 0.4: stopping distance | +0.7%, and no movement in the next minute |
| Steady speed of a sheet on a 30° plane with Voellmy friction | Under 0.01% |
| Block down a parabola onto a flat, against a point mass integrated numerically, without and with the curvature load | −0.4% and −0.5% |
| Dam break on the flat, 2 m cells: mean error of the profile | 2.8% |
| Dam break on a 35° slope, with 4, 2 and 1 m cells: mean error of the profile | 12.5%, 8.8% and 4.8% |
| Round pile on a cone: reach along the grid's diagonals, against its axes | −2.1% |
| Volume | Kept to better than one part in a million |

The dam breaks have no friction, which makes them harder than any run on the mountain. Their thin leading edge is where most
of the error is.

## Ingraham Direct, 5 June 2010

The [National Park Service account](https://npshistory.com/morningreport/incidents/mora.htm) has a slab one to two meters
deep and 100 to 200 yards wide that "began at 12,500 feet and continued down to 11,200 feet". That is a fall of 396 m.

`uv run avalanche case` re-runs it on a 5 m winter surface. The position along the headwall and the slab's length are
assumptions, because the account doesn't give them. The slab is 140 m wide, 100 m long and 1.5 m deep.

| Friction | Debris toe | Fall | Top speed |
|---|--:|--:|--:|
| **Published Swiss values, cohesion 50 Pa** | **3,380 m** | **431 m** | **55.8 m/s** |
| Published, no cohesion | 3,371 m | 447 m | 56.9 m/s |
| Published 300-year values, 50 Pa | 3,376 m | 434 m | 59.3 m/s |
| μ 0.20, ξ 2,000, no cohesion | 3,093 m | 717 m | 65.1 m/s |
| μ 0.30, ξ 1,500, no cohesion | 3,381 m | 430 m | 44.7 m/s |
| μ 0.26, ξ 1,750, 100 Pa | 3,414 m | 396 m | 51.4 m/s |
| μ 0.30, ξ 1,500, 300 Pa | 3,469 m | 343 m | 39.4 m/s |
| Reported | 3,414 m | 396 m | – |

The fall is measured to the lowest point reached by 10 cm of snow, and the toe is the lowest point left with 30 cm. The
published values fall 9% too far. One row matches the report exactly, but one avalanche with assumed dimensions isn't enough
to justify changing the published values.

## An avalanche from every slope

`uv run avalanche atlas` gives these for 10,668 slabs, each 1 m thick.

| | 10th percentile | Median | 90th percentile |
|---|--:|--:|--:|
| Vertical fall | 77 m | 247 m | 639 m |
| Horizontal reach | 170 m | 457 m | 1,084 m |
| Runout angle | 22° | 28° | 35° |
| Top speed | 12 m/s | 23 m/s | 39 m/s |

Together they reach 311 km², from release areas covering 106 km². After 600 s, 441 of them (4%) were still moving: they are
on long slopes steeper than the friction angle, where this friction law lets a thin sheet keep sliding.

On the development machine, a fresh run of every slope gives the stored results exactly, and `avalanche export` writes the same
files byte for byte.

## The browser against Python

`node checks/check.mjs` in `app/` runs 60 slopes spread over the list and the eight longest runs.

| Quantity | Largest difference in 68 slopes |
|---|--:|
| Fall, reach, farthest point, runout angle, volume kept | 0.0000% |
| Top speed | 0.0001% |
| Duration | 0.23% |
| Time steps | 0.20% |
| Footprint area | 0.31% |
| Whether the avalanche stopped | No disagreements |

Durations differ where the two solvers cross the stopping threshold on different steps. The 2010 case agrees to 0.01% in its
lowest point, debris toe, top speed and duration.

## The powder cloud

`node checks/cloud.mjs` reads the cloud back while a slope runs. Nothing here has been compared with a measured avalanche on
Mount Rainier.

| Slope | 4,479 | 2,742 | 4,585 |
|---|--:|--:|--:|
| Ground under 1 cm or more of the avalanche's snow, at most | 43 ha | 32 ha | 19 ha |
| Ground under the visible cloud, at most | 202 ha | 162 ha | 72 ha |
| How far the cloud gets past the snow | 1.8 km | 1.5 km | 1.5 km |
| Greatest height | 97 m | 58 m | 55 m |
| Densest snow in it | 2.1 kg/m³ | 2.1 kg/m³ | 2.1 kg/m³ |
