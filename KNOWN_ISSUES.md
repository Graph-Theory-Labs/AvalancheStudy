# Known issues

Known defects, limitations and unverified parts of version 0.1.0. The numbers come from [docs/results.md](docs/results.md).

## The model

### One documented avalanche isn't a calibration

The only real avalanche in the tests is Ingraham Direct, 5 June 2010. Its position and length are assumed, and the published
friction lets it fall 9% too far. Treat distances as plausible, not accurate.

### Some thin flows never stop

On long slopes steeper than the friction angle, the Voellmy law lets a thin sheet slide on at a few meters per second. 441
of the 10,668 runs were still moving at 600 s. Their reach and duration are limited by the clock, not by the model.

### The whole release area lets go at once

Each slab has one thickness and fills its release area. Release areas come from the terrain and the tree cover, so they
ignore where snow would really gather, and real avalanches often start in part of a slope or across several.

### The friction table is used everywhere

The values are for open slopes above 1,500 m. Gullies, channels, forest and lower ground have values of their own in the
Swiss tables, and the solver doesn't use them.

### Missing processes

The flow picks up no snow, has no layers of different density, and doesn't change with temperature. Icefall and serac
avalanches aren't modeled.

### The terrain is a summer surface

The 10 m surface shows the ground and the glaciers without winter snow. Snow fills gullies and smooths rock steps, which this
surface keeps. Only the 2010 case uses a winter-like surface, and that one is an approximation.

## The powder cloud and the sound

- The cloud's settings are chosen to give a plausible density. No measured avalanche has been used to check it.
- The cloud gets 1.5 to 1.8 km past the avalanche's snow on the three slopes measured. Real clouds outrun the snow too, but
  the far end is thin haze that wind would carry off, and the model has no wind.
- Small, slow slabs raise no cloud. The page says so when that happens.
- The sound is made up, and ridges don't block it.

## The page

- It needs WebGPU. There is no WebGL version.
- The camera frames a run by its stored path, so a run with much lower friction can leave the view at first.
- Where thin cloud meets rock, some banding shows on phones.
- The automated checks run in Chromium on one desktop GPU. There are no automated tests in Safari or Firefox, on Windows,
  Android or integrated graphics.

## The Python solver

- It is tested on Linux only. `avalanche atlas` uses process forking, which Windows doesn't have.
- The release areas depend on the version of scikit-image. `uv.lock` pins the one that gives the stored areas.
