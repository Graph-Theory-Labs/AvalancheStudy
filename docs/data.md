# Data

The page and the Python solver read the same files, in `app/public/data/`. They come to 27 MB. The page fetches 5.7 MB to
open, then the 10 m tiles around the camera and around each run.

Coordinates are in UTM zone 10N (EPSG:32610). Grids run north to south and west to east.

| File | Contents | Source |
|---|---|---|
| `manifest.json` | The grids, each file's layout, the atlas settings and the 2010 case | This repository |
| `z10/<row>_<column>.bin.gz` | The 10 m surface that both solvers use, 32-bit, in tiles of 256 cells | USGS 3D Elevation Program, 1/3 arc-second |
| `overview.bin.gz` | The same surface averaged to 20 m, for drawing | As above |
| `labels.bin.gz` | The release area each 10 m cell belongs to | `avalanche release-areas` |
| `slopes.bin.gz` | For each release area, its size, slope and aspect, and its stored run | `avalanche atlas` |
| `cases/ingraham2010_z5.bin.gz` | The 5 m winter surface around the 2010 avalanche | Washington Geological Survey lidar, Rainier Wali 2022 |
| `cases/ingraham2010_h0.bin.gz` | The 2010 slab's thickness | `src/avalanche/ingraham.py` |
| `landcover.bin.gz` | Tree cover and tree height at 20 m, for drawing | ESA WorldCover 2021, and Meta and WRI canopy height |
| `far.bin.gz` | The land beyond the 30 km grid, at 180 m, for drawing | Copernicus DEM GLO-30 |

`inputs/canopy_cover.bin.gz` is the tree cover at 13.7 m that `avalanche release-areas` uses.

Files are gzipped. Most store the first byte of every number, then the second, and so on, because that compresses better.
`src/avalanche/page_data.py` reads and writes them.

## What can be rebuilt

- **From this repository alone:** the release areas, every stored run and the 2010 slab.
- **With the lidar:** the 5 m winter surface. `scripts/winter_surface.py` describes the input. The lidar was flown in late
  summer, so the script closes hollows narrower than 20 m, as winter snow would.
- **Not from here:** the 10 m surface, the tree cover and the distant land. They were resampled from the sources above by a
  separate project, and their scripts aren't included.

## Terms

| Source | Terms |
|---|---|
| USGS 3D Elevation Program | Public domain |
| Washington Geological Survey (Washington Department of Natural Resources), Rainier Wali 2022 project [lidar data], dataset 1693, from [lidarportal.dnr.wa.gov](https://lidarportal.dnr.wa.gov), accessed 9 September 2026 | Free to use and adapt with a citation |
| Copernicus DEM GLO-30 | Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved |
| ESA WorldCover 2021 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium |
| Meta and World Resources Institute, High Resolution Canopy Height Maps, 2024 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source imagery © 2016 Maxar |

The tree layers were resampled and combined into cover and height. Pass these notices on with the data. The page carries them
in [`app/public/about.txt`](../app/public/about.txt).
