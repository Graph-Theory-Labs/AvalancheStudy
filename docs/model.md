# The model

## Release areas

`src/avalanche/release_areas.py` finds every slope that is steep and smooth enough to release a slab, on the 10 m surface.
The rules are simplified from Bühler and others (2018):

- Slope between 30 and 60 degrees.
- Vector ruggedness under 0.06 over a 50 m window, which drops cliffs, icefalls and broken rock.
- Tree cover under 30%.
- Patches under 1,000 m² dropped.

What is left is cut into units by SLIC, a superpixel clustering method, on position, aspect and slope, with a target of
15,000 m², so that each unit is compact and faces one way. There are 10,668, covering 106 km² on the map, or 9,900 m² each on
average.

## Flow solver

The flow is a single layer of snow, averaged over its depth. Each cell of the terrain grid holds the vertical thickness `h`
and the horizontal discharge `q = h u`. With `b` the height of the ground and `c² = 1 / (1 + |∇b|²)` the squared cosine of
the slope:

```
dh/dt + div q = 0
dq/dt + div(q q / h) + div(½ G h²) = −g_eff c² h ∇b − friction
```

- `G = g c² (I − c² ∇b ∇bᵀ)` is the pressure term. Pressure is hydrostatic normal to the ground, so on a slope it pushes
  less along the fall line than along the contour.
- `g_eff = g + uᵀ H u` adds the load where the ground curves under the flow. `H` is the second derivative of the surface
  after Gaussian smoothing with a standard deviation of 20 m. `g_eff` is limited to between 0 and 3 `g`.
- Friction is Voellmy's, with the cohesion term RAMMS uses. Per unit mass it is
  `μ N + g |U|² / (ξ h_n) + (1 − μ) (N₀ / ρ h_n) (1 − exp(−ρ h_n N / N₀))`, where `N = g_eff c` is the normal load per unit
  mass, `U` the velocity along the ground, `h_n = c h` the thickness normal to it, `N₀` the cohesion and `ρ` = 300 kg/m³ the
  density of the flow.

The scheme is a finite-volume one:

- Minmod-limited reconstruction of `h` and `u`, and Rusanov fluxes.
- Heun's two-stage time step, with a step length from the fastest wave.
- Friction applied implicitly after each stage, so a flow can come to a complete stop.
- No numerical diffusion between two cells at rest, so a deposit doesn't creep.

A run ends when the flow's momentum falls below 5% of its peak, or after 600 s.

### Friction values

μ and ξ follow the release volume and are the published Swiss ones, with no tuning. They are the "frequent" set of Bühler
and others (2018), which equals the RAMMS table for open slopes above 1,500 m at a 10-year return period. The cohesion is
50 Pa, as in Bühler and others (2022).

| Release volume | μ | ξ (m/s²) |
|---|--:|--:|
| Under 5,000 m³ | 0.29 | 1,500 |
| 5,000 to 25,000 m³ | 0.26 | 2,000 |
| 25,000 to 60,000 m³ | 0.225 | 2,500 |
| 60,000 m³ and over | 0.18 | 3,000 |

## The atlas

`avalanche atlas` lets a slab 1 m thick, measured normal to the slope, go from every release area in turn. Each run is alone
on the mountain. For each one it stores the fall, the reach, the runout angle, the top speed, the duration and the area
reached by 10 cm or more.

## The solver in the browser

`app/src/solver.wgsl` follows `src/avalanche/flow.py` step for step, in the same order and with the same constants. Two
details keep the two together:

- `app/src/terrain.ts` computes the slopes and curvature in 64-bit arithmetic, the way NumPy and SciPy do, and stores them as
  32-bit numbers. Both solvers then start from the same values.
- The browser works in a window around the run. The terrain terms are computed over a margin as well, so every value inside
  the window equals the one computed over the whole mountain.

Each time step is five compute dispatches. The simulation clock is kept on the GPU, and the page reads it back a frame
or two later.

## The powder cloud

The cloud is for display only. It is a second depth-averaged layer, of the kind used for turbidity currents and powder-snow
avalanches (Parker and others 1986; Fukushima and Parker 1990), on a 20 m grid. The coupling is one way: the flow solver's
results are the same with the cloud on or off.

- The weight of its snow drives the cloud downhill. The ground drags on it, with a coefficient of 0.004.
- It takes in air at its top at the rate Parker and others (1987) measured.
- Where the flow under it runs faster than 10 m/s, it throws new snow into the cloud, up to about 15 cm of the snow cover.
- Above 8 m/s its snow settles at 0.3 m/s, with the concentration at the ground taken as 1.5 times the mean. Vicari and Issler
  (2024) used 0.15 m/s for the avalanche at Lom. Between 8 and 3 m/s the turbulence that holds the grains up fades, and below
  3 m/s they fall as in still air, at 0.6 m/s.

The rate at which snow is thrown up, the depth of new snow and the two speeds above are chosen, not measured. They give 1.5 to
1.7 kg of snow per cubic meter on average in the first seconds, and less than 1 after about 20 s. Issler (1998) gives 1 to
10 kg/m³ for the suspension layer of real avalanches.

## The sound

The sound is synthesized, not recorded or simulated. Filtered noise follows the power that the speed-squared part of the
friction takes out of the flow. It reaches the camera late, at 330 m/s, and gets quieter and duller with distance.

## References

- Bühler, Y., and others (2018). Automated snow avalanche release area delineation – validation of existing algorithms and
  proposition of a new object-based approach for large-scale hazard indication mapping. *Natural Hazards and Earth System
  Sciences* 18, 3235–3251. [doi:10.5194/nhess-18-3235-2018](https://doi.org/10.5194/nhess-18-3235-2018)
- Bühler, Y., and others (2022). Automated avalanche hazard indication mapping on a statewide scale. *Natural Hazards and
  Earth System Sciences* 22, 1825–1843. [doi:10.5194/nhess-22-1825-2022](https://doi.org/10.5194/nhess-22-1825-2022)
- Fukushima, Y., and Parker, G. (1990). Numerical simulation of powder-snow avalanches. *Journal of Glaciology* 36, 229–237.
  [doi:10.3189/s0022143000009485](https://doi.org/10.3189/s0022143000009485)
- Issler, D. (1998). Modelling of snow entrainment and deposition in powder-snow avalanches. *Annals of Glaciology* 26,
  253–258. [doi:10.3189/1998aog26-1-253-258](https://doi.org/10.3189/1998aog26-1-253-258)
- Parker, G., Fukushima, Y., and Pantin, H. M. (1986). Self-accelerating turbidity currents. *Journal of Fluid Mechanics*
  171, 145–181. [doi:10.1017/S0022112086001404](https://doi.org/10.1017/S0022112086001404)
- Parker, G., Garcia, M., Fukushima, Y., and Yu, W. (1987). Experiments on turbidity currents over an erodible bed. *Journal
  of Hydraulic Research* 25, 123–147. [doi:10.1080/00221688709499292](https://doi.org/10.1080/00221688709499292)
- Vicari, H., and Issler, D. (2024). MoT-PSA: a two-layer depth-averaged model for simulation of powder snow avalanches on
  3-D terrain. *Annals of Glaciology* 65. [doi:10.1017/aog.2024.10](https://doi.org/10.1017/aog.2024.10)
- RAMMS::Avalanche user manual and friction parameters, WSL Institute for Snow and Avalanche Research SLF.
  [ramms.ch](https://ramms.ch/)
