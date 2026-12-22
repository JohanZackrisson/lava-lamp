# Lava lamp

Live demo: https://johanzackrisson.github.io/lava-lamp/

A realistic 2D simulation of a lava lamp: wax in a glycol-water liquid inside the classic
tapered bottle, heated by a bulb at the bottom and cooled by room air at the top. It runs in the
browser on the GPU (WebGPU, with WebGL2 as a fallback), and builds on the two-liquid solver from
[liquid-sim](https://github.com/JohanZackrisson/liquid-sim).

- [docs/PLAN.md](docs/PLAN.md): the plan. It covers the physics, the real fluids and additives,
  the 2D model, the container shape, heating and cooling, material properties, milestones and tests.

Priorities: physical realism first. Rendering stays plain flat colours until the simulation
behaves like a real lamp.

## Status

Milestones 1, 3 and 4 of 6 (see the build plan in docs/PLAN.md) are done:

- **1:** liquid-sim's solver, without the tank motion, phone tilt and ray-traced look, with the
  liquids renamed to wax (liquid 1, `F` is the wax fraction) and glycol-water (liquid 2), in a
  plain rectangular container 10 cm wide and 30 cm tall.
- **3:** a temperature field. The bulb heats the bottom, the glass and the cap lose heat to the
  room, and the flow carries the heat. The *Heat* view shows it.
- **4:** buoyancy from temperature. Each liquid's density falls linearly as it warms, the wax's
  faster, so the wax turns lighter than the liquid above about 50 °C. In the warm-lamp start
  (everything at 45 °C) the bulb heats the bottom of the pool, plumes of wax rise, and after
  about two and a half minutes the whole pool lifted off the bottom, as the wax was as runny cold
  as warm. Milestone 5 (under way) fixes that.
- **5, first part:** the wax melts. It is solid below 40 °C and fully molten at 48 °C, takes
  200 J/g of latent heat to melt, and solid or part-melted wax is held in place (the
  enthalpy–porosity method). Molten wax and the liquid thin as they warm, and the interfacial
  tension falls. The bulb's heat now comes in through the whole base: the bottom and the bottom
  tenth of the side walls. A *warmed-up* start puts both liquids where the bulb's heat
  balances the losses (about 56 °C), so the molten wax is lighter and lifts off at once, and
  snapshots (remembered in the browser or saved to a file) let a run carry on later. A *wax at
  top and bottom* start adds a wax layer under the cap, so the bulb's heating and the cap's
  cooling act at once: the pool rises and the top layer sinks as it cools below 50 °C. A
  *thermal time-lapse* factor divides both heat capacities and the latent heat, so heat moves
  that many times faster while the flow stays the same; the *fast lamp* preset uses 30× (with
  a thinner pool, a 70 W bulb, more cooling at the top and wax melting at 35–42 °C) and cycles
  wax up and down about once a minute.
  The bulb heats the bottom tenth of the lamp through its volume and the fan and cap cool the
  top 10% through its volume (both zones adjustable, with the same totals); the side glass
  loses nothing by default, and the panel shows where the lamp settles. The defaults (from
  Zeta's lamp at 64 s): a pool 30% of the height, heat at its real speed (no time-lapse;
  set one with the slider), surfactant 0.15 (films between blobs drain 5.5× slower than clean ones), pockets and
  specks under 9 cells removed. Still to come: the coil, and blobs that bounce.

Milestone 2, the lamp-shaped bottle, is parked: the first attempt (cells outside the glass made
solid, a staircase wall) lets a flow start along the stepped walls in liquid that should stay
still. Heat came first because it matters more.

Next: the rest of milestone 5 (the coil, blobs that bounce off each other), then the bottle shape.

## Getting started

```
npm install
npm run dev        # development server with hot reload, at http://localhost:5173
npm run build      # type-check, then write the self-contained page dist/index.html
npm run preview    # serve the built page
npm run typecheck  # type-check only
```

Add `#webgl` to the address to force the WebGL2 engine.

## Project layout

```
index.html                  page shell (Vite entry)
src/
  main.ts                   creates the Vue app
  App.vue                   page layout
  style.css                 page styles
  controller.ts             runs the simulation for the page: engine choice, main loop,
                            settings → solver, statistics for the read-outs, profiling
  composables/
    useFullScreen.ts        full screen, with a fill-the-window fallback for iPhone Safari
  components/               canvas and read-outs, controls, info cards
  sim/                      the solver, independent of Vue
    physics.ts              parameters (lamp defaults), body force, time-step limit, grid,
                            initial wax pool, theory
    types.ts                the Solver interface both engines implement
    webgl/                  WebGLSim: GLSL kernels, one time step, multigrid, drawing
    webgpu/                 WebGPUSim: the same solver on compute shaders
tests/
  shared/reference.ts       liquid-sim's water and oil, used by the solver tests
  unit/                     tests of the physics helpers (Node)
  gpu/                      tests of both solvers (headless Chrome)
```

## The method

Two-phase incompressible Navier–Stokes on a staggered (MAC) grid, as in liquid-sim:
geometric volume-of-fluid with PLIC reconstruction and Weymouth–Yue conservative advection
(each liquid's volume is conserved to round-off), height-function surface tension with
balanced-force CSF, SSP-RK2 with 3rd-order upwind advection and variable viscosity, and a
variable-density pressure projection by geometric multigrid. The header comment of
`src/sim/webgl/solver.ts` describes one time step in detail. Units are SI.

**Glass wetting.** The glycol-water liquid wets the glass and the wax does not, so wax should
not cling to the walls. The curvature kernels treat the cells beyond the walls as liquid
(`wetting` = 1, a contact angle of 180° on the wax side): where a wax surface meets the glass,
surface tension pulls it away. `wetting` = 0 gives liquid-sim's 90° walls, which the solver tests
keep.

**Heat.** Temperature `T` (°C) lives at the cell centres. Each step it is carried by the same
face velocities and in the same two directional sweeps as the interface, in conservative form
with a van Leer limited face value; the dilation term uses the value from the start of the step,
as Weymouth–Yue do for the volume fraction, so a uniform temperature stays exactly uniform. In
cells that hold both liquids, each has its own temperature (the texture keeps the mixture `T`,
which everything else reads, and `D` = T_wax − T_water), and each liquid's heat moves with that
liquid's own volume through the face: the wax with the same PLIC flux as the interface, the water
with the rest. A drop a few cells across therefore takes its heat along as it moves; with one
temperature per cell its rim cells averaged it with the liquid's, which the liquid then left
behind (a 2 mm drop lost half its excess heat in 2 s that way, with conduction off). Inside a
mixed cell the two temperatures relax towards each other through the interface (length ~h, the
liquids' centres F·h/2 and (1−F)·h/2 from it). With the wax frozen (`freezeF`), `T` moves as one
field. Then
it conducts, explicitly (heat conducts so slowly that its time-step limit, seconds, never binds),
with the harmonic mean of the two cells' conductivities on each face. The boundary conditions:

- bottom and the bottom tenth of the side walls (the part inside the base, which surrounds the
  bulb): the bulb's power times its efficiency (35 W × 50%), per metre of the slice's nominal
  depth (its width), spread evenly (`lampWidth` can focus it under the centre instead),
  normalised on the grid so exactly that much goes in;
- side walls above the base: loss `hWall·(T - Troom)` through the air film and the glass, plus
  `hFan` on the cooled zone (the top 10%; 0 by default, as in a real lamp);
- top: the cap, `hCap + hFan`.

Each wall loss is in series with the conduction across the half cell between the cell centre and
the wall, so the steady state of a slab heated below and cooled above is exact at the cell
centres. The solvers report the heat stored above room temperature, the heat lost now, and the
hottest and coldest cell, and the page shows them.

**Buoyancy.** Each liquid's density is `ρ_i(T) = ρ_i·(1 - β_i·(T - Tref))`, with `rho1`,
`rho2` the densities at `Tref` = 20 °C and β of wax 2.0e-3 and liquid 2.0e-4 per K (Walker's
patent gives 6.8e-4 and 5.7e-4; the larger gap makes buoyancy follow temperature more strongly). Gravity acts on the difference from a fixed reference density (the rest of the
weight goes into the pressure), computed as a difference directly so 32-bit floats keep the
parts per million that drive the flow. The pressure equation and the inertia use the full
density.

**Melting.** The enthalpy–porosity method (Voller & Prakash 1987). The wax's molten fraction
`fl` rises linearly from 0 at `Tsolid` (40 °C) to 1 at `Tliquid` (48 °C). Conduction adds heat
as enthalpy: across the melt range the latent heat (200 J/g) raises the heat capacity tenfold,
and a step that crosses `Tsolid` or `Tliquid` is split there, so exactly the heat conducted in
goes in. Solid and mushy wax feel a drag `mushC·(1-fl)²/(fl³+mushEps)` per unit volume, applied
implicitly in the momentum step and in the pressure equation's coefficients (so the projection
sees solid wax as a very heavy liquid): solid wax creeps at under a micrometre per second, molten
wax moves freely. The model holds solid wax where it is, as in a lamp's frozen pool. Set wax is also denser than
molten wax (`meltShrink`, 10%), so wax that is setting gets heavier and sinks before it is held. The melt range, 40–48 °C, follows the patents (fluid at 45–50 °C).

**Viscosity and tension with temperature.** `mu_i(T) = mu_i·exp(-muSlope_i·(T - 50 °C))` (wax
halves about every 23 K, held at its 48 °C value below that; the liquid goes from about 2 mPa·s
at 20 °C to 1 at 50), and `sigma(T) = sigma·(1 - 0.01·(T - 50 °C))` (1e-4 N/m per K). The Marangoni force of a
varying tension is not included yet.

Heat is carried as temperature, so where wax and liquid (with different heat capacities) swap
places, the total heat is conserved only approximately; without flow the balance is exact.

The rotation terms of liquid-sim's moving tank are still in the kernels, always zero here; they
go when the solver is reworked for heat transport (milestone 3).

## Tests

```
npm test              # everything
npm run test:unit     # physics helpers only, in Node
npm run test:gpu      # both solvers in headless Chrome
```

The GPU tests run every check on both engines (WebGL2 and WebGPU) in your installed Google
Chrome through Playwright, on SwiftShader (Chrome's CPU implementation), so they give the same
results on every machine. Set `HARDWARE_GPU=1` to run them on the graphics card instead.

| File | What it checks |
|---|---|
| `tests/unit/physics.test.ts` | PLIC cut volumes, initial interface and wax pool, grid and multigrid layout, body force, time-step limit, step splitting, two-layer wave theory, lamp defaults, bulb heat input, conduction time-step limit, melting and latent heat, viscosity and tension with temperature, snapshot files, warm-start temperature |
| `tests/gpu/conservation.test.ts` | each liquid's volume is conserved (drift < 1e-5) and F stays in [0, 1] while the interface overturns |
| `tests/gpu/rest.test.ts` | a level interface stays at rest, with the right hydrostatic pressure gradient in each layer |
| `tests/gpu/surface-tension.test.ts` | a static drop has the Laplace pressure jump σ/R (within 1.5%), and spurious currents stay below 5e-5 m/s |
| `tests/gpu/interfacial-wave.test.ts` | a standing wave oscillates within 3% of linear theory and decays slowly |
| `tests/gpu/engines-agree.test.ts` | WebGL2 and WebGPU give the same fields (pressure up to a constant) after 300 steps |
| `tests/gpu/solver.test.ts` | reset, changing the grid, changing parameters while running, the CFL time-step limit |
| `tests/gpu/heat.test.ts` | conduction reaches the exact steady profile of a slab heated below and cooled above (within 0.2%); stored heat changes by exactly heat in minus heat out; the flow carries heat without new hot or cold spots and keeps a uniform temperature uniform; both engines give the same temperature field |
| `tests/gpu/buoyancy.test.ts` | a layer heated from below starts to convect within 5% of the textbook Rayleigh number (1296, fixed flux below, fixed temperature above); a wax blob warmer than 50 °C rises, a cooler one sinks, one at the crossover stays still; a liquid warmer above than below stays at rest |
| `tests/gpu/melting.test.ts` | solid wax stays in place even when 3% lighter than the liquid, and rises once molten; heating a slab of wax puts every joule into sensible plus latent heat, and without latent heat the same heat makes it far hotter |
| `tests/gpu/state.test.ts` | a run saved to a snapshot and loaded into a fresh solver carries on exactly as the original |
| `tests/unit/inclusions.test.ts` | pockets of liquid in the wax and specks of wax below the size are removed with the volume kept (also when the body taking it is small) and no hot spot left; larger ones, the wall film and the film between two blobs are left alone |
| `tests/gpu/inclusions.test.ts` | a two-cell pocket of liquid inside a resting pool is filled at the next round, with the volume kept and the pool still at rest (blobs on and off); a pocket just above the size is kept and, with the small-body curvature, stays still |
| `tests/gpu/small-drops.test.ts` | with the lamp's liquids, a 2 mm drop (2.6 cells of radius) stays round as it rises, at the speed a finer grid gives, and drops of 1.3 and 2.6 cells of radius stay still without gravity, also two side by side 3–9 cells apart; a rising warm drop keeps its heat when nothing conducts |
| `tests/gpu/lamp.test.ts` | with the lamp's liquids: cold wax rests at the bottom; wax lighter than the liquid rises out of the pool, and does not touch the side walls when the liquid wets the glass |

The solver tests keep liquid-sim's water and oil (`tests/shared/reference.ts`), so the reused
solver is checked against the same known answers it was validated with.
