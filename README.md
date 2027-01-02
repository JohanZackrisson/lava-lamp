# Lava lamp

Live demo: https://johanzackrisson.github.io/lava-lamp/

<p align="center">
  <img src="docs/images/screenshot.png" width="50%" alt="A column of wax rising from the pool towards a blob at the top, as wax (left) and as temperature (right)">
</p>

A realistic 2D simulation of a lava lamp: wax in water with glycol inside a plain rectangular
container 10 cm wide and 30 cm tall, heated by a bulb at the bottom and cooled by room air at the
top. It runs in the browser on the GPU (WebGPU, with WebGL2 as a fallback), and builds on the
two-liquid solver from [liquid-sim](https://github.com/JohanZackrisson/liquid-sim).

- [docs/ALGORITHM.md](docs/ALGORITHM.md): how it works, step by step.
- [docs/PLAN.md](docs/PLAN.md): the plan. It covers the physics, the real fluids and additives,
  the 2D model, the container shape, heating and cooling, material properties, milestones and tests.

Priorities: physical realism first. Rendering stays plain flat colours until the simulation
behaves like a real lamp.

## What it does now

- **Heat.** A 40 W bulb puts half its power into the bottom tenth of the lamp. The side glass
  above the base and the metal cap lose heat to a 22 °C room, at realistic rates (no fan by
  default). The flow carries the heat and it conducts through both liquids. The panel shows where
  the lamp settles: about 57 °C with the defaults.
- **Buoyancy.** Each liquid gets lighter as it warms, the wax ten times faster, so the wax is
  lighter than the liquid above about 50 °C and heavier below.
- **Melting.** The wax is set below 40 °C and fully molten at 48 °C, takes 200 J/g of latent heat
  to melt, and set wax is held in place and is 10% denser. Molten wax and the liquid thin as
  they warm, and the tension between them falls.
- **Blobs.** Blobs that touch are held apart by a film of liquid, which drains spot by spot: faster
  the harder they press and the smaller the contact. It breaks where it is thinnest and opens from
  there, so the blobs merge without trapping liquid. Blobs that part sooner bounce, and the film
  refills. Blobs at rest against each other merge within seconds. A surfactant setting slows the
  draining. The liquid wets the glass and the wax does not,
  but the wax wets the bottom, which stands in for the coil. Specks and pockets too small for the
  grid are removed, with their volume kept.
- **Presets:**
  - *Warmed-up lamp* (the default): a pool 30% of the height, with the wax at the crossover and
    the liquid 2 °C under it, so the wax starts to rise at once.
  - *Wax at top and bottom*: a second layer of wax under the cap, and a temperature from 3 °C
    over the crossover at the bottom to 2 °C under it at the top, so the pool rises and the top
    layer sinks.
  - *Fast lamp (time-lapse)*: heat moves 30 times faster than the flow, with a thinner pool, a
    70 W bulb heating the bottom half, the top third cooled and wax melting at 35–42 °C. Wax
    cycles up and down about once a minute.
  - *Two blobs collide*: a blob 2 °C over the crossover rises into one 2 °C under it as that one sinks,
    with no heating or cooling.
- **Snapshots and settings files.** A run can be remembered in the browser or saved to a file and
  carried on later, with the films between the blobs as they were, and the settings of a lamp can be
  saved and loaded as a preset.
- **Views:** liquids, heat, vorticity, speed and blobs, at a chosen playback speed and in full
  screen. The Blobs view draws each blob in the colour group the solver keeps it in, and the film
  between two touching ones spot by spot, from blue (new) to yellow (about to break), and red where
  it has opened.

### Milestones

Milestones 1, 3 and 4 of the 6 in docs/PLAN.md are done, and 5 (wax behaviour) is mostly done:
melting, the blobs and the wetting are in. Milestone 2, the lamp-shaped bottle, is parked: the
first attempt (cells outside the glass made solid, a staircase wall) let a flow start along the
stepped walls in liquid that should stay still. Heat came first because it matters more.

Next: the bottle shape.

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
  components/               canvas and read-outs, controls, heat balance, buoyancy plot
  sim/                      the solver, independent of Vue
    physics.ts              parameters (lamp defaults), body force, time-step limit, grid,
                            initial wax pool, heat balance, theory
    blobs.ts                blob bookkeeping: colours, contacts, film drainage, merging
    inclusions.ts           removes specks of wax and pockets of liquid too small for the grid
    settings.ts             settings files
    state.ts                snapshots: saving and restoring a run
    types.ts                the Solver interface both engines implement
    webgl/                  WebGLSim: GLSL kernels, one time step, multigrid, drawing
    webgpu/                 WebGPUSim: the same solver on compute shaders
docs/                       the plan, how it works, images
tests/
  shared/reference.ts       liquid-sim's water and oil, used by the solver tests
  unit/                     tests of the physics helpers (Node)
  gpu/                      tests of both solvers (headless Chrome)
```

## The method

Two-phase incompressible Navier–Stokes on a staggered (MAC) grid, as in liquid-sim: geometric
volume-of-fluid with PLIC reconstruction and Weymouth–Yue conservative advection (each liquid's
volume is conserved to round-off), height-function surface tension with balanced-force CSF,
SSP-RK2 with 3rd-order upwind advection and variable viscosity, and a variable-density pressure
projection by geometric multigrid. On top of that come a temperature field carried by the flow
and conducted, buoyancy from temperature, melting by the enthalpy–porosity method (Voller &
Prakash 1987), and blob colours that keep touching blobs apart until the film between them
has drained and opened. Units are SI.

[docs/ALGORITHM.md](docs/ALGORITHM.md) explains each step, and the header comment of
`src/sim/webgl/solver.ts` describes one time step in detail. The values and where they come from
are in `DEFAULTS` in `src/sim/physics.ts` and in docs/PLAN.md.

Known gaps: the Marangoni force of a varying tension is not included, the film between two blobs
holds them together less than a real one (its stiffness is limited by the time step) and its drainage
times are estimates, heat is carried as
temperature so the total is conserved only approximately where wax and liquid swap places, and
the rotation terms of liquid-sim's moving tank are still in the kernels, always zero.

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
| `tests/unit/blobs.test.ts` | a piece that pinches off gets a colour of its own; touching blobs join once the film has drained, and a contact that ends early counts as a bounce; the film drains fastest where the blobs are closest and warmest, opens from there with each blob's volume kept, and refills once they part, faster the wider the gap; pressing harder and a narrower contact drain it sooner, and a pull refills it or tears it; blobs that only rest together still drain it; a half-drained film carries on after a snapshot; cold, skinned blobs take longer to join; the colours add up to the wax fraction |
| `tests/unit/settings.test.ts` | settings files round-trip every parameter, ignore unknown keys and wrong types, run older files as they were saved, and refuse other files |
| `tests/gpu/blobs.test.ts` | two colliding blobs stay apart until the film has drained, then join; with a stiffer film they bounce; a small blob merges with a large one while it slides along it, and a snapshot taken meanwhile keeps the film; a single drop moves exactly as with one wax field |
| `tests/gpu/walls.test.ts` | a drop resting against the glass is lifted off it with its volume kept, and stays put without the film |
| `tests/unit/inclusions.test.ts` | pockets of liquid in the wax and specks of wax below the size are removed with the volume kept (also when the body taking it is small) and no hot spot left; larger ones, the wall film and the film between two blobs are left alone |
| `tests/gpu/tiles.test.ts` | the WebGPU kernels that do several rounds in one dispatch (used on graphics cards) give the same fields as a round per dispatch (used on software adapters, like the one these tests run on) |
| `tests/gpu/inclusions.test.ts` | a two-cell pocket of liquid inside a resting pool is filled at the next round, with the volume kept and the pool still at rest (blobs on and off); a pocket just above the size is kept and, with the small-body curvature, stays still |
| `tests/gpu/small-drops.test.ts` | with the lamp's liquids, a 2 mm drop (2.6 cells of radius) stays round as it rises, at the speed a finer grid gives, and drops of 1.3 and 2.6 cells of radius stay still without gravity, also two side by side 3–9 cells apart; a rising warm drop keeps its heat when nothing conducts |
| `tests/gpu/corner.test.ts` | without gravity, a small blob comes to rest in a corner, beside a pool on the same floor, and between a bigger blob and the glass; two blobs a few cells apart on the floor spread until they meet, and merge |
| `tests/gpu/lamp.test.ts` | with the lamp's liquids: cold wax rests at the bottom; wax lighter than the liquid rises out of the pool, and does not touch the side walls when the liquid wets the glass |

The solver tests keep liquid-sim's water and oil (`tests/shared/reference.ts`), so the reused
solver is checked against the same known answers it was validated with.
