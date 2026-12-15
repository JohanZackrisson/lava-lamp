# Lava lamp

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
  about two and a half minutes the whole pool lifts off the bottom: the wax is still as runny
  cold as warm, and nothing (no coil yet) holds the pool down. Milestone 5 adds both.

Milestone 2, the lamp-shaped bottle, is parked: the first attempt (cells outside the glass made
solid, a staircase wall) lets a flow start along the stepped walls in liquid that should stay
still. Heat came first because it matters more.

Next: milestone 5, wax behaviour (viscosity and melting with temperature, the coil, blobs that
bounce), or back to the bottle shape.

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
as Weymouth–Yue do for the volume fraction, so a uniform temperature stays exactly uniform. Then
it conducts, explicitly (heat conducts so slowly that its time-step limit, seconds, never binds),
with the harmonic mean of the two cells' conductivities on each face. The boundary conditions:

- bottom: the bulb's power times its efficiency (35 W × 50%), per metre of the slice's nominal
  depth (its width), as a bell-shaped flux under the centre, normalised on the grid so exactly
  that much goes in;
- side walls: loss `hWall·(T - Troom)` through the air film and the glass, none on the bottom
  tenth (inside the base), plus `hFan` on the top third;
- top: the cap, `hCap + hFan`.

Each wall loss is in series with the conduction across the half cell between the cell centre and
the wall, so the steady state of a slab heated below and cooled above is exact at the cell
centres. The solvers report the heat stored above room temperature, the heat lost now, and the
hottest and coldest cell, and the page shows them.

**Buoyancy.** Each liquid's density is `ρ_i(T) = ρ_i·(1 - β_i·(T - Tref))`, with `rho1`,
`rho2` the densities at `Tref` = 20 °C and β from Walker's patent (wax 6.8e-4, liquid
5.7e-4 per K). Gravity acts on the difference from a fixed reference density (the rest of the
weight goes into the pressure), computed as a difference directly so 32-bit floats keep the
parts per million that drive the flow. The pressure equation and the inertia use the full
density.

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
| `tests/unit/physics.test.ts` | PLIC cut volumes, initial interface and wax pool, grid and multigrid layout, body force, time-step limit, step splitting, two-layer wave theory, lamp defaults, bulb heat input, conduction time-step limit |
| `tests/gpu/conservation.test.ts` | each liquid's volume is conserved (drift < 1e-5) and F stays in [0, 1] while the interface overturns |
| `tests/gpu/rest.test.ts` | a level interface stays at rest, with the right hydrostatic pressure gradient in each layer |
| `tests/gpu/surface-tension.test.ts` | a static drop has the Laplace pressure jump σ/R (within 1.5%), and spurious currents stay below 5e-5 m/s |
| `tests/gpu/interfacial-wave.test.ts` | a standing wave oscillates within 3% of linear theory and decays slowly |
| `tests/gpu/engines-agree.test.ts` | WebGL2 and WebGPU give the same fields (pressure up to a constant) after 300 steps |
| `tests/gpu/solver.test.ts` | reset, changing the grid, changing parameters while running, the CFL time-step limit |
| `tests/gpu/heat.test.ts` | conduction reaches the exact steady profile of a slab heated below and cooled above (within 0.2%); stored heat changes by exactly heat in minus heat out; the flow carries heat without new hot or cold spots and keeps a uniform temperature uniform; both engines give the same temperature field |
| `tests/gpu/buoyancy.test.ts` | a layer heated from below starts to convect within 5% of the textbook Rayleigh number (1296, fixed flux below, fixed temperature above); a wax blob warmer than 50 °C rises, a cooler one sinks, one at the crossover stays still; a liquid warmer above than below stays at rest |
| `tests/gpu/lamp.test.ts` | with the lamp's liquids: cold wax rests at the bottom; wax lighter than the liquid rises out of the pool, and does not touch the side walls when the liquid wets the glass |

The solver tests keep liquid-sim's water and oil (`tests/shared/reference.ts`), so the reused
solver is checked against the same known answers it was validated with.
