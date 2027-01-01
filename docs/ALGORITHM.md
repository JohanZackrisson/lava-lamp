# How it works

The lamp is a two-dimensional slice: a rectangle of wax and water with glycol, heated at the
bottom and cooled at the top. Everything runs on the GPU, in WebGPU where the browser has it and
in WebGL2 otherwise. Both engines run the same steps, and the tests check that they agree.

## The grid

The container is divided into square cells, 128 across by default (`nx`). Each cell holds:

- **F**, the fraction of the cell filled with wax (0 is all liquid, 1 all wax);
- **T**, the temperature;
- **P**, the pressure.

The velocities live on the cell faces (a staggered, or MAC, grid): the horizontal velocity `u` on
the left and right faces, the vertical velocity `v` on the top and bottom faces. This keeps
pressure and velocity tightly coupled, so the flow has no checkerboard noise.

## One time step

Each step, in order:

1. **Move the interface** with the flow (volume of fluid).
2. **Move and conduct the heat**, with the bulb, the losses and the latent heat of melting.
3. **Measure the curvature** of the interface, for the surface tension.
4. **Update the velocities** in two stages, each followed by a pressure projection.

The step length is the shortest of four limits, worked out every step:

- the flow may cross at most half a cell (CFL 0.5);
- the shortest capillary wave on the interface must be resolved;
- explicit viscosity must stay stable;
- explicit heat conduction must stay stable.

Moving the interface and the heat is done as two one-directional sweeps, x then y. The order
alternates from step to step, so neither direction is favoured.

## 1. The interface: volume of fluid

The wax is tracked by its volume fraction F, not by a list of points on its surface. In each
cell the surface is a straight line (PLIC, piecewise linear interface calculation).

- **Direction:** the line's normal comes from F in the neighbouring cells (mixed Youngs and
  centred differences).
- **Position:** the line is placed so that the cell holds exactly its volume F.
- **Flux:** in each sweep, the wax crossing a face is the part of the cell's wax on the far side
  of the line, within the distance the flow moves in one step.

The Weymouth and Yue split makes the sweeps conservative. The wax's volume is kept to round-off:
the panel's "wax volume drift" stays near 1e-7.

## 2. Heat

Temperature is carried with the flow by the same kind of sweeps, using a limited scheme that
neither overshoots nor makes new extremes. It is then conducted, each cell with the conductivity
of its own mix of wax and liquid.

- **Two temperatures in mixed cells:** a cell that holds both liquids keeps a temperature for
  each: `T`, their mix (what everything else reads), and `D` = T_wax − T_water. In each sweep the
  wax's heat moves with the same volume of wax as the interface (the PLIC flux), and the
  water's with the rest of the face's volume. So a drop a few cells across takes its heat along
  as it moves. With one temperature per cell, its rim cells averaged the drop's heat with the
  liquid's, and the liquid carried it off: a 2 mm drop lost half its extra heat in 2 s that way,
  even with conduction off.
- **Between the two:** conduction between cells uses the mixed `T` and warms both liquids of a
  cell alike. Then, inside the cell, `D` relaxes through the interface, taken as one cell long,
  with the liquids' centres F·h/2 and (1−F)·h/2 from it. A thin sliver of one liquid takes the
  other's temperature almost at once.

- **Bulb:** heat goes into the bottom tenth of the lamp through its volume, about half the bulb's
  power.
- **Glass:** the side glass loses `hWall·(T − Troom)` above the base.
- **Cap:** the cap loses `hCap·(T − Troom)` at the top. An optional fan adds `hFan` on the cooling
  zone.
- **Melting:** this uses an enthalpy method. Between `Tsolid` and `Tliquid` the wax takes up its
  latent heat (200 J/g) and its temperature barely rises. Set wax holds that heat until it melts
  again.

The time-lapse slider divides every heat capacity and the latent heat by its factor, so heat
moves that many times faster while the flow keeps its real speed. With "keeps conduction real"
on, the conductivities are divided too. Heat then spreads inside the wax and the liquid at the
real rate, and only the bulb and the losses speed up.

## 3. Curvature and surface tension

The interfacial tension pulls on the surface in proportion to its curvature.

- **Height functions:** the curvature comes from height functions. Next to each interface cell,
  F is summed up a column of seven cells, on three neighbouring columns, which gives the
  surface's height to sub-cell accuracy. The curvature is the second derivative of those heights.
- **Steep surfaces:** where the surface is steep the columns run sideways instead.
- **Fallback:** where no clean column exists, the curvature is filled in from the neighbours.
- **Small bodies:** a drop or pocket up to 10 cells across, not standing on the floor, is too small
  for height functions. Its curvature comes from a circle fitted through the middles of its own
  interface segments within 5 cells. The part of that curvature
  that would push the body as a whole is taken out. Which bodies count as small is decided per
  body: each cell first finds the extent of the wax (or liquid) connected to it, so every cell of
  a body decides alike. When this was decided per cell, two small blobs 5–10 cells apart pushed
  each other away (`tests/gpu/small-drops.test.ts` checks that case). A small blob keeps the fit
  while it touches another blob; against the glass, its face on the glass counts as surface too,
  and only the push along the glass is taken out. On the floor the fit doesn't apply, because it
  knows nothing of the angle at which the wax meets the floor (`tests/gpu/corner.test.ts`).
- **Two blobs on the floor:** wax spreads on the floor, except in the columns where another blob
  stands there too. Otherwise both were pulled over the same cells and kept throwing each other off.
  Short of that both spread, so two blobs near each other on the floor meet, and merge once the film
  between them has drained.

The force is applied as balanced-force CSF (continuum surface force). It enters the momentum
equation exactly the way the pressure gradient does, so a drop at rest stays nearly at rest:
the spurious currents that plague simpler schemes stay tiny.

At the walls, the columns use ghost cells:

- **Glass:** "Liquid wets the glass" sets the contact angle the curvature sees there.
- **Liquid film:** a small push keeps a thin film of liquid between the wax and the glass.
- **Bottom:** "Wax wets the bottom" lets the pool spread over the base. It stands in for the
  metal coil a real lamp has there, which keeps molten wax from clinging as a tight drop.

## 4. The flow: Navier–Stokes

The velocities follow the incompressible Navier–Stokes equations with variable density and
viscosity. The forces are:

- **Advection,** third-order upwind.
- **Viscosity,** with the full stress tensor. Each liquid thins as it warms. Across the interface
  the viscosity is averaged harmonically. The film between two blobs is stiffer, see below.
- **Surface tension,** from step 3.
- **Buoyancy,** from the density. Each liquid's density falls linearly as it warms, the wax ten
  times faster than the water, so warm wax turns lighter than the water around it and cold wax
  heavier. Set wax is 10% denser again.
- **Drag in set wax:** a Carman–Kozeny drag holds set and mushy wax in place. It is taken
  implicitly, so even a very large drag is stable. Molten wax feels none.

Time stepping is SSP-RK2. Two stages each take an explicit step and then project. The second
stage averages with the start of the step.

**Pressure projection.** After each stage the velocity is made divergence-free. A Poisson equation
for the pressure, with coefficients 1/ρ that jump by the density ratio across the interface, is
solved by geometric multigrid on the GPU. Red–black SOR smoothing is used on each level,
and a direct solve on the coarsest. The pressure gradient then corrects the velocities. The walls
are no-slip.

## Blobs that touch without merging

Two blobs of wax in a real lamp can bump and bounce, because a thin film of water between them
has to drain away before they join. A single F field would merge them as soon as they touch. So
the wax is split into up to four colours, each with its own F, moved by the same VOF sweeps. The
F the rest of the solver sees is their sum, and each colour has its own surface tension.

Every tenth of a second of simulated time the CPU reads the colours, velocities and pressure back
and does the bookkeeping:

- **Pieces:** each colour is split into connected pieces.
- **Recolouring:** a piece near another piece of its own colour gets a colour none of its
  neighbours have. If no colour is free it keeps its own, and the two join when they touch.
- **Tiny pieces:** a piece under 30 cells joins whatever it touches at once. The grid can't hold a
  film around a body that small.
- **Films:** where pieces of different colours touch there is a film of liquid. Each cell of it keeps
  how far it has drained, from 0 (fresh) to 1 (drained through), and carries that along with the flow.

### How a film drains

The film drainage time (1 s by default) is for a contact 1 cm wide, pressed by half a pascal, at
50 °C and with clean surfaces. These change it:

- **Temperature:** cooler, thicker liquid drains slower. So does a contact where the wax skin has
  started to set: 20 times slower or more once it is solid.
- **Surfactant:** it slows the draining by (1 + 9·s)², which is 5.5 times at the default of 0.15.
- **Thickness:** the thinnest quarter of the film drains at the full rate, the rest slower by the
  square of its thickness.
- **Pressure:** the film drains in proportion to its pressure over that of the liquid around it,
  both taken from the solver.
- **Width:** a contact narrower than 1 cm drains faster by 1/width, up to 4 times. An even film
  would go by 1/width² (Reynolds), but larger ones thin unevenly and are measured to go by about
  width^-0.8 ([Manev and Tsekov](https://arxiv.org/abs/1006.3177)). A wider contact is not slowed:
  it traps a lens of liquid and breaks near its rim.
- **Resting:** blobs that only lean on each other press with next to nothing, but a thin spot still
  forms and breaks. Unless they are pulled apart (by 0.1 Pa or more), the film drains at no less
  than half the full rate.

At the default surfactant, two blobs 2 cm across merge after about 2 s and blobs at rest after about
11 s. These times are estimates chosen to look right, not measurements.

### When blobs pull apart

- **Refilling:** the film's pressure falls below that around it, and the film refills at the rate it
  would drain at under the same push.
- **Suction:** liquid can hardly get into a real film, so it holds the blobs together as they part.
  The grid's film is a cell thick and would let go at once. Its cells are therefore made as stiff as
  molten wax, in proportion to how far they have drained (fully from 30%). That is as stiff as the
  time step allows; a real film holds harder. This acts in every time step, as an extra viscous
  stress.
- **Tearing:** a film that is 80% drained or more breaks when it is pulled.
- **Parted:** once the blobs have let go, they have bounced. What the film had drained is lost over
  about a second while the surfaces are within 2 cells, and over 0.2 s further apart. A blob that
  comes back soon carries on from there.

### How a film opens

- **Breaking:** the film breaks where it first drains through. The opening spreads along it from
  there at the Taylor–Culick speed, sqrt(2σ/(ρ·d)), for a film d = 1.5 cells thick. In the opened
  part the surface tension comes from the wax as a whole, so the seam between the two colours
  pulls on nothing, while the rest of the film still holds. When all of it has opened, the
  smaller piece takes the larger one's colour.
- **The liquid in the film:** a real film is under a micrometre thick when it breaks and holds next
  to nothing. The grid's is a good part of a cell thick, and would be left in the wax as a row
  of bubbles. So as the opening passes, its cells fill with wax taken evenly off the outside of
  the same blob: volumes are kept, and the liquid ends up outside.

With "Film opens from its thinnest spot" off, all of the film opens at once when it breaks. With the
film drainage time at 0 the wax is one field, and blobs join on contact.

### Seeing it

The Blobs view draws each blob in its colour and the film between two blobs as a line. Each spot of
the line shows the most drained cell straight across the film there, from blue (new) through green to
yellow (about to break), and red where it has opened.

The colours only keep blobs apart; they are not something real wax has. How far a film has drained is
kept by place, not by colour.

### Specks and pockets

The same bookkeeping removes specks of wax and pockets of liquid only a few cells across. These are too
small for the curvature to handle, and they would jitter. The volume is put back on the body they
belonged to, so nothing is lost.

## Saving a lamp

A snapshot holds the parameters, the clock, F, T, D, the velocities, the pressure, the colours and how
far each film has drained, so a loaded lamp carries on where it was. A film that was already opening
breaks again. Snapshots from before the films were saved still load, with every film fresh.

## Where to look in the code

- `src/sim/physics.ts`: parameters and defaults, densities and viscosities against temperature,
  the time-step limits, the heat balance, and the starting state.
- `src/sim/webgl/shaders.ts` and `src/sim/webgpu/kernels.ts`: the GPU kernels for every step
  above.
- `src/sim/webgl/solver.ts` and `src/sim/webgpu/solver.ts`: the step order and the multigrid.
- `src/sim/blobs.ts` and `src/sim/inclusions.ts`: the blob bookkeeping, and removing specks and
  pockets.
- `src/sim/state.ts`: snapshots.
- `docs/PLAN.md`: the plan, the physical properties and where they come from, and the milestones.
