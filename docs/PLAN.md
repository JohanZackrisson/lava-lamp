# Lava lamp simulation plan

Dec 15, 2026

## Summary

Build the lava lamp as a 2D, two-liquid Navier–Stokes solver with a temperature field, reusing the liquid-sim solver (VOF interface, surface tension, multigrid pressure) and adding heat transport, temperature-dependent density and viscosity, and a lamp-shaped container cut into the grid.

- **The two liquids are not wax and alcohol.** Commercial lamps use a paraffin-based wax (weighted with a dense chlorinated additive) in a water-based liquid. In Craven Walker's patent the water holds about 30% propylene glycol. Alcohol shows up only in home-made recipes, as a density tweak.
- **What drives the motion is a near-tie in density.** Cold wax is slightly denser than the water, so it sits at the bottom. Warm wax expands faster than the water and becomes slightly lighter, about 1% or less, so it rises, cools at the top and sinks.
- **The bulb heats the bottom and the room cools the top.** The model takes a heat flux in through the base and loses heat through the glass walls and cap to room air.
- **Realism comes first.** The first versions draw the liquids in flat colours with an optional temperature overlay, as liquid-sim's classic look did. Nicer rendering waits until the physics behaves like a real lamp.
- **The hardest part is the material data, not the numerics.** The exact wax recipe is a trade secret, so the plan tunes a small set of physical properties against what real lamps are known to do: warm-up of 1 to 3 hours, wax fluid at about 45 to 57 °C, and blobs that rise, linger at the top and sink in a steady cycle.

## What is really in a lava lamp

A lava lamp holds a paraffin-based wax in a water-based liquid, not wax in alcohol. Every primary source agrees on water as the main liquid; none of the manufacturers or patents names an alcohol.

**The wax.** Plain paraffin wax has a density of about 900 kg/m³ and floats on water at any temperature ([Paraffin wax](https://en.wikipedia.org/wiki/Paraffin_wax), [Lava lamp](https://en.wikipedia.org/wiki/Lava_lamp)). To make it sink when cold, makers blend in something much denser:

- The 1960s formulas used mineral oil (Ondina 17), light paraffin, paraffin wax and carbon tetrachloride (density about 1.59) plus dye, solid at room temperature and fluid at about 45 to 50 °C ([US3387396](https://patents.google.com/patent/US3387396), [US3570156](https://patents.google.com/patent/US3570156)).
- Carbon tetrachloride was banned in the US in 1970 for toxicity ([Lava lamp](https://en.wikipedia.org/wiki/Lava_lamp)). A later US patent instead blends about 1 part paraffin with 2 parts chlorinated paraffin, tuned until the wax has a specific gravity of about 0.995 to 0.998 at roughly 57 °C ([US7137720](https://patents.google.com/patent/US7137720)).
- Today's recipes are trade secrets. Mathmos calls its wax a "special wax formulation" ([Mathmos FAQ](https://mathmos.com/faq/)); Schylling says it uses paraffin wax ([Mental Floss](https://www.mentalfloss.com/article/610455/what-is-inside-a-lava-lamp)).

**The liquid.** Mathmos describes its liquid as "a high quality, water based formula" ([Mathmos FAQ](https://mathmos.com/faq/)). Schylling's is "mostly a mixture of water, colored dye, and chemicals that prevent the formation of fungus" ([Mental Floss](https://www.mentalfloss.com/article/610455/what-is-inside-a-lava-lamp)). Walker's 1971 patent adds a polyhydroxy compound to the water, preferably propylene glycol at about 30% by volume ([US3570156](https://patents.google.com/patent/US3570156)).

**Where alcohol comes from.** Home-made lamps sometimes add isopropyl alcohol to the water to lower its density, because the two mix in any proportion ([knobs-dials notes](https://helpful.knobs-dials.com/index.php/Lava_lamps)). Glycol is chemically an alcohol (a diol), which may also explain the idea. Ethanol-type alcohols are not used commercially; they are flammable, and the lamp runs hot.

**For the simulation:** liquid 1 is the wax blend (dense when cold, expands strongly when warm), liquid 2 is water with about 30% propylene glycol. Both are modelled through their properties, not their chemistry.

## Additives and what each changes

Every additive either sets the density crossover, changes how easily blobs split and merge, or keeps the liquid clear. In the simulation each one becomes a property knob, not a species to track.

| Additive | Goes into | What it changes | Simulation knob | Source |
| --- | --- | --- | --- | --- |
| Carbon tetrachloride (historic) | Wax | Raises wax density so cold wax sinks; mixes with wax; non-flammable. Banned in the US since 1970 | Wax reference density | [Lava lamp](https://en.wikipedia.org/wiki/Lava_lamp), [US3570156](https://patents.google.com/patent/US3570156) |
| Chlorinated paraffin (modern) | Wax | Same job as carbon tetrachloride; about 2 parts to 1 part paraffin, tuned per batch to SG 0.995–0.998 at about 57 °C | Wax reference density | [US7137720](https://patents.google.com/patent/US7137720) |
| Mineral oil, light paraffin, petroleum jelly | Wax | Lowers melting point and softens the wax so it flows at 45–50 °C; paraffin wax or petroleum jelly gels it so it is solid when cold | Wax viscosity vs temperature, melt temperature | [US3387396](https://patents.google.com/patent/US3387396) |
| Binder (Polyboost) | Wax | Stops the paraffin and chlorinated paraffin separating | None (wax treated as uniform) | [US7137720](https://patents.google.com/patent/US7137720) |
| Propylene glycol (or glycerol, ethylene glycol, PEG), about 30% | Water | Raises the liquid's thermal expansion from about 0.0004 to 0.00057 per °C, closer to the wax's 0.00068; shortens warm-up and stops the wax breaking into tiny droplets over long runs | Liquid expansion coefficient, density, viscosity | [US3570156](https://patents.google.com/patent/US3570156) |
| High cloud point surfactant | Water | Lowers interfacial tension between wax and water | Surface tension σ | [US7137720](https://patents.google.com/patent/US7137720) |
| Salt | Water | Raises water density (home-made recipes); no commercial source names it | Liquid reference density | [knobs-dials notes](https://helpful.knobs-dials.com/index.php/Lava_lamps) |
| Isopropyl alcohol | Water | Lowers water density (home-made recipes) | Liquid reference density | [knobs-dials notes](https://helpful.knobs-dials.com/index.php/Lava_lamps) |
| Dyes | Both | Colour only; liquid dyes are translucent, wax dyes opaque | Colour of each liquid | [Lava lamp](https://en.wikipedia.org/wiki/Lava_lamp), [US3387396](https://patents.google.com/patent/US3387396) |
| Anti-fungal agents | Water | Stops fungus growing in the sealed bottle | None | [Mental Floss](https://www.mentalfloss.com/article/610455/what-is-inside-a-lava-lamp) |

The metal coil at the bottom is not an additive but plays a similar role: it is a "surface tension breaker" that lets small cooled blobs re-join the main pool instead of rising separately ([US3570156](https://patents.google.com/patent/US3570156), [Mathmos FAQ](https://mathmos.com/faq/)).

## How the physics works

A lava lamp is a heat engine driven by a density crossover: cold wax is slightly denser than the liquid, warm wax slightly lighter, so heating from below and cooling from above keeps it cycling.

![Wax cycles because its density crosses that of the liquid](images/lava-lamp-cycle.png)

- **Thermal expansion and density inversion.** Both liquids expand when warmed, but the wax expands faster (about 0.00068 vs 0.00057 per °C with glycol in the water; [US3570156](https://patents.google.com/patent/US3570156)). Above the crossover temperature the wax is the lighter one. The margin is small: under 1% ([Siemens blog](https://blogs.sw.siemens.com/simulating-the-real-world/2025/11/26/the-internet-runs-on-lava-lamps/)).
- **Buoyancy.** A warm wax layer under a denser liquid is unstable; the boundary bulges and a plume pinches off. This is a Rayleigh–Taylor instability ([Lava lamp](https://en.wikipedia.org/wiki/Lava_lamp)).
- **Heat transfer.** Heat moves by conduction (slow) and by the flow carrying it (fast). A rising blob keeps its warm core and loses heat from its skin, so how big a blob is decides how long it stays up.
- **Viscosity.** Thick wax slows everything; it sets the rise speed and how blobs stretch into necks and columns. Heat thins it. One of the two rhythms measured in a lab lamp is limited by viscosity ([Phys. Rev. E 2009](https://ui.adsabs.harvard.edu/abs/2009PhRvE..80d6307G)).
- **Surface tension.** It pulls blobs round and decides when a neck snaps. Heat lowers it ([Lava lamp](https://en.wikipedia.org/wiki/Lava_lamp)), and the surfactant lowers it further ([US7137720](https://patents.google.com/patent/US7137720)).
- **Coalescence.** Blobs that touch merge once the liquid film between them drains. The coil at the bottom breaks the surface of cooled blobs so they merge back into the pool ([Lava lamp](https://en.wikipedia.org/wiki/Lava_lamp)).

## Lessons reused from liquid-sim

The [liquid-sim](https://github.com/JohanZackrisson/liquid-sim) oil-and-water tank already solves most of what a lava lamp needs, so the lamp is built as a fork of its solver, not from scratch.

**Kept as is**

- **Two-phase incompressible Navier–Stokes on a MAC grid,** with geometric VOF and PLIC reconstruction and Weymouth–Yue conservative advection. It conserves each liquid's volume to round-off, which matters because a lamp runs for hours of simulated time.
- **Balanced-force surface tension with height-function curvature.** liquid-sim's tests showed the Laplace jump within 1.5% and spurious currents below 5e-5 m/s. Lava lamp flow is slow (millimetres per second), so low spurious currents are essential.
- **Variable-density multigrid pressure solve,** and the variable-viscosity stress term, which the lamp needs because wax viscosity changes strongly with temperature.
- **WebGPU first, WebGL2 fallback, TypeScript + Vue 3 + Vite,** single-file build, same project layout.
- **The test strategy:** every physics check runs on both engines in headless Chrome on SwiftShader, and each test was checked against a deliberate mistake.
- **CFL 0.5 as the advective limit,** because the interface scheme overshoots F above 0.5.

**Changed for the lamp**

- **Time-step limits.** liquid-sim's step is set by capillary waves and fast sloshing. A lamp's step will be set by explicit viscosity (the wax can be 10 to 100 times more viscous than water) and by heat diffusion. Plan: treat viscous and thermal diffusion implicitly so the step is not held to a few milliseconds while blobs move at mm/s.
- **Simulated time vs wall time.** liquid-sim shows seconds of sloshing. A lamp needs about an hour of warm-up and many minutes per cycle, so the solver needs a fast-forward mode (many steps per frame) and a time readout.
- **No tank motion.** The lamp stands still, so the sway, roll and phone-tilt forcing is dropped; gravity is fixed.
- **New fields:** temperature T on cell centres, and a solid mask for the glass.
- **Rendering:** the classic flat-colour look plus a temperature overlay, like liquid-sim's vorticity and speed overlays. The ray-traced acrylic look is not ported until the physics is right.

## The 2D model

The model is liquid-sim's two-phase solver plus one new equation for temperature, with density, viscosity and surface tension depending on temperature. Liquid 1 is wax, liquid 2 is the glycol-water liquid, and F is the wax fraction of a cell.

**Momentum and mass.** Incompressible flow with a variable density and viscosity:

```latex
\rho(\partial_t \mathbf{u} + \mathbf{u}\cdot\nabla\mathbf{u}) = -\nabla p + \nabla\cdot\left[\mu(F,T)\,(\nabla\mathbf{u}+\nabla\mathbf{u}^T)\right] + \sigma(T)\,\kappa\,\mathbf{n}\,\delta_s + (\rho(F,T)-\rho_{ref})\,\mathbf{g}, \qquad \nabla\cdot\mathbf{u}=0
```

**Density (Boussinesq per liquid).** Each liquid gets a reference density and an expansion coefficient. The densities differ by only about 1%, and buoyancy lives in that difference. So the solver subtracts the hydrostatic pressure of a reference density and works with the small difference: in 32-bit floats the full 1000 kg/m³ would bury a 5 kg/m³ signal in round-off. Inertia keeps the full ρ.

```latex
\rho_i(T) = \rho_{i,0}\,\left[1-\beta_i\,(T-T_0)\right], \qquad \rho = F\rho_1(T)+(1-F)\rho_2(T)
```

The lamp only works if the wax expands faster than the liquid (β₁ > β₂) and the two density curves cross between room temperature and operating temperature. That crossover temperature is the single most important parameter in the whole simulation.

**Temperature.** Heat is carried by the flow and diffuses, with different conductivity and heat capacity in each liquid:

```latex
(\rho c_p)(F,T)\,(\partial_t T + \mathbf{u}\cdot\nabla T) = \nabla\cdot(k(F)\,\nabla T) + q_{lamp} - q_{loss}
```

- Conductivity on faces uses the harmonic mean, so heat crosses the wax–water boundary at the right rate.
- Advection of T uses a bounded (limited) upwind scheme so no new hot or cold spots appear. Heat diffuses much more slowly than it is carried (Péclet number in the hundreds), so blobs keep a warm core and a cool skin, as real ones do.
- Melting is included with an apparent heat capacity: across the melt range c\_p is raised to absorb the latent heat (about 200 J/g for paraffin). This is what makes warm-up take an hour, not minutes.

**Viscosity.** Molten wax gets thinner as it heats, and below its melting range it is effectively solid:

```latex
\mu_1(T) = \mu_{1,ref}\,e^{-b\,(T-T_{ref})} \;\text{above the melt range}, \qquad \mu_1 \to \mu_{solid}\ (10^3\text{–}10^4\times) \;\text{below it}
```

A smooth ramp joins the two over a few degrees. Treating cold wax as a very viscous liquid, not a true solid, keeps one solver for everything. The glycol-water liquid uses a mild exponential fit too.

**Surface tension.** σ falls with temperature (the lamp relies on this; [Lava lamp](https://en.wikipedia.org/wiki/Lava_lamp)), with a linear fit σ(T) = σ₀ − γ(T − T₀). The surfactant sets σ₀. The Marangoni force along the boundary that a varying σ creates is added in a later milestone.

**Glass walls.** The container is a solid mask on the grid. Walls are no-slip, and the liquid wets the glass better than the wax, so wax touching the wall has a contact angle above 90° on the wax side and does not smear along it.

**Blobs that touch without merging.** In a real lamp two blobs often bump and bounce apart, held off by a thin film of liquid between them, and only sometimes merge. A plain VOF solver cannot do this: one wax field means two blobs merge the moment they are less than a cell apart. The plan therefore tracks blobs separately:

- **One wax field per blob group.** Each blob carries a label, and blobs are kept in a few separate volume-fraction fields (about four, assigned like map colours so that blobs near each other are never in the same field). All fields are advected with the same conservative scheme, and the pressure, density, viscosity and surface tension see their sum. Two blobs in different fields keep a film of liquid between them and push apart through surface tension, as real ones do.
- **A merge rule.** Contact between two blobs is watched every step. They merge (moved into one field) only when the film has had time to drain: the contact has lasted longer than a drainage time that grows with the liquid's viscosity and the blobs' size and shrinks with how hard they are pressed together. Hot wax has lower surface tension, so hot blobs merge more easily than cool ones. The drainage constant is a tuning knob, set so that most bumps bounce and some merge. *As built:* the film is tracked spot by spot instead of by one timer per contact. Each spot drains by the film's pressure (from the solver) and the contact's width, the film breaks where it first drains through and opens from there, a pull refills or tears it, and blobs at rest still merge. The contact's width stands in for the blobs' size. The bookkeeping runs every 0.1 s, not every step. [ALGORITHM.md](ALGORITHM.md#blobs-that-touch-without-merging) has the rules.
- **The coil always merges.** A blob touching the coil or the bottom pool merges into the pool, which is the coil's purpose in a real lamp.
- **Splitting.** When a neck snaps, the two pieces get new labels and may be moved to different fields.
- **Counters.** The solver counts contacts, bounces and merges, so the ratio can be watched and tuned.
- **Bodies too small for the grid.** Pockets of liquid trapped inside the wax, and specks of wax in the liquid, only a few cells across, get a wrong and erratic curvature from the height functions (they need about four cells of interface), so they jitter and stir spurious currents. Every round of the bookkeeping removes those below "Smallest bubble kept" (default 3 cells of volume), as Basilisk's `remove_droplets` does, but keeping the volume: a pocket is filled with the wax around it, the same amount taken evenly off that body's surface cells, and its cells take the wax's temperature; a speck's wax goes to the surface of the nearest body. Liquid against the glass (the wall film) and between two blobs (their film) is left alone (`src/sim/inclusions.ts`). Bodies a little larger, up to 10 cells across and not standing on the floor, get their curvature from a circle fitted to their own interface instead of the height functions (`SMALL_BODY` and `SMALL_FIT` in physics.ts, in both curvature kernels): a least-squares circle through the middles of the PLIC segments within 5 cells, weighted by segment length and a Gaussian of distance that tapers to zero at the edge. On a drop that small the fit sees the whole drop and gives its circle, so it rests nearly still, where the height functions stirred it at 0.5–20 mm/s; on a deformed drop it follows the local shape, so surface tension pulls it back to round. The fit's small errors differ from side to side and would push the body as a whole (a pocket two cells across drifted off at a growing speed), so the curvature fill step takes that part out: it subtracts b·n with b chosen so that Σκ∇F over the body, exactly zero for a constant curvature, is zero again. A body at rest then settles into its own round shape within a second or two and keeps a steady circulation of about 0.01 mm/s around it, where the circle of the same area held it to float rounding. The first version gave the circle of the same area everywhere, which also kept drops still but had no such pull: a 2 mm drop rising on the default grid was pressed into a sheet 4–9 times wider than tall and rose at 9 mm/s instead of about 19. With the fit it stays round (within 10%) and rises at 18 mm/s, against 19 on a grid twice as fine. Drops under about 1.5 cells of radius are still only roughly right (a 1 mm drop rises at 12 mm/s on the default grid, 7 on one twice as coarse). Which bodies count as small is decided per body: before the curvature, each cell's body is found by growing the x and y range of the wax (and, for pockets, the liquid) connected to it over 3 × 3 neighbours in 10 rounds; every cell of a body up to 10 cells across ends with the same ranges, which name the body, and a liquid cell just outside a small drop joins it. At first the test was per cell (was the body inside a window of ±10 cells around it?): a blob with another 5–10 cells away then had the fit on its near side and height functions on its far side, and the mismatch pushed the two apart at 20–27 mm/s. A test (two drops 3, 6 and 9 cells apart, `tests/gpu/small-drops.test.ts`) checks that they now stay put.

**Numerics that change from liquid-sim.** Viscous diffusion and heat diffusion are solved implicitly (backward Euler, using the multigrid that already exists), because the thick wax would otherwise force tiny steps. Advection keeps CFL 0.5. A fast-forward mode runs many steps per frame for the warm-up.

## Container shape

The simulation covers only the inside of the bottle; the cap and the base are not simulated but set the heat boundary conditions at the top and bottom.

![The classic shape: a tapered bottle between a cone cap and a cone base](images/lamp-shape.png)

Walker's patent describes the classic bottle: round in cross-section, walls that diverge from the base for about a fifth of the height and then converge towards the top, an upwardly convex (domed) bottom, a metal cap, and a hollow conical metal seat underneath that holds the bulb ([US3570156](https://patents.google.com/patent/US3570156)).

**How it is built in 2D**

1. The bottle's inner outline is a half-width profile r(y) through a few points: bottom, widest point at 0.2 of the height, top. Starting proportions, estimated from the patent and photos: bottom width 0.28 × height, widest 0.36 × height, top 0.15 × height, joined by straight lines with small rounded corners, and a dome of about 0.03 × height at the bottom.
2. The grid is a rectangle around the bottle. Cells outside the profile are solid glass or air and take no part in the flow.
3. Cells cut by the wall get a fluid fraction and face-open fractions (cut cells), so the slanted walls are smooth and the pressure solve sees the true shape, not a staircase. The multigrid coarsens these fractions level by level.
4. The wall's segments are tagged by what is behind them: cap (high heat loss), free glass (normal heat loss), glass inside the base (insulated), and bottom (heat flux from the bulb).
5. The profile is a parameter, so other lamp shapes (a straight column, a globe) are a one-line change.

## Heat source at the bottom and cooling at the top

The bulb pushes a fixed power into the bottom of the bottle, and every glass surface above the base loses heat to room air, most of it near the top. The lamp settles where the two balance. That balance, not a fixed temperature, decides whether the wax cycles, stays at the bottom or pools at the top.

**The lamp (heat in).** Real lamps use a halogen or incandescent bulb under the bottle in a conical metal seat that also reflects light up ([US3570156](https://patents.google.com/patent/US3570156)). The Mathmos Astro uses a 35 W bulb, and LED bulbs do not work because they give too little heat ([Mathmos FAQ](https://mathmos.com/faq/)).

- Modelled as a heat flux through the bottom glass with a bell-shaped profile, strongest under the centre.
- Only part of the bulb's power reaches the liquid; the rest leaves as light and heats the base. That fraction is unknown and is a tuning knob, starting near 50%.
- In 2D, power is per metre of depth. The simulated slice is given a nominal depth equal to the bottle's diameter, so 35 W in a 0.1 m bottle is about 175 W/m before the efficiency factor.
- The coil sits on the base and is modelled as a ring of small solid metal circles (two in the 2D slice) that conduct heat well. They pin the bottom of the wax pool and help small blobs re-join it.

**The room (heat out).** Glass walls and the cap lose heat by natural convection and radiation to room air:

```latex
-k\,\frac{\partial T}{\partial n} = h_{eff}\,(T - T_{room}), \qquad \frac{1}{h_{eff}} = \frac{1}{h_{air}} + \frac{t_{glass}}{k_{glass}}
```

- h\_air starts at about 8 W/m²K for the walls (natural convection plus radiation) and higher for the metal cap.
- The part of the bottle inside the base is insulated (no heat loss), as it is surrounded by the warm base.
- Room temperature defaults to 22 °C. Mathmos asks for at least 20 °C and says 20–24 °C works best; cold rooms slow the flow ([Mathmos FAQ](https://mathmos.com/faq/)).
- The liquid above the bottle's neck stays cooler simply because it is far from the bulb. Warm wax rises into it, gives up heat and sinks: "at the top, the globule gives most of its heat to the water" ([US3570156](https://patents.google.com/patent/US3570156)).

**Controls for experiments.** Three sliders: lamp power, room temperature, and top cooling (extra h on the cap and upper glass, like a fan). With them you can reproduce the known failure modes: too much heat and the wax collects at the top, too little and it never leaves the bottom ([Siemens blog](https://blogs.sw.siemens.com/simulating-the-real-world/2025/11/26/the-internet-runs-on-lava-lamps/)).

## Starting material properties

The expansion coefficients come from Walker's patent; most other values are textbook estimates marked as such, and the wax density is solved for so that the densities cross at 50 °C. All of them will be tuned against the checks in the tests section.

| Property | Wax (liquid 1) | Glycol-water (liquid 2) | Basis |
| --- | --- | --- | --- |
| Expansion β (1/K) | 6.8e-4 | 5.7e-4 | [US3570156](https://patents.google.com/patent/US3570156) |
| Density at 20 °C (kg/m³) | 1028.5 (solved for) | 1025 | Liquid: estimate for 30% propylene glycol; wax: set so the curves cross at 50 °C |
| Density difference | +3.5 at 20 °C, 0 at 50 °C, about −1.1 at 60 °C |  | From the two rows above |
| Viscosity, molten (Pa·s) | 0.05 at 50 °C, falling with T (estimate, tuning) | about 0.001 at 50 °C (estimate) | Estimates |
| Viscosity, below the melt range | 1000× the molten value |  | Modelling choice |
| Melt range | 40–48 °C (35–42 tried, back to the patents) |  | Patents give fluid at 45–50 °C ([US3387396](https://patents.google.com/patent/US3387396)) |
| Latent heat (J/g) | 200 |  | Paraffin 200–220 ([Paraffin wax](https://en.wikipedia.org/wiki/Paraffin_wax)) |
| Heat capacity (J/g·K) | 2.5 | 3.8 (estimate) | Paraffin 2.14–2.9 ([Paraffin wax](https://en.wikipedia.org/wiki/Paraffin_wax)) |
| Conductivity (W/m·K) | 0.2 (estimate) | 0.5 (estimate) | Estimates |
| Interfacial tension σ (N/m) | 0.01 at 50 °C, falling with T (estimate) |  | Lowered by the surfactant ([US7137720](https://patents.google.com/patent/US7137720)) |
| Glass wall | 3 mm borosilicate, k about 1.1 W/m·K (estimate) |  | Container material per [US7137720](https://patents.google.com/patent/US7137720) |
| Wax volume | about 15% of the bottle (estimate, tuning) |  | Judged from photos of lamps |
| Room | 22 °C |  | [Mathmos FAQ](https://mathmos.com/faq/) |

**Why melting may matter more than expansion.** With the patent's coefficients, the wax gets only about 0.1% lighter than the liquid per 10 °C above the crossover. Paraffin "expands considerably when it melts" ([Paraffin wax](https://en.wikipedia.org/wiki/Paraffin_wax)), a far larger change. The model therefore includes an optional extra density drop across the melt range, off by default, to test whether real-looking motion needs it.

## Build plan

Six milestones, each ending with tests that pass on both engines before the next one starts. The repo is a new project, lava-lamp, that copies liquid-sim's solver and test harness.

1. **Start from liquid-sim.** Copy the solver, drop tank motion and the acrylic look, rename the liquids to wax and liquid. Gate: liquid-sim's rest, conservation and surface-tension tests still pass.
2. **Lamp-shaped container.** Add the solid mask, cut-cell face weights and the lamp outline from the next section. Gate: liquid at rest in the lamp stays at rest (spurious flow below 1e-5 m/s), and volume is conserved.
3. **Temperature.** Add the T field, bounded advection, implicit diffusion with harmonic-mean conductivity, heat flux at the base and Robin heat loss on the walls. Gate: a pure-conduction case matches an analytic 1D profile, and total heat in minus heat out equals the change in stored heat.
4. **Buoyancy from temperature.** Add ρ(F,T) with the reduced-pressure trick and the reference density. Gate: Rayleigh–Bénard onset in one liquid within 5% of the textbook critical Rayleigh number (1708); a heated wax blob rises, a cooled one sinks.
5. **Wax behaviour.** Temperature-dependent viscosity with the solid-like range, apparent heat capacity for melting, σ(T), implicit viscosity, the coil, the contact angle, and the separate blob fields with the merge rule. Gate: a cold lamp warms up, the wax melts from below and the first blob leaves the pool; two blobs pushed gently together bounce apart.
6. **Tuning to a real lamp.** Fast-forward mode, readouts (temperatures at top and bottom, blob count, cycle period), the three sliders and a temperature overlay. Tune the uncertain values until the behaviour checks below pass.

Rendering stays flat colours throughout. A nicer look, such as porting liquid-sim's ray-traced light, is a separate step after milestone 6.

## How realism will be checked

Realism is judged two ways: physics tests with known answers, which must pass exactly, and behaviour checks against what real lamps are documented to do, which guide the tuning.

**Physics tests (automated, both engines)**

| Test | Pass condition |
| --- | --- |
| Volume conservation over a long run | Each liquid drifts less than 1e-5 |
| Rest in the lamp shape | Spurious flow below 1e-5 m/s with no heating |
| Heat balance | Heat in minus heat out equals stored heat change, within 1% |
| 1D conduction | Matches the analytic profile within 1% |
| Rayleigh–Bénard onset | Critical Rayleigh number within 5% of 1708 |
| Static drop | Laplace pressure jump within 1.5% of σ/R (from liquid-sim) |
| Rising drop | A light drop in a viscous liquid reaches the expected terminal speed (2D cylinder drag) within 10% |

**Behaviour checks against real lamps**

| Behaviour | Target | Source |
| --- | --- | --- |
| Warm-up time from cold | 1 to 1.5 hours (up to 3 for a new bottle) | [Mathmos FAQ](https://mathmos.com/faq/) |
| Operating temperature of the wax | About 45–57 °C | [US3387396](https://patents.google.com/patent/US3387396), [US7137720](https://patents.google.com/patent/US7137720) |
| Steady cycling | Blobs rise, linger at the top, sink; runs for days without drifting | [Basics of lava-lamp convection, Phys. Rev. E 80, 046307 (2009)](https://ui.adsabs.harvard.edu/abs/2009PhRvE..80d6307G) |
| Two time scales | A slow heat-transport cycle and a faster, viscosity-limited one, seen in top and bottom temperatures | [Phys. Rev. E (2009)](https://ui.adsabs.harvard.edu/abs/2009PhRvE..80d6307G) |
| Too hot or too cold | Wax pools at the top, or never leaves the bottom | [Siemens blog](https://blogs.sw.siemens.com/simulating-the-real-world/2025/11/26/the-internet-runs-on-lava-lamps/) |
| Cold room | Slower flow below 20 °C | [Mathmos FAQ](https://mathmos.com/faq/) |
| Sensitivity | Two runs differing by a tiny amount diverge, but their averages agree | [Siemens blog](https://blogs.sw.siemens.com/simulating-the-real-world/2025/11/26/the-internet-runs-on-lava-lamps/) |

The physics tests follow liquid-sim's pattern: each is also run against a deliberate mistake (for example buoyancy weakened by 5%) to prove it catches it.

**Contact and merging checks**

- Two blobs pushed gently together bounce apart, and each keeps its volume to round-off.
- The same blobs pressed together longer than the drainage time merge into one.
- A blob that touches the coil or the bottom pool always merges into it.
- In a running lamp, the counters show both bounces and merges; most contacts end in a bounce, matching what is seen in real lamps.

## Risks and open questions

- **Flat 2D vs a round bottle.** A flat 2D slice treats blobs as long cylinders, so they rise and drain differently from real round blobs, and heat losses scale differently. The plan builds flat 2D as asked. An axisymmetric mode (the same 2D grid, treated as a slice through the bottle's axis) would be quantitatively closer to a real lamp and is a small change to the operators; it can be added after milestone 6 if the numbers matter.
- **Unknown wax recipe.** The real values are trade secrets; the Siemens engineer who simulated a lamp found the wax properties, not the numerics, to be the hard part ([Siemens blog](https://blogs.sw.siemens.com/simulating-the-real-world/2025/11/26/the-internet-runs-on-lava-lamps/)). Mitigation: a short list of tunable values and behaviour targets.
- **Expansion or melting.** It is unclear whether real lamps rely mostly on thermal expansion or on the volume change of melting. Both are in the model, and the tuning step will show which gives real-looking motion.
- **Speed.** An hour of warm-up at mm/s flow means millions of steps at a fine grid. Mitigations: implicit diffusion, a coarser grid during warm-up, and starting runs from a saved warm state.
- **Thin films.** The film between two touching blobs is far thinner than a grid cell, so the solver cannot resolve its drainage. The separate blob fields and the drainage-time rule stand in for it; their constant has to be tuned by eye against real lamps, and a too-coarse grid may still let blobs in the same field merge too easily.
- **Float precision.** Buoyancy comes from density differences of about 0.1%, so the reduced-pressure form is required, and every test runs in 32-bit floats as on the GPU.
- **Cloudiness from shaking** (tiny wax droplets dispersed in the liquid, [Mathmos FAQ](https://mathmos.com/faq/)) is below grid size and out of scope.

## Future improvements to try

- **A full surfactant field on the interface.** Carry the surfactant concentration Γ with the
  surface (advected and stretched with it), make the tension depend on it (Szyszkowski/Langmuir:
  σ(Γ) = σ₀ + RTΓ∞·ln(1 − Γ/Γ∞)), and apply the Marangoni stress it causes. Today the "Surfactant"
  slider only stretches the film drainage time of the blob merge rule.
- **Thermal Marangoni force.** The tangential force from the tension changing along the surface,
  ∇ₛσ(T): warm spots pull less, so surfaces flow towards the cooler parts.
- **Light from the bulb absorbed by the dyed wax**, heating it directly as well as the base.
- **Partial conduction slow-down**: a setting between real conduction and conduction time-lapsed
  with the rest of the heat.
- **Viscosity-change-per-°C sliders** for the wax and the liquid (muSlope1, muSlope2).
- **The bottle shape** (parked): the tapered lamp instead of the straight-sided container.

## Sources

- [US3387396 – Display devices (Crestworth, 1968)](https://patents.google.com/patent/US3387396): globule recipe with mineral oil, paraffin, carbon tetrachloride; 45–50 °C; surface tension breaker.
- [US3570156 – Display device (Walker, 1971)](https://patents.google.com/patent/US3570156): 30% propylene glycol in water; expansion coefficients; vessel shape; coil.
- [US7137720 – Liquid motion lamp](https://patents.google.com/patent/US7137720): paraffin plus chlorinated paraffin, SG 0.995–0.998, surfactant, binder, 130–135 °F operation.
- [Lava lamp (Wikipedia)](https://en.wikipedia.org/wiki/Lava_lamp): history, carbon tetrachloride ban, coil, Rayleigh–Taylor description.
- [Paraffin wax (Wikipedia)](https://en.wikipedia.org/wiki/Paraffin_wax): density, melting range, heat capacity, latent heat.
- [Mathmos FAQ](https://mathmos.com/faq/): water-based liquid, bulb wattages, warm-up times, room temperature, coil, cloudiness.
- [Mental Floss: What is inside a lava lamp](https://www.mentalfloss.com/article/610455/what-is-inside-a-lava-lamp): Schylling on paraffin, water, dye, anti-fungal agents.
- [Basics of lava-lamp convection, Phys. Rev. E 80, 046307 (2009)](https://ui.adsabs.harvard.edu/abs/2009PhRvE..80d6307G): lab study of two immiscible fluids heated below and cooled above.
- [Siemens: The internet runs on lava lamps](https://blogs.sw.siemens.com/simulating-the-real-world/2025/11/26/the-internet-runs-on-lava-lamps/): CFD of a lamp; density margin below 1%; material data as the bottleneck.
- [knobs-dials: Lava lamps](https://helpful.knobs-dials.com/index.php/Lava_lamps): home-made recipes with salt, isopropyl alcohol and solvents.
- [Water specific volume (Engineering ToolBox)](https://engineeringtoolbox.com/water-specific-volume-weight-d_661.html): water density 998 kg/m³ at 20 °C to 983 at 60 °C.
- [liquid-sim](https://github.com/JohanZackrisson/liquid-sim): the earlier two-liquid solver this plan builds on.
