// Engine-independent physics and setup shared by the WebGL2 and WebGPU solvers:
// default parameters, the body force, the time-step limit, grid layout and the initial interface.
//
// Conventions used everywhere in this project
//   - Liquid 1 is the wax (denser than the liquid when cold, so it starts as the lower layer);
//     liquid 2 is the glycol-water liquid around it.
//   - F is the volume fraction of wax in a cell: 1 = all wax, 0 = all liquid.
//   - The container stands still: gravity is the only body force.
//   - T is the temperature in °C at cell centres. Heat comes in through the whole base region
//     (the bulb, absorbed through the bottom part of the bottle that sits inside the base) and
//     leaves through the side walls and the cap to room air. The slice is given a nominal depth
//     equal to its width L, so the bulb's power in W becomes a power per metre of depth (W/m) as
//     the 2D model needs.
//   - Grid: nx × ny square cells of size h. MAC staggering: F and pressure at cell centres,
//     u on vertical faces ((nx+1) × ny values), v on horizontal faces (nx × (ny+1) values).

export type InitialInterface = 'flat' | 'drop' | 'layers' | 'collide' | 'pair';

export interface SimParams {
  L: number; H: number; nx: number;
  rho1: number; mu1: number; rho2: number; mu2: number; sigma: number; g: number;
  /**
   * How strongly the liquid wets the glass, 0–1. At 1 the wax never wets it (contact angle 180°
   * on the wax side): a wax surface that meets a wall curves away from it, so surface tension pulls
   * the wax off the glass. At 0 the surface meets the wall at 90° and the wax can cling to it.
   */
  wetting: number;
  /** How far the wax wets the bottom of the container (0: as the side glass, 1: wax spreads on it). */
  bottomWetting?: number;
  /**
   * The liquid's film on the side glass: wax in the cells touching a side wall is pushed off it
   * with a pressure wallFilm·σ/h (the Laplace pressure of a feature one cell across), so a thin
   * layer of liquid stays between the wax and the glass, as in a real lamp. 0 turns it off.
   */
  wallFilm: number;
  /**
   * Blobs (blobs.ts): how long two blobs must touch before the liquid film between them has
   * drained and they join (s, scaled by the film's viscosity, the tension and the wax's skin; see
   * mergeTime). 0: the wax is one field and touching wax joins at once.
   */
  filmDrainage: number;
  /**
   * How fast a broken film opens from the spot where it broke, as a multiple of openingSpeed in
   * blobs.ts (1 if not set). 0: all of the film opens at once.
   */
  filmOpening?: number;
  /** how strongly the film between two blobs resists being pulled apart or sheared (filmStress; 1 if not set, 0: off) */
  filmSuction?: number;
  /** surfactant on the wax surfaces, 0 (clean) to 1: stretches the film drainage time (mergeTime) */
  surfactant: number;
  /** how often the blobs are sorted out (s of simulated time) */
  blobEvery: number;
  /**
   * The smallest pocket of liquid inside the wax, and the smallest speck of wax in the liquid,
   * that is kept (cells of volume; see inclusions.ts). Smaller ones are not resolved by the grid
   * (their curvature is wrong, so they jitter and stir spurious currents) and are removed every
   * blobEvery, keeping the volume. 0: none removed.
   */
  minBubble: number;
  cfl: number; capf: number; mgCyclesStage1: number; mgCyclesStage2: number;
  preSmooth: number; postSmooth: number; coarseSweeps: number;
  /** WebGPU: the multigrid stops at the first level with at most this many cells (≤ SMALL_SOLVE_CELLS) */
  coarseCells: number;
  init: InitialInterface;
  /** height of the initial flat interface, as a fraction of the container height */
  initLevel: number;
  initTilt: number; initWaveAmp: number; initWaveMode: number; dropR: number;
  /** 'drop': centre of the drop as fractions of the width and the height (default the middle) */
  dropX?: number; dropY?: number;
  /** 'pair': the liquid between the two drops, in cells (6 by default) */
  pairGap?: number;
  /** 'collide': the drops' temperatures, this much above (lower drop) and below (upper drop) Tinit (K) */
  collideDT?: number;
  /** 'layers': depth of the wax layer under the cap, as a fraction of the height */
  initTop: number;
  // ---- heat
  /** room temperature, and the temperature everything starts at (°C) */
  Troom: number; Tinit: number;
  /** if set, the wax starts at this temperature instead (°C) */
  TinitWax?: number;
  /** initial temperature gradient upwards (K/m), and a ripple of this amplitude (K), cos(initWaveMode·πx/L) */
  TinitSlope: number; TinitWave: number;
  /**
   * Density with temperature: ρ_i(T) = ρ_i·(1 - β_i·(T - Tref)), with rho1, rho2 the densities at
   * Tref. β1, β2: volumetric expansion coefficients of the wax and the liquid (1/K).
   */
  Tref: number; beta1: number; beta2: number;
  // ---- wax behaviour (milestone 5)
  /**
   * Melting. The wax is solid below Tsolid and fully molten above Tliquid; between them its molten
   * fraction rises linearly and it absorbs the latent heat `latent` (J/kg). Solid and mushy wax is
   * held in place by a drag mushC·(1-fl)²/(fl³+mushEps) (kg/m³·s), the enthalpy–porosity method of
   * Voller & Prakash (1987).
   */
  Tsolid: number; Tliquid: number; latent: number; mushC: number; mushEps: number;
  /**
   * Set wax is denser than molten wax: by meltShrink·(1-fl) of rho1 (paraffin shrinks 10–15% as it
   * sets). It keeps a lamp's cold cake on the bottom until it melts, and makes a blob that sets sink.
   */
  meltShrink?: number;
  /**
   * Viscosities fall exponentially with temperature: mu_i(T) = mu_i·exp(-muSlope_i·(T - Tmu)),
   * with mu1, mu2 the values at Tmu. The wax's is held at its Tliquid value below Tliquid (the drag
   * takes over from there).
   */
  Tmu: number; muSlope1: number; muSlope2: number;
  /** interfacial tension falls with temperature: sigma(T) = sigma·(1 - sigmaSlope·(T - Tmu)), at least sigma/10 */
  sigmaSlope: number;
  /** specific heat capacity of the wax and of the liquid (J/kg·K) */
  cp1: number; cp2: number;
  /** thermal conductivity of the wax and of the liquid (W/m·K) */
  k1: number; k2: number;
  /**
   * Thermal time-lapse: both heat capacities and the latent heat are divided by this, so heat
   * moves this many times faster while the flow and the buoyancy stay the same. 1 is the real lamp.
   */
  thermalSpeedup: number;
  /**
   * With the time-lapse, also divide both conductivities by thermalSpeedup, so heat spreads inside
   * each liquid at its real rate (and blobs keep real internal temperature differences) while the
   * bulb's heating and the losses through the glass still act thermalSpeedup times faster.
   */
  realConduction: boolean;
  /** bulb power (W), the fraction of it that reaches the liquid, and how the heat spreads across
   *  the width (a bell of this standard deviation, as a fraction of L; large = even). The base
   *  surrounds the bottom of the bottle (baseCover), and the heat is absorbed through the whole
   *  of that region. */
  lampPower: number; lampEff: number; lampWidth: number;
  /** heat transfer coefficients to room air (W/m²·K): side walls (air film plus glass), cap,
   *  and extra cooling on the cap and the walls of the cooling zone (like a fan) */
  hWall: number; hCap: number; hFan: number;
  /** the bottom part of the bottle that sits inside the lamp's base: heated through its whole volume, and losing no heat to the room (fraction of the height) */
  baseCover: number;
  /**
   * The bulb's heat is absorbed through every cell below heatZone of the height (and always the
   * bottom row), the same total for any height. heatZone + coolZone is kept to at most 0.95.
   */
  heatZone: number;
  /**
   * Cooling at the top: the fan acts on the top coolZone of the height (a fraction). With
   * coolWhole, the fan's and the cap's heat is taken out of every cell in that zone, wax and
   * liquid alike, as the bulb's heat comes in through the whole base; without it, only through
   * the side glass in the zone and through the cap. Both give the same loss at a uniform temperature.
   */
  coolZone: number; coolWhole: boolean;
  /** debugging: keep the interface fixed */
  freezeF?: boolean;
  /** debugging: switch off momentum advection */
  noAdvection?: boolean;
}

/**
 * Bodies too small for height-function curvature (a drop of wax or a pocket of liquid that fits
 * within this many cells of an interface cell, so about this many cells across or less) get their
 * curvature from a circle fitted to their own interface instead (both engines' curvature
 * kernels). 10 keeps a 3 mm water bubble (8 cells across) inside a wax drop still; 8 left it half
 * on each method.
 */
export const SMALL_BODY = 10;
/**
 * The fit on those bodies: a least-squares circle through the middles of the PLIC segments within
 * SMALL_FIT cells, weighted by each segment's length and a Gaussian of its distance (SMALL_FIT_SIGMA
 * cells) tapered to zero at SMALL_FIT. On a small drop it sees the whole drop and gives its circle;
 * on a deformed one it follows the local shape, so surface tension pulls it back to round. (The
 * circle of the same area everywhere, used before, has no such pull: a 2 mm drop rising on the
 * default grid was pressed into a sheet 4–9 times wider than tall and rose at 9 mm/s instead of
 * about 20.) 5 and 2.5 keep a drop of 1–2 mm at rest to under 3e-5 m/s; a sharper or untapered
 * weight let the set of segments jump and stirred it at up to 2e-2 m/s.
 */
export const SMALL_FIT = 5;
export const SMALL_FIT_SIGMA = '2.5';
/** Wax spreads on the bottom (bottomWetting) only where no other blob stands within this many cells (both
 *  engines' curvature kernels). 2 let the blobs still meet; 8 took over floor that was free. */
export const FLOOR_REACH = 4;

export const DEFAULTS: SimParams = {
  // container (m): width L, height H, and grid resolution (cells across the width)
  L: 0.1, H: 0.3, nx: 128,

  // liquids (SI units), cold starting values from docs/PLAN.md (temperature comes in milestone 3)
  rho1: 1084.7189097103917, mu1: 0.04,   // wax blend at 20 °C (density solved so it crosses the liquid's at 50.4 °C)
  rho2: 1025, mu2: 1.0e-3,     // water with about 30% propylene glycol
  sigma: 0.010,                // wax–liquid interfacial tension, lowered by surfactant (N/m)
  wetting: 1,                  // the glycol-water liquid wets the glass; the wax does not
  bottomWetting: 1,            // but the wax wets the bottom: it meets it at a small angle and spreads
  wallFilm: 0.1,               // enough to lift a drop resting against the glass off it in about 2 s
  filmDrainage: 1, filmOpening: 1, filmSuction: 1, surfactant: 0.15, blobEvery: 0.1,  // surfactant 0.15: films drain 5.5× slower than clean
  minBubble: 3,                // a pocket or speck under 3 cells of volume is removed
  g: 9.81,

  // heat (docs/PLAN.md, "Properties" and "Heat source at the bottom and cooling at the top")
  Troom: 22, Tinit: 22,        // Mathmos: 20–24 °C rooms work best
  TinitSlope: 0, TinitWave: 0,
  Tref: 20,                    // rho1, rho2 are the densities at 20 °C
  beta1: 2.0e-3, beta2: 2.0e-4,   // the wax expands ten times as fast as the liquid, so the densities cross (at 50.4 °C)
                                  // and the wax's buoyancy changes 1.96 kg/m³ per K (Walker's patent, US3570156: 0.12)

  // wax behaviour (docs/PLAN.md, "Properties"; estimates to be tuned in milestone 6)
  Tsolid: 40, Tliquid: 48,     // melt range; the patents give fluid at 45–50 °C
  latent: 2.0e5,               // paraffin 200–220 J/g
  meltShrink: 0.1,             // set wax 10% denser than molten: the cold cake stays down until it melts
  mushC: 1e7, mushEps: 0.1,    // solid wax creeps at under a micrometre per second
  Tmu: 50,                     // mu1, mu2 and sigma are the values at 50 °C
  muSlope1: 0.03,              // molten wax: viscosity halves every 23 K (estimate)
  muSlope2: 0.025,             // water with 30% glycol: about 2 mPa·s at 20 °C, 1 at 50
  sigmaSlope: 0.01,            // 1% per K: 1e-4 N/m per K, typical of oil–water interfaces
  cp1: 2500, cp2: 3800,        // paraffin 2.1–2.9 J/g·K; water with 30% glycol (estimate)
  k1: 0.2, k2: 0.5,            // estimates
  thermalSpeedup: 1, realConduction: false,   // real time by default; a time-lapse speeds every heat process alike
  lampPower: 40, lampEff: 0.5, lampWidth: 10,     // half of it into the liquid, evenly over the base; with the realistic losses the
                                                  // lamp settles at about 57 °C, 7 °C over the crossover: hot at the bottom, cool at the top
  hWall: 9,                    // the side glass: still-air convection 3–5 W/m²K plus radiation 5–6, through 3 mm glass
  hCap: 8, hFan: 0,            // the top: the metal cap (5–10 W/m²K); no fan, as in a real lamp
  baseCover: 0.1, heatZone: 0.1,
  coolZone: 0.1, coolWhole: true,

  // numerics
  cfl: 0.5,                    // advective Courant number (the interface advection needs ≤ 0.5)
  capf: 1.41,                  // factor on the capillary time-step limit (1.41: Basilisk's limit)
  mgCyclesStage1: 1,           // multigrid V-cycles in the first Runge–Kutta stage
  mgCyclesStage2: 2,           // ... and in the second (final) one
  preSmooth: 2, postSmooth: 2, // red-black Gauss–Seidel sweeps before / after coarse correction
  coarseSweeps: 12,            // only used if the coarsest level is too big for the direct solve
  coarseCells: 576,            // WebGPU: size of the coarsest level, solved in one workgroup

  // initial interface: 'flat' at initLevel of the height (optionally tilted by initTilt degrees,
  // or a cosine wave), 'drop', or 'layers': the 'flat' pool plus a wax layer initTop deep under the cap
  init: 'flat', initLevel: 0.3, initTilt: 0, initWaveAmp: 0, initWaveMode: 1, dropR: 0.01, initTop: 0.05,
};

// The coarsest multigrid level is solved inside a single shader when it has at most this many cells.
export const DIRECT_SOLVE_CELLS = 64;
// The WebGPU solver instead stops at the first level with at most p.coarseCells cells and solves
// it with red-black SOR in one workgroup (shared memory), in a single dispatch, saving the passes
// of the levels below. The solve runs on one group of GPU cores, so it must stay small: 2,304
// cells cost about 1 ms on an Apple GPU. This is the largest size the shared memory holds.
export const SMALL_SOLVE_CELLS = 2304;

// ---------- grid ----------

// Cell counts are rounded so that the grid halves cleanly for several multigrid levels.
export interface GridLayout { nx: number; ny: number; h: number; Hs: number }
export interface LevelSize { w: number; h: number; hl: number }

export function gridLayout(p: SimParams): GridLayout {
  const nx = Math.max(16, Math.round(p.nx / 16) * 16);
  const h = p.L / nx;
  const ny = Math.max(8, Math.round(p.H / h / 8) * 8);
  return { nx, ny, h, Hs: ny * h }; // Hs: container height actually simulated (a whole number of cells)
}

// Multigrid hierarchy: halve the grid until it is odd-sized or small enough for the direct solve.
export function multigridLevels(nx: number, ny: number, h: number, coarsest = DIRECT_SOLVE_CELLS): LevelSize[] {
  const levels: LevelSize[] = [];
  let w = nx, hh = ny, hl = h;
  for (;;) {
    levels.push({ w, h: hh, hl });
    if (w % 2 || hh % 2 || w * hh <= coarsest || hh <= 1) break;
    w /= 2; hh /= 2; hl *= 2;
  }
  return levels;
}

// Over-relaxation factor used by the direct solve of the coarsest level.
export const sorOmega = (w: number, h: number): number => 2 / (1 + Math.sin(Math.PI / Math.max(w, h)));

// Sizes of the 4:1 reduction chain that sums the statistics down to a single value.
export function reductionChain(nx: number, ny: number): { w: number; h: number }[] {
  const sizes = [{ w: nx, h: ny }];
  let w = nx, h = ny;
  while (w > 1 || h > 1) { w = Math.ceil(w / 4); h = Math.ceil(h / 4); sizes.push({ w, h }); }
  return sizes;
}

// ---------- time step ----------

// Largest stable time step: the smallest of the capillary-wave limit (Brackbill et al.),
// the explicit-viscosity and explicit heat-conduction limits and the advective CFL limit.
export function stableTimeStep(p: SimParams, h: number, umax: number): number {
  const l = timeStepLimits(p, h, umax);
  return Math.min(l.capillary, l.viscous, l.thermal, l.advective);
}

/**
 * The three limits on the time step (s): the shortest capillary wave (√(ρ̄h³/2πσ), times p.capf;
 * Basilisk uses √(ρ̄h³/πσ), i.e. capf = √2), explicit viscosity, and the advective CFL condition
 * (p.cfl·h/umax; the interface advection is designed for CFL ≤ 0.5).
 */
export function timeStepLimits(p: SimParams, h: number, umax: number): { capillary: number; viscous: number; thermal: number; advective: number } {
  // the largest tension and viscosities: at the coldest temperature the lamp can have
  const Tcold = Math.min(p.Troom, p.Tinit, p.TinitWax ?? p.Tinit) - 5;
  const capillary = Math.sqrt((p.rho1 + p.rho2) * 0.5 * h ** 3 / (2 * Math.PI * Math.max(sigmaAt(p, Tcold), 1e-12))) * p.capf;
  const nuMax = Math.max(viscosityAt(p, 1, Tcold) / p.rho1, viscosityAt(p, 2, Tcold) / p.rho2);
  // The full stress tensor (2μ on the normal terms) puts the largest eigenvalue of the explicit
  // viscous operator at about 12ν/h² for modes the projection does not remove exactly, so the
  // limit is h²/6ν, with a margin: 0.55·h²/4ν. (0.8·h²/4ν, enough for the plain Laplacian, let
  // checkerboard noise grow in the thick wax.)
  const viscous = 0.55 * h * h / (4 * nuMax);
  const advective = p.cfl * h / Math.max(umax, 1e-6);
  // explicit conduction: dt·α·4/h² ≤ 1 for the most diffusive liquid (with a 20% margin, as for viscosity)
  const th = thermalProperties(p), alphaMax = Math.max(th.k1 / th.rc1, th.k2 / th.rc2);
  const thermal = 0.8 * h * h / (4 * alphaMax);
  return { capillary, viscous, thermal, advective };
}

// Split a time interval T into equal steps no larger than the stable step, and run them.
// Returns the number of steps taken (at most maxSteps).
export function advanceBy(sim: { maxStableDt(): number; step(dt: number): void }, T: number, maxSteps: number): number {
  let n = 0, left = T;
  while (left > 1e-9 && n < maxSteps) {
    const steps = Math.ceil(left / sim.maxStableDt() - 1e-9);
    const dt = left / steps;
    sim.step(dt); left -= dt; n++;
  }
  return n;
}

// ---------- body force ----------

// Force per unit mass on the liquids. The container stands still, so this is gravity alone; the
// rotation terms stay in the kernels (zero here) until the solver is reworked for heat transport.
//   G     : gravity (m/s²), in container coordinates
//   thd   : rotation rate (always 0)
//   thdd  : rotation acceleration (always 0)
//   pivot : rotation axis position (unused while thd = thdd = 0)
export interface BodyForcing { G: [number, number]; thd: number; thdd: number; pivot: [number, number] }

export function bodyForcing(p: SimParams, Hs: number): BodyForcing {
  return { G: [0, -p.g], thd: 0, thdd: 0, pivot: [p.L / 2, Hs / 2] };
}

// ---------- heat ----------

/** Heat the bulb puts into the liquid per metre of depth (W/m). */
export const heatInput = (p: SimParams): number => p.lampPower * p.lampEff / p.L;

/** Height of the heated zone as a fraction of the height, kept clear of the cooling zone. */
export const heatZoneFraction = (p: SimParams): number => Math.max(0, Math.min(p.heatZone, 0.95 - p.coolZone));

/** Whether cell row j lies in the heated zone, where the bulb's heat is absorbed (always the bottom row). */
export const inHeatZone = (p: SimParams, j: number, ny: number, h: number): boolean =>
  j === 0 || (j + 0.5) * h < heatZoneFraction(p) * ny * h;

/**
 * Peak heat the bulb puts into the liquid per unit volume (W/m³). The bulb's heat is absorbed
 * through the whole heated zone, not only at the glass: every cell in it (inHeatZone) gets
 * q0·exp(-(x - L/2)²/2s²). With heatZone 0 that is the bottom row alone, the same as a flux
 * through the bottom. q0 is chosen so the heat summed over the grid is exactly heatInput (no heat
 * goes missing to the discretisation), whatever the zone's height.
 */
export function lampPeakFlux(p: SimParams, nx: number, ny: number, h: number): number {
  const s = p.lampWidth * p.L;
  let row = 0, rows = 0;
  for (let i = 0; i < nx; i++) row += Math.exp(-(((i + 0.5) * h - p.L / 2) ** 2) / (2 * s * s)) * h * h;
  for (let j = 0; j < ny; j++) if (inHeatZone(p, j, ny, h)) rows++;
  return heatInput(p) / (row * rows);
}

/** Whether cell row j lies in the cooling zone at the top. */
export const inCoolZone = (p: SimParams, j: number, ny: number, h: number): boolean =>
  (j + 0.5) * h > (1 - p.coolZone) * ny * h;

/**
 * The cooling zone on the grid: y0, the height above which cell centres are in it (m), and hv, the
 * loss per unit volume and kelvin (W/m³·K) that coolWhole takes out of every cell in it. hv is
 * set so a uniform temperature loses the same as the fan on the side glass of the zone's rows
 * plus the cap and fan at the top: (2·Z·hFan + L·(hCap + hFan)) / (L·Z), Z the zone's rows' height.
 * hv is 0 without coolWhole.
 */
export function coolZoneLoss(p: SimParams, ny: number, h: number): { y0: number; hv: number } {
  let rows = 0;
  for (let j = 0; j < ny; j++) if (inCoolZone(p, j, ny, h)) rows++;
  const Z = rows * h, y0 = (1 - p.coolZone) * ny * h;
  if (!p.coolWhole || rows === 0) return { y0, hv: 0 };
  return { y0, hv: (2 * Z * p.hFan + p.L * (p.hCap + p.hFan)) / (p.L * Z) };
}

/** Density of the wax (i = 1) or the liquid (i = 2) at temperature T (kg/m³). */
export function densityAt(p: SimParams, i: 1 | 2, T: number): number {
  return i === 1 ? p.rho1 * (1 - p.beta1 * (T - p.Tref)) : p.rho2 * (1 - p.beta2 * (T - p.Tref));
}

/** Temperature at which wax and liquid have the same density (°C); NaN if they never do. */
export function crossoverTemperature(p: SimParams): number {
  const slope = p.rho2 * p.beta2 - p.rho1 * p.beta1;   // ρ1(T) - ρ2(T) = (ρ1 - ρ2) + slope·(T - Tref)
  return slope === 0 ? NaN : p.Tref + (p.rho2 - p.rho1) / slope;
}

/**
 * Wax density at Tref (kg/m³) that puts the crossover at Tc, given the liquid's density and both
 * expansion coefficients: ρ1 = ρ2·(1 - β2·(Tc - Tref)) / (1 - β1·(Tc - Tref)).
 */
export function waxDensityForCrossover(p: Pick<SimParams, 'rho2' | 'beta1' | 'beta2' | 'Tref'>, Tc: number): number {
  return p.rho2 * (1 - p.beta2 * (Tc - p.Tref)) / (1 - p.beta1 * (Tc - p.Tref));
}

/** How much lighter the wax gets than the liquid per kelvin of warming (kg/m³·K): ρ1β1 - ρ2β2. */
export const buoyancySensitivity = (p: Pick<SimParams, 'rho1' | 'rho2' | 'beta1' | 'beta2'>): number =>
  p.rho1 * p.beta1 - p.rho2 * p.beta2;

/** Molten fraction of the wax at temperature T (0 solid, 1 molten). */
export const moltenFraction = (p: SimParams, T: number): number =>
  Math.min(1, Math.max(0, (T - p.Tsolid) / (p.Tliquid - p.Tsolid)));

/** Viscosity of the wax (i = 1) or the liquid (i = 2) at temperature T (Pa·s). */
export function viscosityAt(p: SimParams, i: 1 | 2, T: number): number {
  return i === 1 ? p.mu1 * Math.exp(-p.muSlope1 * (Math.max(T, p.Tliquid) - p.Tmu)) : p.mu2 * Math.exp(-p.muSlope2 * (T - p.Tmu));
}

/** Interfacial tension at temperature T (N/m). */
export const sigmaAt = (p: SimParams, T: number): number => p.sigma * Math.max(1 - p.sigmaSlope * (T - p.Tmu), 0.1);
/** The wax's surface tension (N/m) at the coldest and the hottest of two temperatures (°C). */
export function tensionRange(p: SimParams, Ta: number, Tb: number): { cold: number; hot: number } {
  return { cold: sigmaAt(p, Math.min(Ta, Tb)), hot: sigmaAt(p, Math.max(Ta, Tb)) };
}

/**
 * Heat per unit volume a cell with wax fraction F holds above Troom (J/m³), latent heat of melting
 * included.
 */
export function enthalpy(p: SimParams, F: number, T: number): number {
  const f = Math.min(1, Math.max(0, F)), th = thermalProperties(p);
  return f * (th.rc1 * (T - p.Troom) + th.latV * (moltenFraction(p, T) - moltenFraction(p, p.Troom)))
    + (1 - f) * th.rc2 * (T - p.Troom);
}

/**
 * The thermal properties the solvers use: volumetric heat capacities of the wax and the liquid
 * (J/m³·K) and the wax's latent heat per unit volume (J/m³), divided by the thermal time-lapse
 * factor, and the conductivities (W/m·K), divided by it too when realConduction is set. Everything
 * thermal goes through here.
 */
export function thermalProperties(p: SimParams): { rc1: number; rc2: number; latV: number; k1: number; k2: number } {
  const s = 1 / Math.max(p.thermalSpeedup || 1, 1e-6), sk = p.realConduction ? s : 1;
  return { rc1: p.rho1 * p.cp1 * s, rc2: p.rho2 * p.cp2 * s, latV: p.rho1 * p.latent * s, k1: p.k1 * sk, k2: p.k2 * sk };
}

/** Reference density subtracted from the gravity term (the hydrostatic part goes into the pressure). */
export const referenceDensity = (p: SimParams): number => 0.5 * (p.rho1 + p.rho2);

/** Initial temperature in every cell (°C), given the initial wax fraction. */
/**
 * The starting temperature. Where the wax starts at a temperature of its own and D is given, a cell
 * holding both liquids gets each its own (D = T_wax - T_water, T their heat-capacity weighted mean);
 * without D, T is their volume-weighted mean.
 */
export function initialTemperature(p: SimParams, F: Float32Array, nx: number, ny: number, h: number, D?: Float32Array): Float32Array<ArrayBuffer> {
  const T = new Float32Array(nx * ny), k = (p.initWaveMode || 1) * Math.PI / p.L, th = thermalProperties(p);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = (i + 0.5) * h, y = (j + 0.5) * h, f = F[j * nx + i];
    const liquid = p.Tinit + (p.TinitSlope || 0) * y + (p.TinitWave || 0) * Math.cos(k * x);
    // 'collide': the lower drop warmer (it rises), the upper one cooler (it sinks)
    const wax = p.init === 'collide' ? p.Tinit + (y < 0.5 * ny * h ? 1 : -1) * (p.collideDT ?? 5) : p.TinitWax;
    if (wax === undefined) T[j * nx + i] = liquid;
    else if (D && f > 1e-6 && f < 1 - 1e-6) {
      const w = f * th.rc1 / (f * th.rc1 + (1 - f) * th.rc2);
      T[j * nx + i] = liquid + w * (wax - liquid); D[j * nx + i] = wax - liquid;
    } else T[j * nx + i] = f * wax + (1 - f) * liquid;
  }
  return T;
}

/**
 * Rough steady temperature of a well-stirred lamp (°C): where the bulb's heat equals what the
 * glass above the base and the cap lose to the room. The real lamp is warmer at the bottom and
 * cooler at the top, but this is close enough to start a run near its working state.
 */
export function warmEquilibrium(p: SimParams, Hs: number): number {
  const loss = 2 * (1 - p.baseCover) * Hs * p.hWall + 2 * p.coolZone * Hs * p.hFan + p.L * (p.hCap + p.hFan);   // W/m per K
  return p.Troom + heatInput(p) / Math.max(loss, 1e-9);
}

/** Volumetric heat capacity ρ·c_p of a cell with wax fraction F (J/m³·K). */
export const heatCapacity = (p: SimParams, F: number): number => {
  const f = Math.min(1, Math.max(0, F)), th = thermalProperties(p);
  return f * th.rc1 + (1 - f) * th.rc2;
};

// ---------- theory ----------

// Linear inviscid dispersion relation for interfacial waves between two layers under a rigid lid
// (lower layer 1, thickness h1; upper layer 2, thickness h2). Returns the angular frequency.
export interface TwoLayers { rho1: number; rho2: number; h1: number; h2: number; sigma: number; g: number }

export function interfacialOmega(k: number, { rho1, rho2, h1, h2, sigma, g }: TwoLayers): number {
  return Math.sqrt(((rho1 - rho2) * g * k + sigma * k ** 3) / (rho1 / Math.tanh(k * h1) + rho2 / Math.tanh(k * h2)));
}

// ---------- initial interface ----------

// Area of the unit square below the line m1·x + m2·y = a, for m1, m2 >= 0 and m1 + m2 = 1
// (the standard PLIC "volume from line constant" formula).
export function cutVolume(m1: number, m2: number, a: number): number {
  if (a <= 0) return 0;
  if (a >= 1) return 1;
  const mn = Math.min(m1, m2), mx = Math.max(m1, m2);
  if (a < mn) return a * a / (2 * mn * mx);
  if (a <= mx) return (a - 0.5 * mn) / mx;
  const b = 1 - a;
  return 1 - b * b / (2 * mn * mx);
}

// Fraction of the unit cell below the line y = c + slope·x (cell units).
function fractionBelowLine(slope: number, c: number): number {
  let mx = -slope, my = 1, a = c;
  if (mx < 0) { a -= mx; mx = -mx; }
  const s = mx + my;
  return cutVolume(mx / s, my / s, a / s);
}

// Initial wax volume fraction in every cell, row by row (index j*nx + i).
export function initialVolumeFraction(p: SimParams, nx: number, ny: number, h: number, Hs: number): Float32Array<ArrayBuffer> {
  const F = new Float32Array(nx * ny);
  const slope = Math.tan((p.initTilt || 0) * Math.PI / 180);
  const L = p.L, A = p.initWaveAmp || 0, k = (p.initWaveMode || 1) * Math.PI / L, y0 = (p.initLevel ?? 0.5) * Hs;
  const S = 64; // sub-samples per cell side for curved interfaces
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let v: number;
    if (p.init === 'drop' || p.init === 'collide' || p.init === 'pair') {
      // circular drop of wax, radius dropR, centred at (dropX·L, dropY·Hs), the middle by default;
      // 'collide': two of them on the centre line, 3 radii above and below the middle (4 radii of liquid
      // between them), so they meet within seconds whatever the container's height;
      // 'pair': two of them side by side in the middle, pairGap cells of liquid between them
      const R = p.dropR, off = R + 0.5 * (p.pairGap ?? 6) * h;
      const centres: [number, number][] = p.init === 'collide' ? [[0.5 * L, 0.5 * Hs - 3 * R], [0.5 * L, 0.5 * Hs + 3 * R]]
        : p.init === 'pair' ? [[0.5 * L - off, 0.5 * Hs], [0.5 * L + off, 0.5 * Hs]] : [[(p.dropX ?? 0.5) * L, (p.dropY ?? 0.5) * Hs]];
      // only cells the circle's edge crosses are sub-sampled (S² points each); the rest are 0 or 1
      const xc = (i + 0.5) * h, yc = (j + 0.5) * h, d = Math.min(...centres.map(([cx, cy]) => Math.hypot(xc - cx, yc - cy)));
      if (d >= R + h) v = 0;
      else if (d <= R - h) v = 1;
      else {
        let inside = 0;
        for (let a = 0; a < S; a++) for (let b = 0; b < S; b++) {
          const x = (i + (a + 0.5) / S) * h, y = (j + (b + 0.5) / S) * h;
          if (centres.some(([cx, cy]) => (x - cx) ** 2 + (y - cy) ** 2 < R * R)) inside++;
        }
        v = inside / (S * S);
      }
    } else if (A) {
      // standing-wave start: interface at y0 + A cos(kx)
      let s = 0;
      for (let a = 0; a < S; a++) {
        const x = (i + (a + 0.5) / S) * h, yI = y0 + A * Math.cos(k * x);
        s += Math.min(1, Math.max(0, (yI - j * h) / h));
      }
      v = s / S;
    } else {
      // flat interface at height y0 through the centre line, tilted by initTilt: y <= y0 + slope (x - L/2)
      const c = (y0 - j * h + slope * (i * h - L / 2)) / h;
      v = fractionBelowLine(slope, c);
    }
    // 'layers': a second, flat wax layer filling y > (1 - initTop)·Hs, under the cap
    if (p.init === 'layers') v = Math.min(1, v + Math.min(1, Math.max(0, ((j + 1) * h - (1 - (p.initTop ?? 0.05)) * Hs) / h)));
    F[j * nx + i] = v;
  }
  return F;
}
