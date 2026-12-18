// liquid-sim's water-and-oil set-up, which its tests were validated against (wave periods, Laplace
// pressure, rest state). The solver tests keep using it so that the reused solver is checked
// against the same known answers; the lava lamp's own liquids get their own tests.
import type { SimParams } from '../../src/sim/physics';

export const WATER_OIL: Partial<SimParams> = {
  rho1: 998, mu1: 1.0e-3,      // water at 20 °C
  rho2: 850, mu2: 0.030,       // light mineral oil
  sigma: 0.050,
  initLevel: 0.5,              // interface through the middle of the tank
  wetting: 0,                  // liquid-sim's walls: the interface meets them at 90°
  beta1: 0, beta2: 0,          // densities that do not change with temperature
  lampPower: 0,                // and no heating
  Tsolid: -100, Tliquid: -99,  // always liquid
  muSlope1: 0, muSlope2: 0, sigmaSlope: 0,   // properties that do not change with temperature
};

// The lamp defaults before they were changed to Zeta's lamp at 64 s (DEFAULTS in physics.ts): the
// heat and buoyancy tests were set up and checked with these, so they keep using them.
export const PREVIOUS_DEFAULTS: Partial<SimParams> = {
  thermalSpeedup: 1, realConduction: false, heatZone: 0.5, coolZone: 1 / 3, initLevel: 0.15, surfactant: 0.5,
  Tsolid: 40, Tliquid: 48, mushC: 1e7, meltShrink: 0,
  rho1: 1028.5, mu1: 0.05, beta1: 6.8e-4, beta2: 5.7e-4, hFan: 0, lampPower: 35, hWall: 0, hCap: 52,
};
