// Buoyancy from temperature (milestone 4): each liquid's density falls as it warms, the wax's
// faster, so warm wax rises and cool wax sinks; a liquid heated from below starts to convect at
// the textbook Rayleigh number; and a stable temperature layering drives no flow.
import { describe, expect, it } from 'vitest';
import { PREVIOUS_DEFAULTS } from '../shared/reference';
import { DEFAULTS, crossoverTemperature, type SimParams, type Solver } from '../../src/sim';
import { engines, field } from './engines';

/** Height of the wax's centre of mass (m). */
async function waxHeight(sim: Solver): Promise<number> {
  const F = await field(sim, 'F');
  let m = 0, my = 0;
  for (let j = 0; j < sim.ny; j++) for (let i = 0; i < sim.nx; i++) { const f = F[j * sim.nx + i]; m += f; my += f * (j + 0.5) * sim.h; }
  return my / m;
}

// no heat in or out: only the temperatures the liquids start with
const closed: Partial<SimParams> = { ...DEFAULTS, ...PREVIOUS_DEFAULTS, lampPower: 0, hWall: 0, hCap: 0, hFan: 0 };
const blob: Partial<SimParams> = { ...closed, nx: 64, init: 'drop', dropR: 0.01, Tinit: 50 };

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('lets a blob of wax warmer than the crossover rise, and a cooler one sink', async () => {
    // liquid at 55 °C; both blobs molten (above 48 °C), one hotter and one cooler than the liquid
    const warm = await make({ ...blob, Tinit: 55, TinitWax: 65 }), cool = await make({ ...blob, Tinit: 55, TinitWax: 48.5 });
    const y0 = await waxHeight(warm);
    warm.advance(3, 3000); cool.advance(3, 3000);
    expect(await waxHeight(warm) - y0).toBeGreaterThan(0.005);
    expect(await waxHeight(cool) - y0).toBeLessThan(-0.005);
  });

  it.skipIf(!available)('with both liquids at one temperature, floats wax above the crossover and sinks it below', async () => {
    // 60 °C: the wax is about 1 kg/m³ lighter. 35 °C: about 1.8 kg/m³ heavier; the melting range is
    // moved down for that run so the wax is liquid and free to sink instead of held by the mush drag.
    const hot = await make({ ...blob, Tinit: 60, TinitWax: 60 });
    const cold = await make({ ...blob, Tinit: 35, TinitWax: 35, Tsolid: 20, Tliquid: 25 });
    const y0 = await waxHeight(hot);
    hot.advance(3, 3000); cold.advance(3, 3000);
    expect(await waxHeight(hot) - y0).toBeGreaterThan(0.003);
    expect(await waxHeight(cold) - y0).toBeLessThan(-0.003);
  });

  it.skipIf(!available)('holds a blob at the crossover temperature still', async () => {
    const Tc = crossoverTemperature(DEFAULTS as SimParams);
    expect(Tc).toBeGreaterThan(49); expect(Tc).toBeLessThan(52);   // docs/PLAN.md: the densities cross at 50 °C
    const sim = await make({ ...blob, Tinit: Tc, TinitWax: Tc });
    sim.advance(2, 3000);
    expect((await sim.computeStats()).umax).toBeLessThan(1e-4);    // only the spurious currents of surface tension
  });

  it.skipIf(!available)('keeps a liquid that is warmer above than below at rest', async () => {
    // stable layering, 60 K over the height, nothing heated or cooled
    const sim = await make({ ...closed, nx: 64, initLevel: 0, TinitSlope: 200 });
    sim.advance(2, 3000);
    expect((await sim.computeStats()).umax).toBeLessThan(2e-6);
  });
});

// Rayleigh–Bénard onset. A layer of liquid heated with a fixed flux from below and held at a fixed
// temperature above (a very large hCap) starts to convect at Ra = gβΔT·H³/(νκ) = 1295.78 between
// rigid walls (Sparrow, Goldstein & Jonsson 1964), with ΔT = qH/k the conduction temperature
// difference. The box is 4 layers wide with insulated, no-slip side walls, which raise the onset
// a little; this grid puts it about 2% above. The liquid gets a Prandtl number of 1 (the onset does
// not depend on it) so the test runs in a minute. It starts in the exact conduction profile with a
// 1% ripple: below onset the flow it stirs dies away, above onset it grows.
const RA_C = 1295.78;
function rayleighBenard(ratio: number): Partial<SimParams> {
  const H = 0.005, L = 0.02, rho = DEFAULTS.rho2, cp = DEFAULTS.cp2, mu = DEFAULTS.mu2;
  const nu = mu / rho, k = rho * cp * nu, kappa = k / (rho * cp);          // Pr = ν/κ = 1
  const dT = ratio * RA_C * nu * kappa / (DEFAULTS.g * DEFAULTS.beta2 * H ** 3), q = dT * k / H, hCap = 1e5;
  return {
    ...DEFAULTS, ...PREVIOUS_DEFAULTS, L, H, nx: 64, initLevel: 0, sigma: 0, mu1: mu, k2: k, muSlope2: 0,   // ν fixed, as Ra assumes
    lampPower: q * L * L, lampEff: 1, lampWidth: 100,                     // uniform flux q (W/m²) at the bottom
    hWall: 0, hCap, hFan: 0, baseCover: 0, heatZone: 0, coolWhole: false, Troom: 22,
    Tinit: 22 + q / hCap + q * H / k, TinitSlope: -q / k,                 // conduction profile
    TinitWave: 0.01 * dT, initWaveMode: 3,                                // seed: about the critical wavelength
  };
}

const first = engines.find(e => e.available);
it.skipIf(!first)('starts convecting within 5% of the critical Rayleigh number', async () => {
  const growth = async (ratio: number) => {
    const sim = await first!.make(rayleighBenard(ratio));
    expect(sim.ny).toBe(16);
    sim.advance(15, 5000);
    const ke1 = (await sim.computeStats()).ke;
    sim.advance(45, 5000);
    return (await sim.computeStats()).ke / ke1;
  };
  expect(await growth(0.95)).toBeLessThan(0.7);    // below onset: dies away
  expect(await growth(1.05)).toBeGreaterThan(1.5); // above onset: grows
}, 300_000);
