// Melting (milestone 5): wax is solid below Tsolid and held in place, whatever its density; heat
// that melts it goes into latent heat; and the heat balance still closes exactly.
import { describe, expect, it } from 'vitest';
import { PREVIOUS_DEFAULTS } from '../shared/reference';
import { DEFAULTS, enthalpy, heatInput, type SimParams, type Solver } from '../../src/sim';
import { engines, field } from './engines';

async function waxHeight(sim: Solver): Promise<number> {
  const F = await field(sim, 'F');
  let m = 0, my = 0;
  for (let j = 0; j < sim.ny; j++) for (let i = 0; i < sim.nx; i++) { const f = F[j * sim.nx + i]; m += f; my += f * (j + 0.5) * sim.h; }
  return my / m;
}

const closed: Partial<SimParams> = { ...DEFAULTS, ...PREVIOUS_DEFAULTS, lampPower: 0, hWall: 0, hCap: 0, hFan: 0 };

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('holds solid wax in place even when it is much lighter than the liquid', async () => {
    // a blob 3% lighter than the liquid, at 30 °C (solid)
    const sim = await make({ ...closed, nx: 64, init: 'drop', dropR: 0.01, rho1: 990, Tinit: 30 });
    const y0 = await waxHeight(sim);
    sim.advance(2, 3000);
    expect(Math.abs(await waxHeight(sim) - y0)).toBeLessThan(1e-4);
    // and the same blob molten rises
    const hot = await make({ ...closed, nx: 64, init: 'drop', dropR: 0.01, rho1: 990, Tinit: 55 });
    hot.advance(2, 3000);
    expect(await waxHeight(hot) - y0).toBeGreaterThan(0.005);
  });

  it.skipIf(!available)('puts the heat that melts the wax into latent heat', async () => {
    // a slab of wax only, insulated, heated from below for 400 s; no flow (g = 0). The wax is made
    // a good conductor so the heat spreads through the slab instead of overheating the bottom.
    const base = { ...DEFAULTS, ...PREVIOUS_DEFAULTS, g: 0, sigma: 0, mu1: 1e-6, mu2: 1e-6, freezeF: true, L: 0.02, H: 0.01, nx: 16, initLevel: 1,
      lampPower: 0.5, lampEff: 1, lampWidth: 100, baseCover: 0, heatZone: 0, coolWhole: false, hWall: 0, hCap: 0, hFan: 0, Tinit: 38, k1: 5 };
    const sim = await make(base), noLatent = await make({ ...base, latent: 0 });
    sim.advance(400, 5000); noLatent.advance(400, 5000);
    const T = await field(sim, 'T');
    let stored = 0, melting = 0;
    for (const t of T) { stored += enthalpy(sim.p, 1, t) * sim.h * sim.h; if (t > sim.p.Tsolid && t < sim.p.Tliquid) melting++; }
    const E0 = enthalpy(sim.p, 1, base.Tinit) * sim.nx * sim.ny * sim.h * sim.h;
    const Qt = heatInput(sim.p) * sim.time;
    expect(Math.abs(stored - E0 - Qt) / Qt).toBeLessThan(1e-3);       // every joule accounted for
    expect(melting).toBeGreaterThanOrEqual(T.length / 16);             // a band of it is melting
    // without latent heat the same heat makes it far hotter on average
    const mean = (x: Float32Array) => x.reduce((a, b) => a + b, 0) / x.length;
    expect(mean(await field(noLatent, 'T')) - mean(T)).toBeGreaterThan(5);
  });
});
