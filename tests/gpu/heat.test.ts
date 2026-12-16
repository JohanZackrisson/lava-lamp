// Temperature (milestone 3): conduction against an exact steady profile, the heat balance of the
// whole lamp, transport by the flow without new hot or cold spots, and both engines agreeing.
// Temperature does not yet change the densities, so the flow does not depend on it.
import { describe, expect, it } from 'vitest';
import { PREVIOUS_DEFAULTS } from '../shared/reference';
import { DEFAULTS, heatInput, type SimParams } from '../../src/sim';
import { engines, field, maxDiff } from './engines';

// liquid only, no flow (g = 0 and no surface tension, so nothing drives one)
const still: Partial<SimParams> = { ...DEFAULTS, ...PREVIOUS_DEFAULTS, g: 0, sigma: 0, mu1: 1e-6, mu2: 1e-6, freezeF: true };

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('conducts to the exact steady profile between a heated bottom and a cooled top', async () => {
    // a 2 cm × 1 cm slab of liquid: uniform flux in at the bottom, insulated sides, Robin loss at
    // the top. Steady state: T = Troom + q/hCap + q(H - y)/k, linear in y and the same across x.
    const p = { ...still, L: 0.02, H: 0.01, nx: 16, initLevel: 0, lampPower: 0.02, lampEff: 1, lampWidth: 100,
      hWall: 0, hCap: 500, hFan: 0, baseCover: 0, heatZone: 0, coolWhole: false, Tinit: 22 };
    const sim = await make(p);
    expect(sim.ny).toBe(8);
    const q = heatInput(sim.p) / sim.p.L, k = sim.p.k2;        // W/m², here 50
    sim.advance(3000, 5000);                                    // about 10 times the slowest decay (about 300 s)
    const T = await field(sim, 'T'), exact = (y: number) => p.Tinit + q / p.hCap + q * (sim.Hs - y) / k;
    const span = exact(0) - p.Tinit;
    for (let j = 0; j < sim.ny; j++) for (let i = 0; i < sim.nx; i++)
      expect(Math.abs(T[j * sim.nx + i] - exact((j + 0.5) * sim.h)) / span).toBeLessThan(2e-3);
    const s = await sim.computeStats();
    expect(Math.abs(s.heatLoss - heatInput(sim.p)) / heatInput(sim.p)).toBeLessThan(2e-3);   // what comes in goes out
  });

  it.skipIf(!available).each([
    ['the side glass and the cap', { hWall: 7.8, hCap: 10, hFan: 5, coolWhole: false }],
    ['the whole cooled zone', { hWall: 7.8, hCap: 30, hFan: 20, coolWhole: true }],
  ] as const)('balances heat: stored heat changes by exactly heat in minus heat out, cooling through %s', async (_, cooling) => {
    // the lamp with its wax pool, starting warmer than the room so it loses heat
    const sim = await make({ ...still, ...cooling, nx: 32, Tinit: 40 });
    const Qin = heatInput(sim.p);
    let s = await sim.computeStats();
    const E0 = s.heat;
    let net = 0, through = 0;
    for (let n = 0; n < 100; n++) {
      const dt = 5;                                             // under the conduction limit (about 15 s)
      net += (Qin - s.heatLoss) * dt; through += (Qin + s.heatLoss) * dt;
      sim.step(dt);
      s = await sim.computeStats();
    }
    expect(through).toBeGreaterThan(5e4);                       // a real amount of heat went in and out
    expect(Math.abs((s.heat - E0) - net) / through).toBeLessThan(1e-3);
  });

  it.skipIf(!available)('carries heat with the rising wax without making new extremes', async () => {
    // molten wax lighter than the liquid rises from the pool while the bulb heats it from below
    // (everything starts at room temperature, 50 °C here, so nothing is lost through the walls at first)
    const sim = await make({ ...DEFAULTS, ...PREVIOUS_DEFAULTS, nx: 64, rho1: 1022, Tinit: 50, Troom: 50, initWaveAmp: -0.002, initWaveMode: 2, lampPower: 200 });
    sim.advance(12, 4000);
    const s = await sim.computeStats();
    expect(s.umax).toBeGreaterThan(1e-3);                       // it really is moving
    expect(s.Tmin).toBeGreaterThan(sim.p.Troom - 1e-3);         // nothing colder than the start appears
    expect(s.Tmax).toBeGreaterThan(sim.p.Troom + 0.05);         // the bulb has warmed the bottom
    const T = await field(sim, 'T');
    // the warm layer above the bottom has been stirred upwards: some heat above 2 cm
    let above = 0;
    for (let j = Math.ceil(0.02 / sim.h); j < sim.ny; j++) for (let i = 0; i < sim.nx; i++) above = Math.max(above, T[j * sim.nx + i] - sim.p.Troom);
    expect(above).toBeGreaterThan(1e-3);
  });

  it.skipIf(!available)('keeps a uniform temperature exactly uniform while the wax moves, with no heating', async () => {
    const sim = await make({ ...DEFAULTS, ...PREVIOUS_DEFAULTS, nx: 64, rho1: 1022, Tinit: 50, Troom: 50, initWaveAmp: -0.002, initWaveMode: 2,
      lampPower: 0, hWall: 0, hCap: 0 });
    sim.advance(12, 4000);
    const s = await sim.computeStats();
    expect(s.umax).toBeGreaterThan(1e-3);
    expect(Math.max(s.Tmax - 50, 50 - s.Tmin)).toBeLessThan(1e-4);
  });
});

it.skipIf(!engines.every(e => e.available))('WebGL2 and WebGPU give the same temperature field', async () => {
  const opts = { ...DEFAULTS, ...PREVIOUS_DEFAULTS, nx: 32, rho1: 1022, Tinit: 50, Troom: 50, initWaveAmp: -0.002, initWaveMode: 2, lampPower: 200, wallFilm: 0 };
  const [gl, gpu] = await Promise.all(engines.map(e => e.make(opts)));
  for (let k = 0; k < 300; k++) { gl.step(0.01); gpu.step(0.01); }
  const a = await field(gl, 'T'), b = await field(gpu, 'T');
  const rise = Math.max(...a) - opts.Troom;
  expect(rise).toBeGreaterThan(0.01);
  // the rising plume amplifies the engines' tiny differences in the pressure solve
  expect(maxDiff(a, b) / rise).toBeLessThan(5e-3);
});
