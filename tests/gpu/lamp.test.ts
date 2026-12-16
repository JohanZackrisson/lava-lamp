// The lava lamp's own liquids (DEFAULTS): cold wax rests at the bottom, and wax made lighter than
// the liquid (as warm wax is) breaks out of the pool and rises, without clinging to the glass.
import { describe, expect, it } from 'vitest';
import { DEFAULTS } from '../../src/sim';
import { PREVIOUS_DEFAULTS } from '../shared/reference';
import { engines, field } from './engines';

const lamp = { ...DEFAULTS, ...PREVIOUS_DEFAULTS, nx: 64 };   // a pool 15% deep: the wall check starts above it

/** Height of the highest cell that is mostly wax (m). */
async function waxTop(sim: Awaited<ReturnType<(typeof engines)[number]['make']>>): Promise<number> {
  const F = await field(sim, 'F');
  let top = 0;
  for (let j = 0; j < sim.ny; j++) for (let i = 0; i < sim.nx; i++) if (F[j * sim.nx + i] > 0.5) top = Math.max(top, (j + 1) * sim.h);
  return top;
}

/** Height of the wax's centre of mass (m). */
async function waxHeight(sim: Awaited<ReturnType<(typeof engines)[number]['make']>>): Promise<number> {
  const F = await field(sim, 'F');
  let m = 0, my = 0;
  for (let j = 0; j < sim.ny; j++) for (let i = 0; i < sim.nx; i++) { const f = F[j * sim.nx + i]; m += f; my += f * (j + 0.5) * sim.h; }
  return my / m;
}

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('keeps cold wax at rest at the bottom', async () => {
    const sim = await make({ ...lamp, lampPower: 0 });   // the lamp switched off
    const y0 = await waxHeight(sim);
    sim.advance(2, 1000);
    expect((await sim.computeStats()).umax).toBeLessThan(1e-4);
    expect(Math.abs(await waxHeight(sim) - y0)).toBeLessThan(1e-5);
  });

  it.skipIf(!available)('lets wax lighter than the liquid rise out of the pool', async () => {
    const sim = await make({ ...lamp, rho1: 1022, Tinit: 50, Troom: 50, initWaveAmp: -0.002, initWaveMode: 2 });
    // the ripple grows for about 10 s (Rayleigh–Taylor, slowed by the wax's viscosity), then
    // plumes break out of the 4.5 cm pool
    const top0 = await waxTop(sim);
    sim.advance(14, 4000);
    const s = await sim.computeStats();
    expect(Math.abs(s.vol1 - s.vol0) / s.vol0).toBeLessThan(1e-5);   // wax volume conserved
    expect(await waxTop(sim)).toBeGreaterThan(top0 + 0.025);          // plumes 2.5 cm above the pool
  });

  it.skipIf(!available)('keeps rising wax off the glass when the liquid wets it', async () => {
    const sim = await make({ ...lamp, rho1: 1022, Tinit: 50, Troom: 50, initWaveAmp: -0.002, initWaveMode: 2, wetting: 1 });
    sim.advance(10, 4000);
    expect(await waxTop(sim)).toBeGreaterThan(0.07);                  // a plume has risen ...
    const F = await field(sim, 'F'), above = Math.ceil(0.2 * sim.ny); // ... and above the pool
    let onWalls = 0;                                                  // no wax touches the side walls
    for (let j = above; j < sim.ny; j++) onWalls += F[j * sim.nx] + F[j * sim.nx + sim.nx - 1];
    // a passing plume may brush a wall cell for a moment (the film then pushes it off): 0.016 of a
    // cell on WebGL with the film; a wax film on the glass would be tens of cells
    expect(onWalls).toBeLessThan(0.05);
  });
});
