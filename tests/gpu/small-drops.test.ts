// Drops only a few cells across, with the lamp's liquids: the small-body curvature (a circle
// fitted to the drop's own interface, SMALL_FIT in physics.ts) must keep them round and still at
// rest, and let them rise at the speed a finer grid gives. With the circle of the same area
// everywhere, a 2 mm drop on this grid was pressed into a sheet 4–9 times wider than tall and rose
// at 9 mm/s; on a grid twice as fine it stays round and rises at about 19 mm/s.
import { describe, expect, it } from 'vitest';
import { DEFAULTS, type SimParams } from '../../src/sim';
import { engines, field } from './engines';

// a 2 mm drop in a 2.5 cm × 5 cm box with the lamp's 0.78 mm cells (2.6 cells of radius), all at
// 56 °C (the wax 11 kg/m³ lighter than the liquid), heat off
const drop = { ...DEFAULTS, L: 0.025, H: 0.05, nx: 32, init: 'drop', dropR: 0.002, dropY: 0.3,
  lampPower: 0, hWall: 0, hCap: 0, hFan: 0, Troom: 56, Tinit: 56 } as SimParams;

/** the wax's centroid height (m) and its width over its height (from the second moments) */
async function shape(sim: Awaited<ReturnType<typeof engines[0]['make']>>) {
  const F = await field(sim, 'F'), nx = sim.nx, ny = sim.ny;
  let V = 0, x = 0, y = 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const f = F[j * nx + i]; V += f; x += f * (i + 0.5); y += f * (j + 0.5); }
  x /= V; y /= V;
  let xx = 0, yy = 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const f = F[j * nx + i]; xx += f * (i + 0.5 - x) ** 2; yy += f * (j + 0.5 - y) ** 2; }
  return { y: y * sim.h, aspect: Math.sqrt(xx / yy) };
}

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('keeps a drop 2.6 cells in radius round as it rises, at the resolved speed', async () => {
    const sim = await make(drop);
    sim.advance(0.4, 100_000);
    const a = await shape(sim);
    sim.advance(0.8, 100_000);
    const b = await shape(sim);
    expect(b.aspect).toBeLessThan(1.2);
    expect(b.aspect).toBeGreaterThan(1 / 1.2);
    expect((b.y - a.y) / 0.8).toBeGreaterThan(0.014);   // m/s (17 mm/s; 8 before)
  }, 600_000);

  it.skipIf(!available)('keeps a drop 1.3 and one 2.6 cells in radius still without gravity', async () => {
    for (const dropR of [0.001, 0.002]) {
      const sim = await make({ ...drop, H: 0.025, dropY: 0.5, g: 0, dropR });
      sim.advance(0.5, 100_000);
      expect((await sim.computeStats()).umax).toBeLessThan(5e-5);
    }
  }, 600_000);
});
