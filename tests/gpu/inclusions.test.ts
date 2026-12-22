// Sub-grid inclusions (inclusions.ts): a pocket of liquid a couple of cells across inside a pool
// at rest is filled with wax at the next round of the bookkeeping, the volume kept, and the pool
// stays at rest; left in place, the pocket stirs the pool. A pocket just above the size is kept,
// and stays still with the small-body curvature (SMALL_BODY, SMALL_FIT).
import { describe, expect, it } from 'vitest';
import { DEFAULTS, captureState, crossoverTemperature, type SimParams } from '../../src/sim';
import { engines, field } from './engines';

const pool: Partial<SimParams> = { L: 0.1, H: 0.1, nx: 32, wallFilm: 0, minBubble: 9 };
const sum = (a: Float32Array) => a.reduce((s, v) => s + v, 0);

/** The pool with a two-cell pocket of liquid in the middle of the wax. */
async function withPocket(sim: Awaited<ReturnType<(typeof engines)[number]['make']>>): Promise<number[]> {
  const s = await captureState(sim), n = sim.nx * sim.ny, j = Math.floor(sim.ny / 4), i = sim.nx / 2;
  const cells = [i + j * sim.nx, i + 1 + j * sim.nx];
  for (const q of cells) { s.fields.F[q] = 0; if (s.fields.C) s.fields.C[q] = 0; }
  expect(s.fields.F.subarray(0, n).filter(v => v > 0.99).length).toBeGreaterThan(n / 3);
  sim.loadState(s);
  return cells;
}

describe.each(engines)('$name', ({ make, available }) => {
  for (const filmDrainage of [0, 1]) {
    it.skipIf(!available)(`fills a two-cell pocket in a resting pool, keeping the volume and the rest (blobs ${filmDrainage ? 'on' : 'off'})`, async () => {
      const sim = await make({ ...pool, filmDrainage });
      const cells = await withPocket(sim);
      const v0 = sum(await field(sim, 'F'));
      const counts = await sim.labelBlobs(sim.p.blobEvery);
      expect(counts.bubbles).toBe(1);
      const F = await field(sim, 'F');
      for (const q of cells) expect(F[q]).toBe(1);
      expect(Math.abs(sum(F) - v0) / v0).toBeLessThan(1e-6);
      if (sim.blobsOn) expect(Math.abs(sum((await sim.readColours())[0]) - v0) / v0).toBeLessThan(1e-6);
      for (let k = 0; k < 200; k++) sim.step(0.005);
      expect((await sim.computeStats()).umax).toBeLessThan(2e-6);      // as the rest test: float rounding
      expect(Math.abs(sum(await field(sim, 'F')) - v0) / v0).toBeLessThan(1e-5);
    });
  }

  it.skipIf(!available)('keeps a pocket just above the size still, with the fitted curvature', async () => {
    // a pocket of radius 2 cells (12.6 cells of volume) in a pool of equal density: no buoyancy, only tension
    const sim = await make({ ...pool, nx: 48, rho2: 998, initLevel: 0.8, filmDrainage: 0 });
    const s = await captureState(sim), nx = sim.nx, cx = 24.3, cy = 16.7, R = 2;
    for (let j = 0; j < sim.ny; j++) for (let i = 0; i < nx; i++) {
      let c = 0;
      for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) if ((i + (a + 0.5) / 8 - cx) ** 2 + (j + (b + 0.5) / 8 - cy) ** 2 < R * R) c++;
      s.fields.F[i + j * nx] -= c / 64;
    }
    sim.loadState(s);
    const v0 = sum(await field(sim, 'F'));
    expect((await sim.labelBlobs(sim.p.blobEvery)).bubbles).toBe(0);     // kept
    // The fitted curvature (SMALL_FIT) settles the pocket into its own round shape within about two
    // seconds, then leaves a steady circulation of under 1e-5 m/s (0.01 mm/s) around it: the price of
    // a curvature that can pull a deformed body back to round. (The circle of the same area held it
    // to float rounding, 2e-6, but let rising drops flatten into sheets.)
    for (let k = 0; k < 600; k++) sim.step(0.005);
    expect((await sim.computeStats()).umax).toBeLessThan(2e-5);
    expect(Math.abs(sum(await field(sim, 'F')) - v0) / v0).toBeLessThan(1e-5);
  });

  it.skipIf(!available)('keeps a 3 mm water bubble inside a wax drop still, with the lamp\'s liquids', async () => {
    // a wax drop of radius 1.5 cm, at the crossover temperature (no buoyancy), heat off
    const lamp = { ...DEFAULTS, L: 0.05, H: 0.05, nx: 64, init: 'drop', dropR: 0.015, lampPower: 0, hCap: 0, hWall: 0, hFan: 0 } as SimParams;
    const sim = await make({ ...lamp, Tinit: crossoverTemperature(lamp), TinitSlope: 0 });
    const s = await captureState(sim), nx = sim.nx, R = 0.003 / sim.h, cx = nx / 2 + 0.3, cy = sim.ny / 2 - 0.3;
    for (let j = 0; j < sim.ny; j++) for (let i = 0; i < nx; i++) {
      let c = 0;
      for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) if ((i + (a + 0.5) / 8 - cx) ** 2 + (j + (b + 0.5) / 8 - cy) ** 2 < R * R) c++;
      const q = i + j * nx;
      s.fields.F[q] -= c / 64;
      if (s.fields.C) s.fields.C[q] -= c / 64;
    }
    sim.loadState(s);
    for (let k = 0; k < 20; k++) { sim.advance(0.1, 100_000); await sim.labelBlobs(0.1); }
    // the drop itself, nearly filling this small box, keeps a slow flow of about 0.03 mm/s; the
    // bubble must add no more (rising in a lamp, it stirred at up to 2 mm/s before SMALL_BODY 10).
    // With the fitted curvature (SMALL_FIT) the bubble first settles into its own round shape, a
    // tenth of a cell off where it was drawn, at up to 0.4 mm/s in the first half second; in the
    // viscous wax that has died down to 0.03 mm/s by 2 s (1e-4 m/s at 1 s) and keeps falling.
    
    expect((await sim.computeStats()).umax).toBeLessThan(5e-5);
  });

  it.skipIf(!available)('without the removal, the same pocket stirs the pool', async () => {
    const sim = await make({ ...pool, filmDrainage: 0, minBubble: 0 });
    await withPocket(sim);
    expect((await sim.labelBlobs(sim.p.blobEvery)).bubbles).toBe(0);
    for (let k = 0; k < 200; k++) sim.step(0.005);
    expect((await sim.computeStats()).umax).toBeGreaterThan(1e-4);
  });
});
