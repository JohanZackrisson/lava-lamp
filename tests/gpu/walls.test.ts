// The glass: the liquid keeps a film on it, so wax never stays on a side wall (physics.ts, wallFilm).
import { describe, expect, it } from 'vitest';
import { DEFAULTS, type SimParams } from '../../src/sim';
import { engines, field } from './engines';

/** Wax in the column of cells along the left wall (cells), and the wax's total volume (cells). */
async function wallWax(sim: Awaited<ReturnType<(typeof engines)[number]['make']>>): Promise<[number, number]> {
  const F = await field(sim, 'F');
  let wall = 0, all = 0;
  for (let j = 0; j < sim.ny; j++) { wall += F[j * sim.nx]; for (let i = 0; i < sim.nx; i++) all += F[j * sim.nx + i]; }
  return [wall, all];
}

// a molten wax drop (r = 1 cm) half overlapping the left wall, no gravity, nothing heated or cooled
const atWall: Partial<SimParams> = {
  ...DEFAULTS, L: 0.06, H: 0.06, nx: 64, init: 'drop', dropR: 0.01, dropX: 0, dropY: 0.5,
  g: 0, lampPower: 0, hWall: 0, hCap: 0, hFan: 0, Tinit: 55,
};

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('lifts a drop resting against the glass off it, keeping its volume', async () => {
    const sim = await make(atWall);
    const [wall0, vol0] = await wallWax(sim);
    expect(wall0).toBeGreaterThan(20);                          // about 21 cells of wax on the glass at the start
    sim.advance(3, 20000);
    const [wall, vol] = await wallWax(sim);
    expect(wall).toBeLessThan(0.01);
    expect(Math.abs(vol - vol0) / vol0).toBeLessThan(1e-5);
  });

  it.skipIf(!available)('leaves a drop at the glass where it is without the film', async () => {
    // the film is what does it: without it the half drop stays (its wall contact even grows)
    const sim = await make({ ...atWall, wallFilm: 0 });
    sim.advance(3, 20000);
    expect((await wallWax(sim))[0]).toBeGreaterThan(20);
  });
});
