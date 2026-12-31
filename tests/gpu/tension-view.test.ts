// The tension view's field S: σκ on the surface (Pa), the same on both engines, and looking at it
// must not change the run.
import { describe, expect, it } from 'vitest';
import type { Solver } from '../../src/sim';
import { engines, field, maxDiff } from './engines';

/** Mean of σκ over the cells on the surface, weighted as the view draws it. */
async function meanPressure(sim: Solver): Promise<number> {
  const s = (await sim.readField('S')).rgba!;
  let sum = 0, w = 0;
  for (let q = 0; q < sim.nx * sim.ny; q++) { sum += s[4 * q]; w += s[4 * q + 1]; }
  return sum / w;
}

describe.each(engines)('$name', ({ make, available }) => {
  const R = 0.02, sigma = 0.05, drop = { L: 0.1, H: 0.1, nx: 64, g: 0, init: 'drop', dropR: R, sigma } as const;

  it.skipIf(!available)('shows σ/R on a round drop, before the first step and with blobs on or off', async () => {
    for (const filmDrainage of [0, 1]) {
      const sim = await make({ ...drop, filmDrainage });
      expect(await meanPressure(sim) / (sigma / R)).toBeCloseTo(1, 1);
      sim.p.sigma = sigma / 2;   // the slider, while paused
      expect(await meanPressure(sim) / (sigma / R)).toBeCloseTo(0.5, 1);
    }
  });

  it.skipIf(!available)('is negative around a bubble of liquid inside the wax', async () => {
    const sim = await make({ ...drop, filmDrainage: 0 });
    const s = { ...sim.p }, F = Float32Array.from(await field(sim, 'F'), f => 1 - f);
    const zero = (n: number) => new Float32Array(n), n = sim.nx, m = sim.ny;
    sim.loadState({ params: s, time: 0, steps: 0, fields: { F, T: zero(n * m).fill(20), U: zero((n + 1) * m), V: zero(n * (m + 1)), P: zero(n * m) } });
    expect(await meanPressure(sim) / (sigma / R)).toBeCloseTo(-1, 1);
  });

  it.skipIf(!available)('does not change the run', async () => {
    const opts = { nx: 32, initWaveAmp: 0.002, initWaveMode: 2, filmDrainage: 1 };
    const a = await make(opts), b = await make(opts);
    for (let k = 0; k < 20; k++) { a.step(0.002); b.step(0.002); await b.readField('S'); }
    for (const name of ['F', 'T', 'U', 'V'] as const) expect(maxDiff(await field(a, name), await field(b, name)), name).toBe(0);
  });
});
