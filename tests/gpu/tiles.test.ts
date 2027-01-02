// On a graphics card the WebGPU engine smooths and finds the small bodies in workgroup tiles; on the
// software adapter these tests run on, a round per dispatch over the whole grid. Both must give the
// same fields: the bodies exactly, the rest to rounding.
import { expect, it } from 'vitest';
import { DEFAULTS, WebGPUSim, type SimParams } from '../../src/sim';
import { engines, field, maxAbs, maxDiff } from './engines';

const cases: [string, Partial<SimParams>][] = [
  ['two small drops', { L: 0.05, H: 0.05, nx: 64, init: 'collide', dropR: 0.0035, Tinit: 50.4, collideDT: 2 }],
  ['a wavy pool, on a grid that does not divide into whole tiles', { L: 0.05, H: 0.075, nx: 80, initLevel: 0.1, initWaveAmp: 0.002, initWaveMode: 3, Tinit: 56 }],
];

it.skipIf(!engines[1].available).each(cases)('tiles give the same fields as the whole grid: %s', async (_, opts) => {
  const sims = await Promise.all([true, false].map(tiled => WebGPUSim.create({ ...DEFAULTS, ...opts }, null, tiled)));
  for (const s of sims) for (let k = 0; k < 20; k++) s.step(5e-4);
  const bodies = (await Promise.all(sims.map(s => s['readBuffer'](s.R[1])))).map(b => b.slice(0, 4 * sims[0].nx * sims[0].ny));
  expect(maxDiff(bodies[0], bodies[1])).toBe(0);
  for (const name of ['F', 'U', 'V', 'P'] as const) {
    const [a, b] = await Promise.all(sims.map(s => field(s, name)));
    expect(maxAbs(b), name).toBeGreaterThan(0);
    expect(maxDiff(a, b) / maxAbs(b), name).toBeLessThan(1e-4);
  }
});
