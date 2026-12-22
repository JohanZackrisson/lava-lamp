// Blobs (blobs.ts): the wax as separate colours that join only after the film between them drains.
import { describe, expect, it } from 'vitest';
import { DEFAULTS, crossoverTemperature, type SimParams } from '../../src/sim';
import type { Solver } from '../../src/sim/types';
import { engines, field, maxAbs, maxDiff } from './engines';

/** Advance T seconds with the blob bookkeeping every blobEvery, as the page does. */
async function run(sim: Solver, T: number): Promise<void> {
  const end = sim.time + T - 1e-9;
  while (sim.time < end) { sim.advance(sim.p.blobEvery, 1_000_000); await sim.labelBlobs(sim.p.blobEvery); }
}
const volumes = async (sim: Solver) => (await sim.readColours()).map(c => c.reduce((s, v) => s + v, 0));

// two drops on the centre line, the lower 5 °C warmer than the liquid and the upper 5 °C cooler
const base = { ...DEFAULTS, L: 0.1, H: 0.15, nx: 64, init: 'collide', dropR: 0.012, lampPower: 0, hCap: 0, hWall: 0, hFan: 0 } as SimParams;
const collide: Partial<SimParams> = { ...base, Tinit: crossoverTemperature(base), collideDT: 5, filmDrainage: 1,
  minBubble: 9 };   // the drop pinched off as they join (3 cells) is taken out, so one blob is left

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('keeps two colliding blobs apart until the film has drained, then joins them', async () => {
    const sim = await make({ ...collide, surfactant: 0 });
    const v0 = (await volumes(sim))[0];
    while (sim.time < 8 && !sim.blobs.counts.contacts) await run(sim, 0.1);   // they meet at about 4 s
    const c = sim.blobs.counts;
    expect(c).toMatchObject({ blobs: 2, merges: 0, contacts: 1 });
    let v = await volumes(sim);
    expect(v.filter(x => x > 1).length).toBe(2);                  // in two colours by now
    for (const x of v.filter(x => x > 1)) expect(Math.abs(x - v0 / 2) / v0).toBeLessThan(1e-4);
    await run(sim, 0.8);
    expect(sim.blobs.counts.merges).toBe(0);
    await run(sim, 0.6);                                          // joined after about 1 s of contact
    expect(sim.blobs.counts.merges).toBe(1);
    expect(sim.blobs.counts.blobs).toBe(1);
    v = await volumes(sim);
    expect(Math.abs(v.reduce((a, b) => a + b, 0) - v0) / v0).toBeLessThan(1e-4);
  }, 300_000);

  it.skipIf(!available)('lets them bounce instead when surfactant stiffens the film', async () => {
    const sim = await make({ ...collide, surfactant: 1 });         // 100 s to drain
    const v0 = await volumes(sim);
    await run(sim, 12);
    expect(sim.blobs.counts.merges).toBe(0);
    expect(sim.blobs.counts.blobs).toBe(2);
    const v = await volumes(sim), F = await field(sim, 'F');
    expect(Math.abs(v.reduce((a, b) => a + b, 0) - v0[0]) / v0[0]).toBeLessThan(1e-4);
    // they press together without overlapping: the wax fraction stays within [0, 1]
    expect(Math.max(...F)).toBeLessThan(1 + 1e-4);
  }, 300_000);

  it.skipIf(!available)('moves a single drop exactly as the single-field solver does', async () => {
    const drop = { ...DEFAULTS, L: 0.06, H: 0.06, nx: 64, init: 'drop', dropR: 0.01, Tinit: 50, TinitWax: 55 } as Partial<SimParams>;
    const one = await make({ ...drop, filmDrainage: 0 }), blobs = await make({ ...drop, filmDrainage: 1 });
    await run(one, 1); await run(blobs, 1);
    for (const name of ['F', 'U', 'V'] as const) {
      const a = await field(one, name), b = await field(blobs, name);
      // the same arithmetic, but the tension is stored between two kernels: float rounding only
      expect(maxDiff(a, b) / maxAbs(a), name).toBeLessThan(name === 'F' ? 5e-5 : 1e-3);
    }
  }, 300_000);
});
