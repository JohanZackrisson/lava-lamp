// Blobs (blobs.ts): the wax as separate colours that join only after the film between them drains.
import { describe, expect, it } from 'vitest';
import { DEFAULTS, captureState, crossoverTemperature, parseState, serializeState, type SimParams } from '../../src/sim';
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
    const sim = await make({ ...collide, surfactant: 0, filmDrainage: 0.5 });   // pressed by about half a pascal
    const v0 = (await volumes(sim))[0];
    while (sim.time < 8 && !sim.blobs.counts.contacts) await run(sim, 0.1);   // they meet at about 4 s
    const c = sim.blobs.counts;
    expect(c).toMatchObject({ blobs: 2, merges: 0, contacts: 1 });
    let v = await volumes(sim);
    expect(v.filter(x => x > 1).length).toBe(2);                  // in two colours by now
    for (const x of v.filter(x => x > 1)) expect(Math.abs(x - v0 / 2) / v0).toBeLessThan(1e-4);
    const met = sim.time;
    await run(sim, 0.4);
    expect(sim.blobs.counts.merges).toBe(0);
    while (sim.time < met + 2 && !sim.blobs.counts.merges) await run(sim, 0.1);   // joined after about 0.8 s of contact
    await run(sim, 0.2);                                          // a piece pinched off as the film opened may follow a round later
    expect(sim.blobs.counts.merges).toBeGreaterThan(0);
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

  it.skipIf(!available)('merges a small blob with a large one while it slides along it', async () => {
    const p = { ...DEFAULTS, L: 0.05, H: 0.075, nx: 64, init: 'drop', dropR: 0.005, lampPower: 0, hCap: 0, hWall: 0, hFan: 0, Tsolid: 35, Tliquid: 42 } as SimParams;
    p.Tinit = crossoverTemperature(p);
    const sim = await make(p), { nx, ny, h } = sim, n = nx * ny;
    const F = new Float32Array(n), T = new Float32Array(n).fill(p.Tinit), D = new Float32Array(n);
    // [x, y, radius (mm from the middle), warmer than the liquid (°C)]: the small one rises past the large one
    for (const [x, y, R, dT] of [[0, 4, 12, 0], [6, -17, 4, 3]]) for (let q = 0; q < n; q++) {
      let s = 0;
      for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) {
        const i = q % nx + (a + 0.5) / 8 - nx / 2, j = Math.floor(q / nx) + (b + 0.5) / 8 - ny / 2;
        if (Math.hypot(i * h * 1e3 - x, j * h * 1e3 - y) < R) s++;
      }
      if (s) { F[q] = s / 64; T[q] = p.Tinit + F[q] * dT; D[q] = s < 64 ? dT : 0; }
    }
    sim.loadState({ params: sim.p, time: 0, steps: 0, fields: { F, T, D, U: new Float32Array((nx + 1) * ny), V: new Float32Array(nx * (ny + 1)), P: new Float32Array(n) } });
    await sim.labelBlobs(sim.p.blobEvery);
    expect(sim.blobs.counts.blobs).toBe(2);
    await run(sim, 1.5);
    // a snapshot taken now keeps the half-drained film
    const copy = await make({ ...DEFAULTS });
    copy.loadState(parseState(serializeState(await captureState(sim))));
    expect(Math.max(...sim.blobs.film.filter((_, i) => i % 2 === 1))).toBeGreaterThan(0.3);
    expect(copy.blobs.film.filter((_, i) => i % 2 === 1)).toEqual(sim.blobs.film.filter((_, i) => i % 2 === 1));
    while (sim.time < 3 && !sim.blobs.counts.merges) await run(sim, 0.1);
    // a film that drained at the same rate whatever the size would need over 5 s; the blobs part after 2
    expect(sim.blobs.counts).toMatchObject({ blobs: 1, merges: 1, bounces: 0 });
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
