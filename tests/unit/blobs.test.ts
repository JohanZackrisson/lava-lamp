import { describe, expect, it } from 'vitest';
import { BlobTracker, mergeTime, totalWax } from '../../src/sim/blobs';
import { DEFAULTS, referenceDensity } from '../../src/sim/physics';

const nx = 40, ny = 40, n = nx * ny;
const fields = () => [0, 1, 2, 3].map(() => new Float32Array(n));
/** a disc of wax of colour k, radius r cells, centred at (cx, cy) cells */
function disc(C: Float32Array[], k: number, cx: number, cy: number, r: number): void {
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let s = 0;
    for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) if ((i + (a + 0.5) / 8 - cx) ** 2 + (j + (b + 0.5) / 8 - cy) ** 2 < r * r) s++;
    C[k][i + j * nx] += s / 64;
  }
}
const colourOf = (C: Float32Array[], i: number, j: number) => C.findIndex(c => c[i + j * nx] > 0.5);
const sum = (a: Float32Array) => a.reduce((s, v) => s + v, 0);
const warm = new Float32Array(n).fill(DEFAULTS.Tmu);

describe('blob bookkeeping', () => {
  it('gives a piece that has just pinched off a colour of its own, and leaves far pieces alone', () => {
    const C = fields();
    disc(C, 0, 10, 10, 5); disc(C, 0, 21, 10, 5);   // 1 cell apart
    disc(C, 0, 10, 32, 4);                           // far from both
    const before = totalWax(C, n), t = new BlobTracker(nx, ny);
    expect(t.update(C, warm, DEFAULTS, 0.1, 1)).toBe(true);
    expect(colourOf(C, 10, 10)).toBe(0);
    expect(colourOf(C, 21, 10)).not.toBe(0);
    expect(colourOf(C, 10, 32)).toBe(0);
    expect(t.counts.blobs).toBe(3);
    // the wax is where it was: only its colour changed
    const after = totalWax(C, n);
    for (let q = 0; q < n; q++) expect(after[q]).toBeCloseTo(before[q], 6);
    expect(t.active).toEqual([true, true, false, false]);
  });

  it('joins two touching blobs once the film has drained, and counts a contact that ends as a bounce', () => {
    const p = { ...DEFAULTS, filmDrainage: 1, surfactant: 0 };
    const C = fields();
    disc(C, 0, 12, 20, 6); disc(C, 1, 24, 20, 6);   // touching
    const v0 = sum(C[0]) + sum(C[1]), t = new BlobTracker(nx, ny);
    for (let k = 0; k < 9; k++) t.update(C, warm, p, 0.1, 1);
    expect(t.counts.merges).toBe(0);
    expect(t.counts.contacts).toBe(1);
    expect(t.counts.longest).toBeCloseTo(0.9, 6);
    // what the blob view shows
    expect(t.films).toHaveLength(1);
    expect(t.films[0].colours).toEqual([0, 1]);
    expect(t.perColour).toEqual([1, 1, 0, 0]);
    t.update(C, warm, p, 0.1, 1);                     // 1 s of contact: it breaks, and opens within a round or two
    expect(t.openings).toHaveLength(1);
    expect(t.counts.merges).toBe(0);
    for (let k = 0; k < 2; k++) t.update(C, warm, p, 0.1, 1);
    expect(t.counts).toMatchObject({ merges: 1, bounces: 0 });
    expect(t.films).toHaveLength(0);
    expect(t.perColour.reduce((a, b) => a + b)).toBe(1);
    expect(colourOf(C, 12, 20)).toBe(colourOf(C, 24, 20));
    expect(sum(C[0]) + sum(C[1])).toBeCloseTo(v0, 3);

    const D = fields();
    disc(D, 0, 12, 20, 6); disc(D, 1, 24, 20, 6);
    const u = new BlobTracker(nx, ny);
    for (let k = 0; k < 5; k++) u.update(D, warm, p, 0.1, 1);
    D[1].fill(0); disc(D, 1, 30, 20, 6);              // moved apart
    u.update(D, warm, p, 0.1, 1);
    expect(u.counts).toMatchObject({ bounces: 1, merges: 0, contacts: 0 });
  });

  it('drains the film fastest where the blobs are closest and warmest, and opens it from there', () => {
    const p = { ...DEFAULTS, filmDrainage: 1, surfactant: 0, filmOpening: 0.2 };
    // two slabs with a flat film between rows 19 and 20, warmer to the right
    const slabs = () => {
      const C = fields();
      for (let j = 6; j < 34; j++) for (let i = 4; i < 36; i++) C[j < 20 ? 0 : 1][i + j * nx] = j === 19 || j === 20 ? 0.9 : 1;
      return C;
    };
    const C = slabs(), T = new Float32Array(n).map((_, q) => 50 + 0.2 * (q % nx)), t = new BlobTracker(nx, ny);
    const drained = (i: number) => t.film[2 * (i + 19 * nx) + 1], arrival = (i: number) => t.film[2 * (i + 19 * nx)];
    const volumes = [sum(C[0]), sum(C[1])];
    for (let k = 0; k < 5; k++) t.update(C, T, p, 0.1, 1);
    expect(drained(30)).toBeGreaterThan(drained(10));
    expect(drained(10)).toBeGreaterThan(0);
    expect(drained(2)).toBe(-1);                       // no film beyond the slabs
    while (!t.openings.length) t.update(C, T, p, 0.1, 1);
    expect(t.openings[0].x).toBeGreaterThan(25);
    expect(arrival(10)).toBeGreaterThan(arrival(20));   // it comes from the right
    expect(arrival(20)).toBeGreaterThan(0);
    t.update(C, T, p, 0.1, 1);
    // the opened part is full of wax, the rest of the film is as it was, and each slab keeps its volume
    const F = totalWax(C, n);
    expect(F[t.openings[0].x + t.openings[0].y * nx]).toBeCloseTo(1, 6);
    expect(F[8 + 19 * nx]).toBeCloseTo(0.9, 6);
    expect(sum(C[0])).toBeCloseTo(volumes[0], 2);
    expect(sum(C[1])).toBeCloseTo(volumes[1], 2);
    expect(t.counts.merges).toBe(0);
    for (let k = 0; k < 100 && !t.counts.merges; k++) t.update(C, T, p, 0.1, 1);
    expect(t.counts).toMatchObject({ merges: 1, blobs: 1 });

    const D = slabs(), u = new BlobTracker(nx, ny);     // filmOpening 0: all at once
    for (let k = 0; k < 9; k++) u.update(D, warm, { ...p, filmOpening: 0 }, 0.1, 1);
    expect(u.counts.merges).toBe(0);
    u.update(D, warm, { ...p, filmOpening: 0 }, 0.1, 1);
    expect(u.counts.merges).toBe(1);
  });

  it('lets the film refill gradually once the blobs part', () => {
    const p = { ...DEFAULTS, filmDrainage: 1, surfactant: 0 }, touching = () => { const C = fields(); disc(C, 0, 12, 20, 6); disc(C, 1, 24, 20, 6); return C; };
    const most = (t: BlobTracker) => Math.max(...t.film.filter((_, i) => i % 2 === 1)), t = new BlobTracker(nx, ny);
    for (let k = 0; k < 6; k++) t.update(touching(), warm, p, 0.1, 1);
    expect(most(t)).toBeCloseTo(0.6, 5);
    const apart = fields(); disc(apart, 0, 11, 20, 6); disc(apart, 1, 25.5, 20, 6);   // 2.5 cells apart: liquid gets in slowly
    t.update(apart, warm, p, 0.1, 1);
    expect(t.counts.bounces).toBe(1);
    expect(most(t)).toBeCloseTo(0.6 * Math.exp(-0.1), 5);
    t.update(touching(), warm, p, 0.1, 1);              // back again soon: not a fresh film
    expect(most(t)).toBeCloseTo(0.6 * Math.exp(-0.1) + 0.1, 1);
    const before = most(t), far = fields(); disc(far, 0, 9, 20, 6); disc(far, 1, 30, 20, 6);   // 9 cells: fast
    t.update(far, warm, p, 0.1, 1);
    expect(most(t)).toBeCloseTo(before * Math.exp(-0.5), 5);
    for (let k = 0; k < 50; k++) t.update(far, warm, p, 0.1, 1);
    expect(most(t)).toBe(-1);
    expect(t.filmLive).toBe(false);
  });

  it('drains a film faster when pressed harder and where it is narrow, refills it when pulled, and tears it when nearly drained', () => {
    const clean = { ...DEFAULTS, filmDrainage: 1, surfactant: 0 }, p = { ...clean, filmDrainage: 5 }, h = 1e-3;
    const weight = (p.rho2 * (1 - p.beta2 * (p.Tmu - p.Tref)) - referenceDensity(p)) * p.g * h;   // the solver's pressure leaves out the rest
    const flow = (film: number) => {   // still liquid, with this pressure (Pa) in the middle columns, where the blobs meet
      const P = new Float32Array(n);
      for (let q = 0; q < n; q++) P[q] = (q % nx >= 16 && q % nx <= 19 ? film : 0) - weight * Math.floor(q / nx);
      return { U: new Float32Array((nx + 1) * ny), V: new Float32Array(nx * (ny + 1)), P, h };
    };
    const most = (t: BlobTracker) => Math.max(...t.film.filter((_, i) => i % 2 === 1));
    const pair = (r: number) => { const C = fields(); disc(C, 0, 18 - r, 20, r); disc(C, 1, 18 + r, 20, r); return C; };
    const after = (pa: number, r = 6) => { const t = new BlobTracker(nx, ny); t.update(pair(r), warm, p, 0.1, 1, flow(pa)); t.update(pair(r), warm, p, 0.1, 1, flow(pa)); return t; };
    expect(most(after(1)) / most(after(0.5))).toBeCloseTo(2, 1);
    expect(most(after(0.5, 4))).toBeGreaterThan(most(after(0.5, 14)));
    // blobs that only rest against each other: half the rate at the reference pressure, however light
    const rest = 2 * 0.5 * 0.1 / mergeTime(p, p.Tmu);
    for (const pa of [0.01, 0, -0.05]) expect(most(after(pa))).toBeCloseTo(rest, 6);
    const t = after(1), pressed = most(t);
    t.update(pair(6), warm, p, 0.1, 1, flow(-0.3));
    expect(most(t)).toBeGreaterThan(0);
    expect(most(t)).toBeLessThan(pressed);
    // at 90%: a pull breaks it, light pressing does not yet
    for (const [pa, openings] of [[-1e-3, 1], [1e-3, 0]] as const) {
      const u = new BlobTracker(nx, ny);
      for (let k = 0; k < 9; k++) u.update(pair(6), warm, clean, 0.1, 1);
      u.update(pair(6), warm, clean, 0.1, 1, flow(pa));
      expect(u.openings).toHaveLength(openings);
    }
  });

  it('carries on with a half-drained film after a snapshot', () => {
    const p = { ...DEFAULTS, filmDrainage: 1, surfactant: 0 }, t = new BlobTracker(nx, ny), u = new BlobTracker(nx, ny);
    const pair = () => { const C = fields(); disc(C, 0, 12, 20, 6); disc(C, 1, 24, 20, 6); return C; };
    expect(t.savedFilm()).toBeUndefined();
    for (let k = 0; k < 5; k++) t.update(pair(), warm, p, 0.1, 1);
    u.restoreFilm(t.savedFilm()!);
    expect(u.filmLive).toBe(true);
    for (const b of [t, u]) b.update(pair(), warm, p, 0.1, 1);
    expect([...u.film]).toEqual([...t.film]);
  });

  it('joins a tiny blob on contact, and lets a tiny piece keep its colour next to its parent', () => {
    const p = { ...DEFAULTS, filmDrainage: 1, surfactant: 1 };   // 100 s to drain for blobs of any size above TINY_BLOB
    const C = fields();
    disc(C, 0, 14, 20, 7); disc(C, 1, 23.5, 20, 2.5);  // 19.6 cells, touching
    const v0 = sum(C[0]) + sum(C[1]), t = new BlobTracker(nx, ny);
    t.update(C, warm, p, 0.1, 1);
    expect(t.counts.merges).toBe(1);
    expect(colourOf(C, 23, 20)).toBe(colourOf(C, 14, 20));
    expect(sum(C[0]) + sum(C[1])).toBeCloseTo(v0, 3);
    const D = fields();
    disc(D, 0, 14, 20, 7); disc(D, 0, 25, 20, 2.5);     // just pinched off, 1 cell apart
    const u = new BlobTracker(nx, ny);
    u.update(D, warm, p, 0.1, 1);
    expect(colourOf(D, 25, 20)).toBe(0);
  });

  it('takes longer to join cold, skinned blobs', () => {
    const p = { ...DEFAULTS, filmDrainage: 1, surfactant: 0 };
    expect(mergeTime(p, p.Tmu)).toBeCloseTo(1, 12);
    expect(mergeTime({ ...p, filmDrainage: 0 }, p.Tmu)).toBe(0);
    const half = (p.Tsolid + p.Tliquid) / 2;
    expect(mergeTime(p, half)).toBeGreaterThan(2);               // half set: at least twice as long
    expect(mergeTime(p, p.Tsolid - 5)).toBeGreaterThan(20);      // a set skin: 20 times or more
    expect(mergeTime(p, 60)).toBeLessThan(1);                    // hotter: thinner film
    expect(mergeTime({ ...p, surfactant: 0.5 }, p.Tmu)).toBeCloseTo(30.25, 9);
    expect(mergeTime({ ...p, surfactant: 1 }, p.Tmu)).toBeCloseTo(100, 9);
  });

  it('adds the colours up to the wax fraction', () => {
    const C = fields();
    C[0].set([0.3, 1.0000002, 0.6, 0]); C[1].set([0, 0, 0.6, 0.2]);
    const F = totalWax(C, 4);
    expect([...F]).toEqual([Math.fround(0.3), Math.fround(1.0000002), 1, Math.fround(0.2)]);
  });
});
