// Blobs that bounce before they merge.
//
// The wax is carried as up to BLOB_COLOURS separate volume fractions ("colours"), each moved by the
// same PLIC sweeps and each with its own surface tension; the wax fraction the rest of the solver
// sees is their sum. Two blobs of different colours keep their own interfaces where they touch,
// so they press together and roll off each other instead of joining at once. A single field
// joins any two touching wax regions within a step.
//
// This file is the bookkeeping, done on the CPU every blobEvery seconds of simulated time on a
// copy of the colour fields (BlobTracker.update):
//   - each colour is split into connected pieces (blobs);
//   - a blob that shares its colour with another one nearby (it has just pinched off, or is
//     coming back towards a blob of its colour) gets a colour no blob near it has, so it cannot
//     join that one on contact; when every colour is taken nearby it keeps its own (a "forced"
//     merge may follow, and is counted);
//   - blobs of different colours that touch start a contact timer. Once the contact has lasted
//     the film drainage time (mergeTime: the set time, longer where the liquid film is viscous,
//     the tension weak, or the wax skin at the contact cold and stiff), the smaller blob takes the
//     colour of the larger one and they join. A contact that ends first counts as a bounce.

import { viscosityAt, sigmaAt, type SimParams } from './physics';

export const BLOB_COLOURS = 4;

/** A cell belongs to a blob of a colour where that colour's fraction is above this. */
const MEMBER = 0.01;
/** Pieces smaller than this (cells of wax) are left alone: specks, not blobs. */
const MIN_BLOB = 1;
/**
 * Blobs smaller than this (cells of wax, a circle about 6 cells across) join on contact: the film
 * under a small drop drains in a fraction of the time (it is thinner and shorter), and the grid
 * cannot hold a film around a body this small anyway. They also keep the colour they pinched off
 * with, so a fragment rejoins its parent when they touch again.
 */
export const TINY_BLOB = 30;

/** The liquid film between two touching colours: contact time so far and the time it needs to drain
 *  (s), and the temperature there (°C). They join when time reaches needs. */
export interface Film { colours: [number, number]; time: number; needs: number; T: number }

export interface BlobCounts {
  /** blobs now (pieces of at least MIN_BLOB cells) */
  blobs: number;
  /** contacts that ended without merging (having lasted two rounds or more), contacts that merged,
   *  and blobs now next to one of their own colour with no colour free to keep them apart (they
   *  join on contact) */
  bounces: number; merges: number; forced: number;
  /** contacts under way now, and the longest one's time so far against its merge time (s) */
  contacts: number; longest: number; longestNeeds: number;
  /** pockets of liquid inside the wax filled, and specks of wax taken out, so far (inclusions.ts) */
  bubbles: number; specks: number;
}

/**
 * How long two blobs must stay in contact before they join (s): the set film drainage time
 * p.filmDrainage, scaled by
 *   - the liquid film's viscosity at the contact temperature (a thicker film drains slower),
 *   - the tension (weaker tension squeezes the film less hard),
 *   - the skin: the wax at the contact must flow to join. Its viscosity at that temperature
 *     against the molten value, and divided by its molten fraction (at least 0.05), so a blob
 *     whose surface has set bounces for 20 times longer or more,
 *   - surfactant: (1 + 9·p.surfactant)², 1 for clean surfaces and 100 for strongly stabilised ones.
 *     Surfactant on the surface resists being swept out of the film (a Marangoni stress), which
 *     holds the film up; this factor stands in for a surfactant field on the interface.
 */
export function mergeTime(p: SimParams, T: number): number {
  const fl = Math.min(1, Math.max(0, (T - p.Tsolid) / (p.Tliquid - p.Tsolid)));
  const film = viscosityAt(p, 2, T) / viscosityAt(p, 2, p.Tmu);
  const tension = sigmaAt(p, p.Tmu) / Math.max(sigmaAt(p, T), 1e-12);
  const skin = viscosityAt(p, 1, T) / viscosityAt(p, 1, p.Tmu) / Math.max(fl, 0.05);
  return p.filmDrainage * film * tension * skin * (1 + 9 * (p.surfactant ?? 0)) ** 2;
}

interface Blob { colour: number; cells: number[]; volume: number }

export class BlobTracker {
  counts: BlobCounts = { blobs: 0, bounces: 0, merges: 0, forced: 0, contacts: 0, longest: 0, longestNeeds: 0, bubbles: 0, specks: 0 };
  /** colours that hold any wax (the solver skips the others) */
  active: boolean[] = [true, false, false, false];
  /** films draining now, and the number of blobs of each colour, as of the last round */
  films: Film[] = [];
  perColour: number[] = Array(BLOB_COLOURS).fill(0);
  /** contact time so far (s) for each pair of touching colours, "k,j" with k < j */
  private timers = new Map<string, number>();

  constructor(readonly nx: number, readonly ny: number) {}

  /**
   * One round of bookkeeping on the colour fields C (changed in place). elapsed: simulated time
   * since the last round (s); reach: how far (cells) a blob may move before the next round.
   * Returns whether any colour changed (the fields must then go back to the GPU).
   */
  update(C: Float32Array[], T: Float32Array, p: SimParams, elapsed: number, reach: number): boolean {
    let changed = false;
    let blobs = this.label(C);
    // contacts, their timers, and merges
    const touching = this.contacts(blobs, T);
    let longest = 0, longestNeeds = 0;
    this.films = [];
    for (const [key, c] of touching) {
      // a tiny blob joins at once
      const rest: [number, number][] = [];
      for (const [a, b] of c.pairs) {
        if (Math.min(blobs[a].volume, blobs[b].volume) >= TINY_BLOB) { rest.push([a, b]); continue; }
        const [big, small] = blobs[a].volume >= blobs[b].volume ? [blobs[a], blobs[b]] : [blobs[b], blobs[a]];
        if (small.colour !== big.colour) { this.recolour(C, small, big.colour); changed = true; this.counts.merges++; }
      }
      if (!rest.length) { touching.delete(key); this.timers.delete(key); continue; }
      c.pairs = rest;
      const t = (this.timers.get(key) ?? 0) + elapsed, needs = mergeTime(p, c.T / c.n);
      if (t >= needs * (1 - 1e-6)) {
        for (const [a, b] of c.pairs) {
          const [big, small] = blobs[a].volume >= blobs[b].volume ? [blobs[a], blobs[b]] : [blobs[b], blobs[a]];
          if (small.colour !== big.colour) { this.recolour(C, small, big.colour); changed = true; }
        }
        this.counts.merges++;
        this.timers.delete(key);
      } else {
        this.timers.set(key, t);
        this.films.push({ colours: key.split(',').map(Number) as [number, number], time: t, needs, T: c.T / c.n });
        if (t / needs > longest / Math.max(longestNeeds, 1e-12)) { longest = t; longestNeeds = needs; }
      }
    }
    for (const [key, t] of [...this.timers]) if (!touching.has(key)) {
      this.timers.delete(key);
      if (t > elapsed * 1.5) this.counts.bounces++;   // not a touch seen in a single round
    }
    if (changed) blobs = this.label(C);

    // a blob near another of its colour takes a colour no blob near it has
    const R = Math.max(3, Math.ceil(reach) + 2);
    const big = blobs.filter(b => b.volume >= MIN_BLOB).sort((a, b) => b.volume - a.volume);
    const kept: Blob[] = [];
    this.counts.forced = 0;
    for (const X of big) {
      const near = X.volume < TINY_BLOB ? [] : this.near(X, kept, R);
      if (near.some(b => b.colour === X.colour)) {
        const taken = new Set(near.map(b => b.colour));
        const used = new Set(kept.map(b => b.colour));
        const free = [...Array(BLOB_COLOURS).keys()].filter(c => !taken.has(c)).sort((a, b) => Number(used.has(a)) - Number(used.has(b)));
        if (free.length) { this.recolour(C, X, free[0]); changed = true; }
        else this.counts.forced++;
      }
      kept.push(X);
    }
    this.counts.blobs = big.length;
    this.perColour = this.active.map((_, k) => big.filter(b => b.colour === k).length);
    this.counts.contacts = touching.size;
    this.counts.longest = longest; this.counts.longestNeeds = longestNeeds;
    for (let k = 0; k < BLOB_COLOURS; k++) this.active[k] = C[k].some(v => v > 0);
    return changed;
  }

  /** How far each film has drained (0 to 1; -1: no contact), by colour pair 01, 02, 03, 12, 13, 23, for drawing. */
  drained(): number[] {
    const out: number[] = [];
    for (let k = 0; k < BLOB_COLOURS; k++) for (let j = k + 1; j < BLOB_COLOURS; j++) {
      const f = this.films.find(({ colours: [a, b] }) => a === k && b === j);
      out.push(f ? Math.min(1, f.time / f.needs) : -1);
    }
    return out;
  }

  /** Connected pieces (8 neighbours) of every colour. */
  private label(C: Float32Array[]): Blob[] {
    const { nx, ny } = this, n = nx * ny, seen = new Uint8Array(n), blobs: Blob[] = [];
    for (let k = 0; k < BLOB_COLOURS; k++) {
      const c = C[k];
      seen.fill(0);
      for (let s = 0; s < n; s++) {
        if (seen[s] || c[s] <= MEMBER) continue;
        const cells: number[] = [], stack = [s];
        seen[s] = 1;
        let volume = 0;
        while (stack.length) {
          const q = stack.pop()!, i = q % nx, j = (q - i) / nx;
          cells.push(q); volume += c[q];
          for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
            const a = i + di, b = j + dj;
            if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
            const r = a + b * nx;
            if (!seen[r] && c[r] > MEMBER) { seen[r] = 1; stack.push(r); }
          }
        }
        blobs.push({ colour: k, cells, volume });
      }
    }
    return blobs;
  }

  /** Pairs of blobs of different colours sharing a cell or a cell face, by colour pair, with the mean temperature there. */
  private contacts(blobs: Blob[], T: Float32Array): Map<string, { n: number; T: number; pairs: [number, number][] }> {
    const { nx, ny } = this, n = nx * ny, owner: Int32Array[] = [];
    for (let k = 0; k < BLOB_COLOURS; k++) owner.push(new Int32Array(n).fill(-1));
    blobs.forEach((b, id) => { if (b.volume >= MIN_BLOB) for (const q of b.cells) owner[b.colour][q] = id; });
    const out = new Map<string, { n: number; T: number; pairs: [number, number][] }>();
    for (let q = 0; q < n; q++) for (let k = 0; k < BLOB_COLOURS; k++) {
      const a = owner[k][q];
      if (a < 0) continue;
      const i = q % nx, j = (q - i) / nx;
      for (let m = k + 1; m < BLOB_COLOURS; m++) {
        let b = owner[m][q];
        if (b < 0 && i > 0) b = owner[m][q - 1];
        if (b < 0 && i < nx - 1) b = owner[m][q + 1];
        if (b < 0 && j > 0) b = owner[m][q - nx];
        if (b < 0 && j < ny - 1) b = owner[m][q + nx];
        if (b < 0) continue;
        const key = k + ',' + m;
        let c = out.get(key);
        if (!c) out.set(key, c = { n: 0, T: 0, pairs: [] });
        c.n++; c.T += T[q];
        if (!c.pairs.some(([x, y]) => x === a && y === b)) c.pairs.push([a, b]);
      }
    }
    return out;
  }

  /** The blobs among others within R cells of X. */
  private near(X: Blob, others: Blob[], R: number): Blob[] {
    if (!others.length) return [];
    const { nx, ny } = this, dist = new Map<number, number>(), queue = [...X.cells];
    for (const q of X.cells) dist.set(q, 0);
    for (let h = 0; h < queue.length; h++) {
      const q = queue[h], d = dist.get(q)!;
      if (d >= R) continue;
      const i = q % nx, j = (q - i) / nx;
      for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
        if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
        const r = a + b * nx;
        if (!dist.has(r)) { dist.set(r, d + 1); queue.push(r); }
      }
    }
    return others.filter(b => b.cells.some(q => dist.has(q)));
  }

  /** Moves blob X to colour c, with the faint cells around it (below MEMBER) that belong to it. */
  private recolour(C: Float32Array[], X: Blob, c: number): void {
    const { nx, ny } = this, from = C[X.colour], to = C[c];
    for (const q of X.cells) {
      const i = q % nx, j = (q - i) / nx;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const a = i + di, b = j + dj;
        if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
        const r = a + b * nx;
        if (r !== q && from[r] > MEMBER) continue;   // another member: moved in its own turn
        if (from[r] > 0) { to[r] += from[r]; from[r] = 0; }
      }
      if (from[q] > 0) { to[q] += from[q]; from[q] = 0; }
    }
    X.colour = c;
  }
}

/** The wax fraction from the colours: their sum, at most 1 unless one colour alone is above 1. */
export function totalWax(C: Float32Array[], n: number): Float32Array<ArrayBuffer> {
  const F = new Float32Array(n);
  for (let q = 0; q < n; q++) {
    const a = C[0][q], b = C[1][q], c = C[2][q], d = C[3][q];
    F[q] = Math.max(Math.max(Math.max(a, b), Math.max(c, d)), Math.min(((a + b) + c) + d, 1));
  }
  return F;
}
