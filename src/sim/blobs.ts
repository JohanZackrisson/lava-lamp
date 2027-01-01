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
//   - where blobs of different colours touch, a film of liquid is between them. Each cell of it keeps
//     how far it has drained (0 fresh, 1 drained through). It drains fastest where the blobs are
//     closest and the wax is warm, in proportion to how hard they are pressed together, and by
//     1/width² of the contact. A pull (the film's pressure below that around it) refills it at the
//     same rate, and tears it if it is nearly drained. It moves with the flow, resists being pulled
//     apart (filmStress in the solvers), and once the blobs part refills as fast as the gap lets
//     liquid in;
//   - where a film first drains through (after about mergeTime at its thinnest spot) it breaks, and
//     the opening spreads along it from there, at openingSpeed. The liquid left in it, far more than
//     in a real film that thin, is moved outside as the opening passes (squeeze). In the opened part the solver takes
//     the surface tension from the wax as a whole, so the two blobs are one body there and the
//     film's edge pulls back, pushing the liquid out ahead of it; the rest of the film still
//     holds. Once all of it has opened the smaller blob takes the colour of the larger one.
//     A contact that ends first counts as a bounce.

import { spread } from './inclusions';
import { viscosityAt, sigmaAt, referenceDensity, type SimParams } from './physics';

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

/** Times (s) in which a film refills to 1/e of what had drained once its blobs have parted: with their
 *  surfaces still within 2 cells of each other, and further apart. */
export const FILM_RECOVERY = 1, FILM_LOST = 0.2;
/** The contact that mergeTime is for: pressed by this much (Pa, the pressure inside a blob of 1 cm
 *  radius at 10 mN/m) over this width (m). */
const PRESS_REF = 1, WIDTH_REF = 0.01;
/** Limits on how much a contact's width may slow or speed up its drainage. */
const WIDTH_SLOWEST = 1, WIDTH_FASTEST = 8;
/** A film drained this far breaks when its blobs are pulled apart: the suction draws their surfaces together. */
const PULL_BREAK = 0.8;
/** Cells either side of a contact that count as its film when it opens. */
const FILM_REACH = 3;
/** Arrival time of an opening that is not coming. */
const NEVER = 1e9;

/** The liquid film between two touching blobs: at its most drained spot the contact time so far (as
 *  if drained at the present rate) and the time it needs (s), and the temperature (°C); how far
 *  its least drained spot has come (0 to 1); and the fraction of it that has opened. For drawing it:
 *  how far it has drained at even steps along it, from its left end (0 to 1, 2: opened, −1: no film
 *  there), its length (m), its middle (cells) and its direction (rad, pointing right). */
export interface Film {
  colours: [number, number]; time: number; needs: number; T: number; least: number; opened: number;
  profile: number[]; length: number; x: number; y: number; angle: number;
}

/** The flow at the end of a round, for the films: face velocities (m/s), pressure (Pa) and cell size (m). */
export interface Flow { U: Float32Array; V: Float32Array; P: Float32Array; h: number }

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
 * p.filmDrainage, for a contact PRESS_REF and WIDTH_REF (drain takes the real ones), scaled by
 *   - the liquid film's viscosity at the contact temperature (a thicker film drains slower),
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
  const skin = viscosityAt(p, 1, T) / viscosityAt(p, 1, p.Tmu) / Math.max(fl, 0.05);
  return p.filmDrainage * film * skin * (1 + 9 * (p.surfactant ?? 0)) ** 2;
}

/**
 * How fast an opening spreads along a film (m/s): the Taylor–Culick speed sqrt(2σ/(ρ·d)), at which
 * tension pulls back the edge of a film of thickness d, times p.filmOpening. d is the film the grid
 * holds, about 1.5 cells; a real one is far thinner and opens faster.
 */
export function openingSpeed(p: SimParams, T: number, h: number): number {
  return (p.filmOpening ?? 1) * Math.sqrt(2 * sigmaAt(p, T) / (p.rho2 * 1.5 * h));
}

interface Blob { colour: number; cells: number[]; volume: number }
/** press: the pressure in the film over the liquid around it (Pa; negative: the blobs are pulling apart) */
interface Contact { a: number; b: number; cells: Set<number>; press: number }
/** A film that broke at (x, y) (cells) at time t, opening at speed v (cells/s). */
interface Opening { x: number; y: number; t: number; v: number }

export class BlobTracker {
  counts: BlobCounts = { blobs: 0, bounces: 0, merges: 0, forced: 0, contacts: 0, longest: 0, longestNeeds: 0, bubbles: 0, specks: 0 };
  /** colours that hold any wax (the solver skips the others) */
  active: boolean[] = [true, false, false, false];
  /** films draining or opening now, and the number of blobs of each colour, as of the last round */
  films: Film[] = [];
  perColour: number[] = Array(BLOB_COLOURS).fill(0);
  /** films opening now */
  openings: Opening[] = [];
  /**
   * For the solver, two values per cell: the time after the last round when an opening reaches it
   * (NEVER: none does), and how far the film there has drained (−1: no film).
   */
  readonly film: Float32Array<ArrayBuffer>;
  /** whether film holds anything */
  filmLive = false;
  /** simulated time since the first round */
  private clock = 0;
  /** how far the film in each cell has drained (−1: no film) */
  private drained: Float32Array;
  /** contact time so far (s) for each pair of touching colours, "k,j" with k < j, to count bounces */
  private timers = new Map<string, number>();

  constructor(readonly nx: number, readonly ny: number) {
    const n = nx * ny;
    this.drained = new Float32Array(n).fill(-1);
    this.film = new Float32Array(2 * n);
    this.writeFilm(new Float32Array(n).fill(NEVER));
  }

  /**
   * One round of bookkeeping on the colour fields C (changed in place). elapsed: simulated time
   * since the last round (s); reach: how far (cells) a blob may move before the next round; flow:
   * the velocities, needed when filmLive (none: the films stay where they are).
   * Returns whether any colour changed (the fields must then go back to the GPU).
   */
  update(C: Float32Array[], T: Float32Array, p: SimParams, elapsed: number, reach: number, flow?: Flow): boolean {
    const { nx } = this, h = p.L / nx;
    this.clock += elapsed;
    let changed = false;
    let blobs = this.label(C);
    const join = (c: Contact) => {
      const [big, small] = blobs[c.a].volume >= blobs[c.b].volume ? [blobs[c.a], blobs[c.b]] : [blobs[c.b], blobs[c.a]];
      if (small.colour === big.colour) return false;
      this.recolour(C, small, big.colour);
      return changed = true;
    };
    // a tiny blob joins at once
    const contacts = this.contacts(blobs).filter(c => {
      if (Math.min(blobs[c.a].volume, blobs[c.b].volume) >= TINY_BLOB) return true;
      if (join(c)) this.counts.merges++;
      return false;
    });
    this.drain(C, T, p, contacts, elapsed, flow);

    // the films: those drained through break, and those opened all along join their blobs
    const arrival = new Float32Array(this.drained.length).fill(NEVER);
    const opening = this.matchOpenings(contacts, elapsed, flow);
    const touching = new Set<string>(), merged = new Set<string>();
    let longest = 0, longestNeeds = 0;
    this.films = []; this.openings = [];
    for (const c of contacts) {
      const colours = [blobs[c.a].colour, blobs[c.b].colour].sort() as [number, number];
      if (colours[0] === colours[1]) continue;   // joined through a third blob this round
      let o = opening.get(c);
      const spot = this.thinnest(c), most = this.drained[spot], needs = mergeTime(p, T[spot]);
      if (!o && (most >= 1 - 1e-6 || c.press < 0 && most >= PULL_BREAK)) o = { x: spot % nx, y: Math.floor(spot / nx), t: this.clock, v: openingSpeed(p, T[spot], h) / h };
      let opened = 0, open: number[] = [];
      if (o) {
        const at = new Map<number, number>();   // when the opening reaches each cell, from now
        for (const [q, d] of this.alongFilm(c, o)) at.set(q, (o.v > 0 ? o.t + d / o.v : o.t) - this.clock);
        open = [...c.cells].filter(q => at.get(q)! <= 0);
        if (this.squeeze(C, blobs, c, open)) changed = true;
        opened = open.length / c.cells.size;
        if (opened === 1) {
          if (join(c)) this.counts.merges++;
          merged.add(colours.join());
          continue;
        }
        for (const [q, t] of at) for (const r of this.around([q], FILM_REACH)) arrival[r] = Math.min(arrival[r], t);
        this.openings.push(o);
      }
      touching.add(colours.join());
      let least = 1;
      for (const q of c.cells) least = Math.min(least, this.drained[q]);
      const time = Math.min(1, most) * needs;
      this.films.push({ colours, time, needs, T: T[spot], least, opened, ...this.along(c, new Set(open), h) });
      if (time / needs > longest / Math.max(longestNeeds, 1e-12)) { longest = time; longestNeeds = needs; }
    }
    this.writeFilm(arrival);
    for (const key of touching) this.timers.set(key, (this.timers.get(key) ?? 0) + elapsed);
    for (const [key, t] of [...this.timers]) if (!touching.has(key)) {
      this.timers.delete(key);
      // not a touch seen in a single round, nor one that has just merged
      if (t > elapsed * 1.5 && !merged.has(key)) this.counts.bounces++;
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
    this.counts.contacts = this.films.length;
    this.counts.longest = longest; this.counts.longestNeeds = longestNeeds;
    for (let k = 0; k < BLOB_COLOURS; k++) this.active[k] = C[k].some(v => v > 0);
    return changed;
  }

  /**
   * Carries the films with the flow and drains them for one round. A cell of a contact takes over
   * the film that was within 2 cells of where its liquid came from (none: a fresh film), and then
   * drains by elapsed/mergeTime at its own temperature, times the pressure and width of the contact, in the thinnest quarter of the film, and
   * slower by the square of the thickness elsewhere (the drainage rate of a film pressed between two
   * surfaces, Reynolds). A film whose blobs have parted refills.
   */
  private drain(C: Float32Array[], T: Float32Array, p: SimParams, contacts: Contact[], elapsed: number, flow?: Flow): void {
    const { nx, ny } = this, n = nx * ny, old = this.drained, now = new Float32Array(n).fill(-1);
    /** the film's value nearest to where the liquid in cell q was a round ago, within R cells */
    const from = (q: number, R: number): number => {
      let x = q % nx, y = Math.floor(q / nx);
      if (flow) {
        const i = x, j = y, s = 0.5 * elapsed / flow.h;
        x -= s * (flow.U[i + j * (nx + 1)] + flow.U[i + 1 + j * (nx + 1)]);
        y -= s * (flow.V[i + j * nx] + flow.V[i + (j + 1) * nx]);
      }
      let best = R * R + 1e-9, value = -1;
      for (let b = Math.max(0, Math.ceil(y - R)); b <= Math.min(ny - 1, y + R); b++)
        for (let a = Math.max(0, Math.ceil(x - R)); a <= Math.min(nx - 1, x + R); a++) {
          const d = (a - x) ** 2 + (b - y) ** 2;
          if (d < best && old[a + b * nx] >= 0) { best = d; value = old[a + b * nx]; }
        }
      return value;
    };
    if (this.filmLive) {
      const near = (q: number) => {   // wax of two colours within 2 cells
        const seen = new Set<number>();
        for (const r of this.around([q], 2)) for (let k = 0; k < BLOB_COLOURS; k++) if (C[k][r] > MEMBER) seen.add(k);
        return seen.size > 1;
      };
      for (let q = 0; q < n; q++) {
        const v = from(q, 0.75);
        if (v > 0.02) now[q] = v * Math.exp(-elapsed / (near(q) ? FILM_RECOVERY : FILM_LOST));
      }
    }
    // the liquid left in a cell and its neighbours stands for the film's thickness there
    const gap = (q: number) => {
      let s = 0, m = 0;
      for (const r of this.around([q], 1)) { s += Math.max(0, 1 - C[0][r] - C[1][r] - C[2][r] - C[3][r]); m++; }
      return 0.1 + s / m;
    };
    for (const c of contacts) {
      const gaps = new Map<number, number>();
      for (const q of c.cells) gaps.set(q, gap(q));
      const thin = [...gaps.values()].sort((a, b) => a - b)[Math.floor(gaps.size / 4)];
      let push = 1;
      if (flow) { c.press = this.pressure(C, T, p, c, flow); push = c.press / PRESS_REF * this.narrowness(c, flow.h); }
      for (const [q, g] of gaps) now[q] = Math.max(0, Math.max(0, from(q, 2)) + push * elapsed / mergeTime(p, T[q]) * Math.min(1, thin / g) ** 2);
    }
    this.drained = now;
  }

  /** The film of a contact from its left end to its right one, for drawing (see Film). */
  private along(c: Contact, open: Set<number>, h: number): Pick<Film, 'profile' | 'length' | 'x' | 'y' | 'angle'> {
    const { nx } = this, n = c.cells.size, at = (q: number) => [q % nx, Math.floor(q / nx)];
    let x = 0, y = 0, xx = 0, xy = 0, yy = 0;
    for (const q of c.cells) { const [a, b] = at(q); x += a / n; y += b / n; }
    for (const q of c.cells) { const [a, b] = at(q); xx += (a - x) ** 2; xy += (a - x) * (b - y); yy += (b - y) ** 2; }
    const angle = 0.5 * Math.atan2(2 * xy, xx - yy), cos = Math.cos(angle), sin = Math.sin(angle);   // its long axis, pointing right
    const place = new Map([...c.cells].map(q => { const [a, b] = at(q); return [q, (a - x) * cos + (b - y) * sin] as const; }));
    const first = Math.min(...place.values()), cells = Math.max(...place.values()) - first + 1;
    const profile: number[] = Array(Math.floor(cells + 0.5)).fill(-1);
    for (const [q, s] of place) {
      const k = Math.floor(s - first + 0.5);
      profile[k] = Math.max(profile[k], open.has(q) ? 2 : Math.min(1, this.drained[q]));
    }
    // a step between two cells of a slanting film is no gap in it
    for (let k = 1; k < profile.length - 1; k++) if (profile[k] < 0) profile[k] = Math.min(profile[k - 1], profile[k + 1]);
    return { profile, length: cells * h, x, y, angle };
  }

  /**
   * The pressure in a film over that in the liquid around it (Pa), from the solver's pressure, with
   * the weight of the liquid taken out. The median over the contact: some of its cells
   * are partly wax, which holds the blob's own higher pressure.
   */
  private pressure(C: Float32Array[], T: Float32Array, p: SimParams, c: Contact, flow: Flow): number {
    const { nx } = this, rho0 = referenceDensity(p);
    const level = (q: number) => flow.P[q] + (p.rho2 * (1 - p.beta2 * (T[q] - p.Tref)) - rho0) * p.g * Math.floor(q / nx) * flow.h;
    const film = [...c.cells].map(level).sort((a, b) => a - b);
    let s = 0, m = 0;
    for (const q of this.around(c.cells, 6)) if (C[0][q] + C[1][q] + C[2][q] + C[3][q] < MEMBER) { s += level(q); m++; }
    return m ? film[film.length >> 1] - s / m : PRESS_REF;
  }

  /**
   * How a contact's width changes its drainage: by 1/width², as for a film between two surfaces that
   * hold the liquid still (Reynolds). Limited for wide contacts, which trap a lens of liquid and
   * break near its rim, and for narrow ones, which the grid cannot measure.
   */
  private narrowness(c: Contact, h: number): number {
    const { nx } = this;
    let x0 = Infinity, x1 = 0, y0 = Infinity, y1 = 0;
    for (const q of c.cells) { const i = q % nx, j = Math.floor(q / nx); x0 = Math.min(x0, i); x1 = Math.max(x1, i); y0 = Math.min(y0, j); y1 = Math.max(y1, j); }
    return Math.min(WIDTH_FASTEST, Math.max(WIDTH_SLOWEST, (WIDTH_REF / (h * Math.hypot(x1 - x0, y1 - y0))) ** 2));
  }

  /** The most drained cell of a contact; of several, the one nearest their middle. */
  private thinnest(c: Contact): number {
    const { nx } = this;
    let most = 0;
    for (const q of c.cells) most = Math.max(most, this.drained[q]);
    const top = [...c.cells].filter(q => this.drained[q] >= most - 1e-3);
    const x = top.reduce((s, q) => s + q % nx, 0) / top.length, y = top.reduce((s, q) => s + Math.floor(q / nx), 0) / top.length;
    const d = (q: number) => Math.hypot(q % nx - x, Math.floor(q / nx) - y);
    return top.reduce((a, b) => d(b) < d(a) - 1e-9 ? b : a);
  }

  /** The distance (cells) along the film from where it broke to each of its cells. */
  private alongFilm(c: Contact, o: Opening): Map<number, number> {
    const { nx } = this, dist = new Map<number, number>();
    const from = (x: number, y: number) => {   // the nearest cell not reached yet, and how far
      let best = -1, d = Infinity;
      for (const q of c.cells) {
        const e = dist.has(q) ? Infinity : Math.hypot(q % nx - x, Math.floor(q / nx) - y);
        if (e < d) { d = e; best = q; }
      }
      return [best, d];
    };
    // a film in several parts (thicker liquid between them) is crossed part by part
    for (let [q, d] = from(o.x, o.y); q >= 0; [q, d] = from(o.x, o.y)) {
      dist.set(q, d);
      for (let layer = [q]; layer.length;) {
        const next = new Set<number>();
        for (const a of layer) for (const b of this.around([a], 1)) {
          if (b === a || !c.cells.has(b)) continue;
          const e = dist.get(a)! + (b % nx === a % nx || Math.floor(b / nx) === Math.floor(a / nx) ? 1 : Math.SQRT2);
          if (e < (dist.get(b) ?? Infinity) - 1e-9) { dist.set(b, e); next.add(b); }
        }
        layer = [...next];
      }
    }
    return dist;
  }

  /**
   * Takes the liquid out of the opened cells of a film. A real film is under a micrometre thick when
   * it breaks and holds next to nothing; the grid's is a good part of a cell thick, and would be
   * left behind as bubbles. The cells fill with the wax of the blob that has more there, taken
   * evenly off that blob's surface away from the film, so each blob keeps its volume and the
   * liquid ends up outside.
   */
  private squeeze(C: Float32Array[], blobs: Blob[], c: Contact, open: number[]): boolean {
    const total = (q: number) => C[0][q] + C[1][q] + C[2][q] + C[3][q];
    const film = this.around(c.cells, 2), take = [0, 0], pair = [blobs[c.a], blobs[c.b]];
    const outside = pair.map(b => {
      const cells = b.cells.filter(q => !film.has(q)), part = cells.filter(q => C[b.colour][q] < 0.99 && total(q) < 0.99);
      // a surface that lies on cell faces has no part-full cells: the full ones next to liquid
      return part.length ? part : cells.filter(q => [...this.around([q], 1)].some(r => total(r) <= MEMBER));
    });
    for (const q of open) {
      const gap = 1 - total(q), i = C[pair[0].colour][q] >= C[pair[1].colour][q] ? 0 : 1;
      if (gap <= 0 || !outside[i].length) continue;
      C[pair[i].colour][q] += gap; take[i] += gap;
    }
    pair.forEach((b, i) => { if (take[i] > 0) spread(this.nx, C, b.colour, outside[i], -take[i]); });
    return take[0] + take[1] > 0;
  }

  /** The openings under way, moved with the flow, by the contact each is on (the nearest; none within 6 cells: over). */
  private matchOpenings(contacts: Contact[], elapsed: number, flow?: Flow): Map<Contact, Opening> {
    const { nx, ny } = this, out = new Map<Contact, Opening>();
    for (const o of this.openings) {
      if (flow) {
        const i = Math.min(nx - 1, Math.max(0, Math.round(o.x))), j = Math.min(ny - 1, Math.max(0, Math.round(o.y))), s = 0.5 * elapsed / flow.h;
        o.x += s * (flow.U[i + j * (nx + 1)] + flow.U[i + 1 + j * (nx + 1)]);
        o.y += s * (flow.V[i + j * nx] + flow.V[i + (j + 1) * nx]);
      }
      let best = 6, on: Contact | undefined;
      for (const c of contacts) for (const q of c.cells) {
        const d = Math.hypot(q % nx - o.x, Math.floor(q / nx) - o.y);
        if (d < best) { best = d; on = c; }
      }
      if (on && !out.has(on)) out.set(on, o);
    }
    return out;
  }

  private writeFilm(arrival: Float32Array): void {
    this.filmLive = false;
    for (let q = 0; q < arrival.length; q++) {
      this.film[2 * q] = arrival[q]; this.film[2 * q + 1] = Math.min(1, this.drained[q]);
      if (this.drained[q] >= 0 || arrival[q] < NEVER) this.filmLive = true;
    }
  }

  /** These cells and all within R of them (a square). */
  private around(cells: Iterable<number>, R: number): Set<number> {
    const { nx, ny } = this, out = new Set<number>();
    for (const q of cells) {
      const i = q % nx, j = (q - i) / nx;
      for (let b = Math.max(0, j - R); b <= Math.min(ny - 1, j + R); b++)
        for (let a = Math.max(0, i - R); a <= Math.min(nx - 1, i + R); a++) out.add(a + b * nx);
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

  /** Pairs of blobs of different colours sharing a cell or a cell face, with the cells where they do. */
  private contacts(blobs: Blob[]): Contact[] {
    const { nx, ny } = this, n = nx * ny, owner: Int32Array[] = [];
    for (let k = 0; k < BLOB_COLOURS; k++) owner.push(new Int32Array(n).fill(-1));
    blobs.forEach((b, id) => { if (b.volume >= MIN_BLOB) for (const q of b.cells) owner[b.colour][q] = id; });
    const out = new Map<number, Contact>();
    for (let q = 0; q < n; q++) for (let k = 0; k < BLOB_COLOURS; k++) {
      const a = owner[k][q];
      if (a < 0) continue;
      const i = q % nx, j = (q - i) / nx;
      for (let m = k + 1; m < BLOB_COLOURS; m++) {
        for (const r of [q, i > 0 ? q - 1 : q, i < nx - 1 ? q + 1 : q, j > 0 ? q - nx : q, j < ny - 1 ? q + nx : q]) {
          const b = owner[m][r];
          if (b < 0) continue;
          const key = a * blobs.length + b;
          let c = out.get(key);
          if (!c) out.set(key, c = { a, b, cells: new Set(), press: PRESS_REF });
          c.cells.add(q); c.cells.add(r);
        }
      }
    }
    return [...out.values()];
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
