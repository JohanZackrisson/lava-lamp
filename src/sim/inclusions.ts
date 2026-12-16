// Sub-grid inclusions: tiny pockets of liquid trapped inside the wax and tiny specks of wax in the
// liquid, a few cells across or less (as Basilisk's remove_droplets does).
//
// The height-function curvature needs about four cells of interface to be right. On a body
// smaller than that it is large and erratic, so the surface tension on it jitters, the body
// flickers and it stirs spurious currents around itself. Such bodies are not resolved anyway, so
// every round of the blob bookkeeping (blobs.ts, every blobEvery of simulated time) removes them:
//   - a pocket of liquid enclosed by wax of one colour (not touching the container's walls, where
//     the liquid film on the glass belongs, and not between two blobs, where it is the film that
//     keeps them apart) holding less than minCells cells of liquid is filled with wax:
//     the colour of the wax around it. The wax added is taken off evenly over the interface cells
//     of that same body (its other surfaces move in by a fraction of a cell), so the volume is
//     kept, and the filled cells take the mean temperature of the wax around them;
//   - a piece of wax with less than minCells cells of wax is taken out, and its wax added evenly
//     over the interface cells of the nearest wax body that stays (it has usually just pinched
//     off from it), in that body's colour, so the volume is kept again. The emptied cells take the temperature of the
//     liquid around them.
// Works on the colour fields (blobs on) or on the single wax fraction (C = [F]); the shape is
// judged from the total wax fraction.

/** A cell holds liquid (for pockets) where the wax fraction is below 1 − EDGE, wax where above EDGE. */
const EDGE = 0.01;
/** Bodies are looked for nearest-first up to this many cells away when a speck's wax is put back. */
const REACH = 64;

export interface InclusionCounts {
  /** pockets of liquid filled and specks of wax taken out so far */
  bubbles: number; specks: number;
}

interface Piece { cells: number[]; vol: number; wall: boolean }

export class InclusionRemover {
  counts: InclusionCounts = { bubbles: 0, specks: 0 };
  constructor(readonly nx: number, readonly ny: number) {}

  /**
   * One round on the fields C (one per colour, or [F]) and the temperature T, both changed in
   * place. minCells: the smallest body kept, in cells of volume (0: nothing is done).
   * Returns whether anything changed.
   */
  update(C: Float32Array[], T: Float32Array, minCells: number): boolean {
    if (!(minCells > 0)) return false;
    const { nx, ny } = this, n = nx * ny;
    const total = () => {
      const F = new Float32Array(n);
      for (const c of C) for (let q = 0; q < n; q++) F[q] += c[q];
      for (let q = 0; q < n; q++) F[q] = Math.min(F[q], 1);
      return F;
    };
    let F = total(), changed = false;

    // --- liquid pockets inside the wax ---
    const liquid = this.pieces(q => F[q] < 1 - EDGE, q => 1 - F[q]);
    let main = 0;
    liquid.forEach((b, k) => { if (b.vol > liquid[main].vol) main = k; });
    const pockets = liquid.filter((b, k) => k !== main && !b.wall && b.vol < minCells);
    if (pockets.length) {
      const labels = C.map(c => this.label(c));
      for (const b of pockets) {
        const inPocket = new Set(b.cells), ring = this.ring(b.cells, inPocket);
        // the colour of the wax around it, and that body
        let colour = 0, best = -1, all = 0;
        C.forEach((c, k) => { let s = 0; for (const q of ring) s += c[q]; all += s; if (s > best) { best = s; colour = k; } });
        // liquid between blobs of different colours is the film that keeps them apart: left alone
        if (best < 0.95 * all) continue;
        const lab = labels[colour], body = new Set<number>();
        for (const q of ring) if (lab.id[q] >= 0) body.add(lab.id[q]);
        const c = C[colour];
        const cells: number[] = [];
        for (const id of body) for (const q of lab.pieces[id].cells) if (!inPocket.has(q) && !ring.has(q)) cells.push(q);
        const surface = this.surface(cells, c, F, -1);
        if (!surface.length) continue;
        // fill, with the temperature of the wax around
        let add = 0, Tsum = 0, Tn = 0;
        for (const q of ring) if (F[q] >= 1 - EDGE) { Tsum += T[q]; Tn++; }
        for (const q of [...inPocket, ...ring]) {
          const gap = 1 - F[q];
          if (gap <= 0) continue;
          c[q] += gap; add += gap; F[q] = 1;
          if (Tn && inPocket.has(q)) T[q] = Tsum / Tn;
        }
        this.spread(C, colour, surface, -add);
        this.counts.bubbles++;
        changed = true;
      }
      if (changed) F = total();
    }

    // --- wax specks in the liquid ---
    const wax = this.pieces(q => F[q] > EDGE, q => F[q]);
    const specks = wax.filter(b => b.vol < minCells);
    if (specks.length && specks.length < wax.length) {
      const owner = new Int32Array(n).fill(-1);
      wax.forEach((b, k) => { if (b.vol >= minCells) for (const q of b.cells) owner[q] = k; });
      for (const b of specks) {
        const target = this.nearest(b.cells, owner);
        if (target < 0) continue;
        // the liquid's temperature around it
        const inSpeck = new Set(b.cells), ring = this.ring(b.cells, inSpeck);
        let Tsum = 0, Tn = 0;
        for (const q of ring) if (F[q] <= EDGE) { Tsum += T[q]; Tn++; }
        // its wax goes to the interface cells of the nearest body, in that body's own colour (a
        // speck's colour spread round a blob of another would wrap it in a skin that then
        // squeezes into it)
        const body = wax[target].cells, Fb = F.slice();
        for (const q of [...inSpeck, ...ring]) if (inSpeck.has(q) || F[q] <= EDGE) Fb[q] = 0;
        let v = 0, d = 0, most = -1;
        C.forEach(c => { for (const q of [...inSpeck, ...ring]) if (inSpeck.has(q) || (F[q] <= EDGE && c[q] > 0)) { v += c[q]; c[q] = 0; } });
        C.forEach((c, k) => { let m = 0; for (const q of body) m += c[q]; if (m > most) { most = m; d = k; } });
        if (v > 0) this.spread(C, d, this.surface(body.filter(q => C[d][q] > EDGE), C[d], Fb, 1), v);
        if (Tn) for (const q of inSpeck) T[q] = Tsum / Tn;
        this.counts.specks++;
        changed = true;
      }
    }
    return changed;
  }

  /**
   * The surface cells of a body (its cells, of field c; F the total): those part full. A body
   * with none (its surfaces lie on cell faces) gives, to take wax off (sign < 0), its full cells
   * next to the liquid, and to add wax (sign > 0) the liquid cells next to it.
   */
  private surface(cells: number[], c: Float32Array, F: Float32Array, sign: number): number[] {
    const part = cells.filter(q => c[q] > EDGE && c[q] < 1 - EDGE);
    if (part.length) return part;
    const { nx, ny } = this, out = new Set<number>();
    for (const q of cells) {
      const i = q % nx, j = (q - i) / nx;
      for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
        if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
        const r = a + b * nx;
        if (F[r] <= EDGE) out.add(sign < 0 ? q : r);
      }
    }
    return [...out];
  }

  /**
   * Adds v (or takes it off, v < 0) to field k evenly over the cells, keeping each between 0 and
   * the room the other colours leave (so blobs are not pushed into each other). What does not
   * fit (the cells filled up or emptied) goes to the next layer of cells (4 neighbours) that can
   * still take it: outward when adding, inward when taking off; if it still does not fit, the
   * room the other colours leave is ignored.
   */
  private spread(C: Float32Array[], k: number, cells: number[], v: number, shared = true): void {
    const { nx, ny } = this, seen = new Set(cells), c = C[k];
    const room = (q: number) => {
      if (!shared) return 1;
      let o = 0; for (let m = 0; m < C.length; m++) if (m !== k) o += C[m][q];
      return Math.max(0, 1 - o);
    };
    let left = v, layer = cells;
    for (let grow = 0; grow < 64 && Math.abs(left) > 1e-6 && layer.length; grow++) {
      let open = layer;
      for (let round = 0; round < 20 && Math.abs(left) > 1e-6 && open.length; round++) {
        const each = left / open.length, next: number[] = [];
        for (const q of open) {
          const was = c[q], top = Math.max(was, room(q));
          c[q] = Math.min(top, Math.max(0, was + each));
          left -= c[q] - was;
          if (c[q] > 0 && c[q] < top) next.push(q);
        }
        open = next;
      }
      const out: number[] = [];
      for (const q of layer) {
        const i = q % nx, j = (q - i) / nx;
        for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
          if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
          const r = a + b * nx;
          if (!seen.has(r) && (left > 0 ? c[r] < room(r) : c[r] > 0)) { seen.add(r); out.push(r); }
        }
      }
      layer = out;
    }
    // no room left beside the other colours: rather overlap them than lose wax
    if (Math.abs(left) > 1e-6 && shared) this.spread(C, k, cells, left, false);
  }

  /** 8-connected pieces where inside(q), with their volume (Σ amount) and whether they touch a wall. */
  private pieces(inside: (q: number) => boolean, amount: (q: number) => number): Piece[] {
    const { nx, ny } = this, seen = new Uint8Array(nx * ny), out: Piece[] = [];
    for (let s = 0; s < nx * ny; s++) {
      if (seen[s] || !inside(s)) continue;
      const cells: number[] = [], stack = [s];
      let vol = 0, wall = false;
      seen[s] = 1;
      while (stack.length) {
        const q = stack.pop()!, i = q % nx, j = (q - i) / nx;
        cells.push(q); vol += amount(q);
        if (i === 0 || j === 0 || i === nx - 1 || j === ny - 1) wall = true;
        for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
          const a = i + di, b = j + dj;
          if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
          const r = a + b * nx;
          if (!seen[r] && inside(r)) { seen[r] = 1; stack.push(r); }
        }
      }
      out.push({ cells, vol, wall });
    }
    return out;
  }

  /** The pieces of one field (above EDGE) and each cell's piece (−1: none). */
  private label(c: Float32Array): { pieces: Piece[]; id: Int32Array } {
    const pieces = this.pieces(q => c[q] > EDGE, q => c[q]), id = new Int32Array(c.length).fill(-1);
    pieces.forEach((b, k) => { for (const q of b.cells) id[q] = k; });
    return { pieces, id };
  }

  /** The cells next to these (8 neighbours) that are not among them. */
  private ring(cells: number[], inside: Set<number>): Set<number> {
    const { nx, ny } = this, out = new Set<number>();
    for (const q of cells) {
      const i = q % nx, j = (q - i) / nx;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const a = i + di, b = j + dj;
        if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
        const r = a + b * nx;
        if (!inside.has(r)) out.add(r);
      }
    }
    return out;
  }

  /** The owner of the cell nearest to these (4-neighbour steps, up to REACH), or the largest body. */
  private nearest(cells: number[], owner: Int32Array): number {
    const { nx, ny } = this, dist = new Map<number, number>(), queue = [...cells];
    for (const q of cells) dist.set(q, 0);
    for (let h = 0; h < queue.length; h++) {
      const q = queue[h], d = dist.get(q)!;
      if (owner[q] >= 0) return owner[q];
      if (d >= REACH) continue;
      const i = q % nx, j = (q - i) / nx;
      for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
        if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
        const r = a + b * nx;
        if (!dist.has(r)) { dist.set(r, d + 1); queue.push(r); }
      }
    }
    // none near: the largest body
    const count = new Map<number, number>();
    for (const k of owner) if (k >= 0) count.set(k, (count.get(k) ?? 0) + 1);
    let best = -1, most = 0;
    for (const [k, m] of count) if (m > most) { most = m; best = k; }
    return best;
  }
}
