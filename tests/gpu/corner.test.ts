// Small blobs on the floor, against the glass and against a bigger blob. With gravity and heat off
// they must come to rest. They used to keep jumping, stirred by their own surface tension: a body on
// the floor got the curvature fit meant for free ones, one leaning on another blob lost it, and two
// blobs side by side were both pulled over the same floor. Two blobs near each other on the floor must
// still be able to meet.
import { describe, expect, it } from 'vitest';
import { DEFAULTS, type SimParams, type SimState } from '../../src/sim';
import { engines } from './engines';

const nx = 48, ny = 48, n = nx * ny, h = 0.1 / 128;   // the lamp's default cells
const params = { ...DEFAULTS, L: nx * h, H: ny * h, nx, g: 0, lampPower: 0, hWall: 0, hCap: 0, hFan: 0, Troom: 50, Tinit: 50 } as SimParams;

/** At rest: a blob (colour 1) in the bottom right corner, alone or beside a pool on the floor (colour 0), or round and between a bigger round one and the glass. */
function corner(other: 'none' | 'pool' | 'round', opts: Partial<SimParams> = {}): SimState {
  const F = new Float32Array(n), C = new Float32Array(4 * n), S = 8;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let a = 0, b = 0;
    for (let t = 0; t < S; t++) for (let s = 0; s < S; s++) {
      const x = i + (s + 0.5) / S, y = j + (t + 0.5) / S;
      if (other === 'pool' ? x / 40 + y / 26 < 1 : other === 'round' && Math.hypot(x - 26.3, y - 24) < 14) a++;
      else if (other === 'round' ? Math.hypot(x - 44.2, y - 24) < 3.7 : ((nx - x) / 7) ** 2 + (y / 10.5) ** 2 < 1) b++;
    }
    const q = j * nx + i;
    C[q] = a / S ** 2; C[n + q] = b / S ** 2; F[q] = C[q] + C[n + q];
  }
  return { params: { ...params, ...opts }, time: 0, steps: 0,
    fields: { F, C, T: new Float32Array(n).fill(50), U: new Float32Array((nx + 1) * ny), V: new Float32Array(nx * (ny + 1)), P: new Float32Array(n) } };
}

describe.each(engines)('$name', ({ make, available }) => {
  /** how far the corner blob's centre wanders (cells, summed every 0.1 s) from t0 to t1 (s) */
  async function wander(s: SimState, t0: number, t1: number) {
    const sim = await make({ ...s.params });
    sim.loadState(s);
    let path = 0, last: [number, number] | undefined;
    for (let k = 1; k <= Math.round(t1 / 0.1); k++) {
      sim.advance(0.1, 100_000);
      const c = (await sim.readColours())[1];
      let m = 0, x = 0, y = 0;
      for (let q = 0; q < n; q++) { m += c[q]; x += c[q] * (q % nx); y += c[q] * Math.floor(q / nx); }
      if (last && k * 0.1 > t0 + 1e-6) path += Math.hypot(x / m - last[0], y / m - last[1]);
      last = [x / m, y / m];
    }
    return path;
  }

  it.skipIf(!available)('a small blob in a corner comes to rest', async () => {
    expect(await wander(corner('none', { wetting: 0, bottomWetting: 0, wallFilm: 0 }), 2, 4)).toBeLessThan(0.5);   // 4 before
  }, 600_000);

  it.skipIf(!available)('a small blob in a corner comes to rest beside a pool on the same floor', async () => {
    expect(await wander(corner('pool'), 2, 5)).toBeLessThan(2);   // 5 to 6.5 before
  }, 600_000);

  it.skipIf(!available)('a small round blob stays calm between a bigger one and the glass', async () => {
    expect(await wander(corner('round'), 1, 3)).toBeLessThan(1);
  }, 600_000);

  it.skipIf(!available)('two flat blobs 8 cells apart on the floor spread until they meet, and merge', async () => {
    // with gravity: they used to stop 5 cells apart for good
    const s = corner('none', { g: 9.81, filmDrainage: 0.2, surfactant: 0 }), { F, C } = s.fields;
    F.fill(0); C!.fill(0);
    for (let j = 0; j < 6; j++) for (let i = 0; i < nx; i++) {
      const k = i >= 7 && i < 21 ? 0 : i >= 29 && i < 43 ? 1 : -1;
      if (k >= 0) F[j * nx + i] = C![k * n + j * nx + i] = 1;
    }
    const sim = await make({ ...s.params });
    sim.loadState(s);
    for (let k = 0; k < 20 && !sim.blobs.counts.merges; k++) { sim.advance(0.1, 100_000); await sim.labelBlobs(0.1); }
    expect(sim.blobs.counts.merges).toBe(1);
  }, 600_000);
});
