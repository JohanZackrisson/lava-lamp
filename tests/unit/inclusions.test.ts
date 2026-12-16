import { describe, expect, it } from 'vitest';
import { InclusionRemover } from '../../src/sim/inclusions';

const nx = 40, ny = 40, n = nx * ny;
/** a disc of wax, radius r cells, centred at (cx, cy) cells, added to c (or taken off it: sign −1) */
function disc(c: Float32Array, cx: number, cy: number, r: number, sign = 1): void {
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let s = 0;
    for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) if ((i + (a + 0.5) / 8 - cx) ** 2 + (j + (b + 0.5) / 8 - cy) ** 2 < r * r) s++;
    c[i + j * nx] = Math.min(1, Math.max(0, c[i + j * nx] + sign * s / 64));
  }
}
const sum = (a: Float32Array) => a.reduce((s, v) => s + v, 0);
const at = (i: number, j: number) => i + j * nx;

describe('sub-grid inclusions', () => {
  it('fills a small pocket of liquid inside the wax, keeping the volume and the temperature', () => {
    const F = new Float32Array(n), T = new Float32Array(n).fill(30);
    disc(F, 20, 20, 12);
    F[at(20, 20)] = 0; F[at(21, 20)] = 0.2;              // a pocket of 1.8 cells
    for (let q = 0; q < n; q++) if (F[q] > 0.99) T[q] = 50;
    T[at(20, 20)] = 90;                                   // hotter in the pocket: must not stay a hot spot
    const v0 = sum(F), r = new InclusionRemover(nx, ny);
    expect(r.update([F], T, 9)).toBe(true);
    expect(r.counts).toEqual({ bubbles: 1, specks: 0 });
    expect(F[at(20, 20)]).toBe(1); expect(F[at(21, 20)]).toBe(1);
    expect(Math.abs(sum(F) - v0)).toBeLessThan(1e-4);
    expect(T[at(20, 20)]).toBeCloseTo(50, 5);
    // the wax came off the disc's own surface, by much less than a cell
    for (let q = 0; q < n; q++) expect(F[q]).toBeGreaterThanOrEqual(0);
  });

  it('keeps pockets at or above the size, pockets against the walls, and does nothing at 0', () => {
    const F = new Float32Array(n), T = new Float32Array(n).fill(40);
    disc(F, 20, 20, 12);
    disc(F, 20, 20, 2, -1);                               // 12.6 cells: kept at 9
    for (let i = 0; i < nx; i++) for (let j = 0; j < 4; j++) F[at(i, j)] = 1;
    F[at(5, 0)] = 0;                                      // liquid between wax and the floor: the wall film
    const F0 = F.slice(), r = new InclusionRemover(nx, ny);
    expect(r.update([F], T, 9)).toBe(false);
    expect(F).toEqual(F0);
    expect(r.update([F], T, 13)).toBe(true);              // now the 12.6-cell pocket is small
    expect(F[at(20, 20)]).toBe(1);
    expect(F[at(5, 0)]).toBe(0);
    const G = F0.slice();
    expect(new InclusionRemover(nx, ny).update([G], T, 0)).toBe(false);
  });

  it('takes out a small speck of wax and gives its wax to the nearest body', () => {
    const F = new Float32Array(n), T = new Float32Array(n).fill(30);
    disc(F, 12, 20, 6); disc(F, 32, 20, 5);
    F[at(20, 20)] = 0.7; F[at(20, 21)] = 0.5;            // a speck 1.2 cells, nearer the left disc
    T[at(20, 20)] = 70;
    const v0 = sum(F), r = new InclusionRemover(nx, ny);
    const leftSum = (a: Float32Array) => { let s = 0; for (let j = 0; j < ny; j++) for (let i = 0; i < 19; i++) s += a[at(i, j)]; return s; };
    const l0 = leftSum(F);
    expect(r.update([F], T, 9)).toBe(true);
    expect(r.counts).toEqual({ bubbles: 0, specks: 1 });
    expect(F[at(20, 20)]).toBe(0); expect(F[at(20, 21)]).toBe(0);
    expect(Math.abs(sum(F) - v0)).toBeLessThan(1e-4);
    expect(leftSum(F) - l0).toBeCloseTo(1.2, 4);
    expect(T[at(20, 20)]).toBeCloseTo(30, 5);
  });

  it('keeps the volume when the body taking a speck is too small to hold it in its surface cells', () => {
    const F = new Float32Array(n), T = new Float32Array(n).fill(30);
    for (let j = 10; j < 13; j++) for (let i = 10; i < 14; i++) F[at(i, j)] = 0.9;   // a body of 10.8 cells, every cell part full
    for (let j = 10; j < 13; j++) for (let i = 20; i < 23; i++) F[at(i, j)] = 0.8;   // a speck of 7.2 cells
    const v0 = sum(F), r = new InclusionRemover(nx, ny);
    expect(r.update([F], T, 9)).toBe(true);
    expect(F[at(21, 11)]).toBe(0);
    expect(Math.abs(sum(F) - v0)).toBeLessThan(1e-4);
    for (const v of F) expect(v).toBeLessThanOrEqual(1);
  });

  it('leaves the liquid between two blobs of different colours alone', () => {
    const A = new Float32Array(n), B = new Float32Array(n), T = new Float32Array(n).fill(40);
    for (let j = 10; j < 30; j++) { for (let i = 5; i < 20; i++) A[at(i, j)] = 1; for (let i = 20; i < 35; i++) B[at(i, j)] = 1; }
    A[at(19, 20)] = 0.6; B[at(20, 20)] = 0.6;            // a 0.8-cell lens of film where they meet
    const r = new InclusionRemover(nx, ny), A0 = A.slice(), B0 = B.slice();
    expect(r.update([A, B], T, 9)).toBe(false);
    expect(A).toEqual(A0); expect(B).toEqual(B0);
  });

  it('fills a pocket with the colour around it and takes the wax from that colour', () => {
    const A = new Float32Array(n), B = new Float32Array(n), T = new Float32Array(n).fill(40);
    disc(A, 12, 20, 7); disc(B, 30, 20, 6);
    A[at(12, 20)] = 0;
    const a0 = sum(A), b0 = sum(B), r = new InclusionRemover(nx, ny);
    expect(r.update([A, B], T, 9)).toBe(true);
    expect(A[at(12, 20)]).toBe(1);
    expect(Math.abs(sum(A) - a0)).toBeLessThan(1e-4);
    expect(sum(B)).toBe(b0);
  });
});
