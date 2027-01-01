// Saving and restoring a run: the fields that carry the state (wax fraction, temperature, velocity,
// pressure), with the parameters and the clock. Snapshots are plain JSON with the fields in base64.
import { gridLayout, type SimParams } from './physics';
import type { SimState, Solver, StateField } from './types';

const FIELDS: StateField[] = ['F', 'T', 'U', 'V', 'P'];

/** Reads the current state back from the GPU. */
export async function captureState(sim: Solver): Promise<SimState> {
  const fields = {} as SimState['fields'];
  for (const name of FIELDS) {
    const f = await sim.readField(name);
    fields[name] = f.data.slice(0, f.w * f.h);   // WebGPU buffers carry padding
    if (name === 'T' && f.rgba) {   // the two liquids' temperatures in cells holding both
      const D = new Float32Array(f.w * f.h);
      for (let q = 0; q < D.length; q++) D[q] = f.rgba[4 * q + 1];
      if (D.some(v => v !== 0)) fields.D = D;
    }
  }
  if (sim.blobsOn) {   // the wax's colours, one after the other
    const C = await sim.readColours(), n = sim.nx * sim.ny, all = new Float32Array(C.length * n);
    C.forEach((c, k) => all.set(c.subarray(0, n), k * n));
    fields.C = all;
    const W = sim.blobs.savedFilm();
    if (W) fields.W = W;
  }
  return { params: { ...sim.p }, time: sim.time, steps: sim.steps, fields };
}

function toBase64(a: Float32Array): string {
  const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
function fromBase64(s: string): Float32Array<ArrayBuffer> {
  const bin = atob(s), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export function serializeState(s: SimState): string {
  const fields: Record<string, string> = {};
  for (const name of FIELDS) fields[name] = toBase64(s.fields[name]);
  if (s.fields.C) fields.C = toBase64(s.fields.C);
  if (s.fields.D) fields.D = toBase64(s.fields.D);
  if (s.fields.W) fields.W = toBase64(s.fields.W);
  return JSON.stringify({ format: 'lava-lamp-state', version: 1, params: s.params, time: s.time, steps: s.steps, fields });
}

/** Parses a snapshot and checks that its fields fit its grid. */
export function parseState(text: string): SimState {
  const o = JSON.parse(text);
  if (o?.format !== 'lava-lamp-state' || o.version !== 1) throw new Error('not a lava lamp snapshot');
  const params = o.params as SimParams, { nx, ny } = gridLayout(params);
  const sizes: Record<StateField, number> = { F: nx * ny, T: nx * ny, U: (nx + 1) * ny, V: nx * (ny + 1), P: nx * ny };
  const fields = {} as SimState['fields'];
  for (const name of FIELDS) {
    fields[name] = fromBase64(o.fields[name]);
    if (fields[name].length !== sizes[name]) throw new Error(`snapshot field ${name} has the wrong size`);
  }
  if (o.fields.C) {   // the wax's colours (blobs), in snapshots from runs with blobs on
    fields.C = fromBase64(o.fields.C);
    if (fields.C.length !== 4 * nx * ny) throw new Error('snapshot field C has the wrong size');
  }
  if (o.fields.D) {   // the wax's temperature minus the water's, where they differ
    fields.D = fromBase64(o.fields.D);
    if (fields.D.length !== nx * ny) throw new Error('snapshot field D has the wrong size');
  }
  if (o.fields.W) {   // how far the films between blobs have drained
    fields.W = fromBase64(o.fields.W);
    if (fields.W.length !== nx * ny) throw new Error('snapshot field W has the wrong size');
  }
  return { params, time: o.time, steps: o.steps, fields };
}
