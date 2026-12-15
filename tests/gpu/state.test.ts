// Snapshots: a captured state, loaded into a fresh solver (or the other engine), carries on
// exactly as the original does.
import { expect, it } from 'vitest';
import { DEFAULTS, captureState, parseState, serializeState } from '../../src/sim';
import { engines, field, maxDiff } from './engines';

it.skipIf(!engines.some(e => e.available))('carries on from a snapshot as if never stopped', async () => {
  const e = engines.find(x => x.available)!;
  const opts = { ...DEFAULTS, nx: 32, rho1: 1022, Tinit: 55, initWaveAmp: -0.002, initWaveMode: 2 };
  const a = await e.make(opts);
  for (let k = 0; k < 100; k++) a.step(0.004);
  const snap = parseState(serializeState(await captureState(a)));
  const b = await e.make({ ...DEFAULTS });   // different settings: the snapshot brings its own
  b.loadState(snap);
  expect(b.time).toBeCloseTo(a.time, 9);
  for (let k = 0; k < 50; k++) { a.step(0.004); b.step(0.004); }
  for (const name of ['F', 'T', 'U', 'V'] as const) expect(maxDiff(await field(a, name), await field(b, name)), name).toBe(0);
});
