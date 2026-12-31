// What the page needs from a solver; implemented by WebGLSim and WebGPUSim.

import type { SimParams } from './physics';
import type { BlobCounts, BlobTracker } from './blobs';

/** Totals over the whole container, in cell units: vol1 = wax cells now, vol0 = at the start. */
export interface SimStats {
  vol1: number; vol0: number;
  /** kinetic energy per unit depth (J/m) */
  ke: number;
  /** largest face speed (m/s) */
  umax: number;
  /** worst amount by which a volume fraction left [0, 1] */
  over: number;
  /** heat stored above room temperature (J/m), heat lost through the walls and cap now (W/m) */
  heat: number; heatLoss: number;
  /** hottest and coldest cell (°C) */
  Tmax: number; Tmin: number;
}

/** 0: liquids, 1: vorticity overlay, 2: speed overlay, 3: temperature, 4: surface tension */
export type ViewMode = 0 | 1 | 2 | 3 | 4;

export interface RenderView {
  /** canvas size in pixels */
  res: [number, number];
  /** position of pixel (0, 0) relative to the container's centre, and metres per pixel */
  view: [x0: number, y0: number, scale: number];
  mode: ViewMode;
  /** drawn wall thickness (m) */
  wall: number;
  /** temperatures at the cold and hot ends of the heat colour scale (°C) */
  tRange: [number, number];
  /** surface tension pressure at the ends of the tension view's colour scale (± Pa) */
  pRange: number;
}

/** S: the surface tension for the tension view, worked out when it is read (see KERNELS.tensionView) */
export type FieldName = 'F' | 'U' | 'V' | 'P' | 'K' | 'T' | 'S';
/** rgba: all four channels where a field has them (K; S; T: T, D = T_wax - T_water, -, -) */
export interface Field { data: Float32Array; w: number; h: number; rgba: Float32Array | null }

export interface PhaseTiming { ms: number; passes: number }
export interface ProfileResult {
  vof: PhaseTiming; curvature: PhaseTiming; coefficients: PhaseTiming;
  momentum: PhaseTiming; vcycle: PhaseTiming; correction: PhaseTiming;
  smoothPerLevel: { level: string; msPerSweep: number }[];
  emptyPassUs: number; fullGridPassUs: number;
  perStepEstimateMs: number; passesPerStep: number;
  grid: string; dt: number; renderer: string;
}

/** Everything needed to carry on a run later (see state.ts). */
export type StateField = 'F' | 'T' | 'U' | 'V' | 'P';
export interface SimState {
  params: SimParams; time: number; steps: number;
  /** C: the wax's colours (blobs.ts), one after the other, if blobs were on; D: in cells holding
   *  both liquids, the wax's temperature minus the water's (missing: 0) */
  fields: Record<StateField, Float32Array<ArrayBuffer>> & { C?: Float32Array<ArrayBuffer>; D?: Float32Array<ArrayBuffer> };
}

export interface Solver {
  readonly backend: 'webgl2' | 'webgpu';
  /** current parameters; the forcing and liquid properties may be changed between steps */
  p: SimParams;
  nx: number; ny: number; h: number; Hs: number;
  time: number; steps: number;
  /** length of the last step (s) */
  dtLast: number;
  stats: SimStats;
  reset(opts?: Partial<SimParams>): void;
  /** carry on from a saved state (resets to its parameters first) */
  loadState(s: SimState): void;
  step(dt: number): void;
  /** run equal stable steps covering T seconds (at most maxSteps); returns the number taken */
  advance(T: number, maxSteps?: number): number;
  maxStableDt(): number;
  /** starts a statistics readback and returns the latest finished one, without waiting */
  computeStatsAsync(): SimStats;
  computeStats(): SimStats | Promise<SimStats>;
  readField(name: FieldName): Field | Promise<Field>;
  render(view: RenderView): void;
  /** blobs (blobs.ts): whether they are on, their bookkeeping, one round of it, and the colours */
  readonly blobsOn: boolean;
  blobs: BlobTracker;
  labelBlobs(elapsed: number): BlobCounts | Promise<BlobCounts>;
  readColours(): Float32Array[] | Promise<Float32Array[]>;
  profile(n?: number): ProfileResult | Promise<ProfileResult>;
}
