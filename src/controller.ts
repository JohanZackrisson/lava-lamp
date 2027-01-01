// Runs the simulation for the page: picks an engine (WebGPU if possible, else WebGL2), keeps it
// in step with the display, applies the settings from the controls and publishes the statistics.
// The Vue components only read `settings` / `hud` and call the methods.

import { nextTick, reactive, watch } from 'vue';
import { DEFAULTS, WebGLSim, WebGPUSim, captureState, crossoverTemperature, waxDensityForCrossover, gridLayout, heatInput, parseSettings, parseState, serializeSettings, serializeState, timeStepLimits, warmEquilibrium, type LampSettings, type Solver, type SimParams, type ViewMode } from './sim';
import type { BlobCounts, Film } from './sim/blobs';

export type PresetName = 'warm' | 'layers' | 'fast' | 'collide' | 'loaded';

/**
 * Starting states:
 *   warm: a warmed-up lamp: the wax at the crossover and the liquid 2 °C under it, whatever the
 *         bulb power, so the wax is a little lighter and lifts off at once. From there the lamp
 *         drifts to where the bulb's heat balances the losses to the room (warmEquilibrium).
 *   layers: a second wax layer under the cap, and one temperature profile for wax and liquid from
 *         3 °C over the crossover at the bottom to 2 °C under it at the top, so from the start
 *         the bottom wax rises and the top layer sinks. A small ripple on the pool breaks the symmetry.
 *   fast: a time-lapse lamp: heat moves 30× faster (thermalSpeedup) while conduction stays real,
 *         so blobs keep cool skins and warm cores; a thinner pool, a 70 W bulb and the whole top
 *         third cooled, starting from one temperature profile shared by both liquids, 60 °C at the
 *         bottom falling 50 K/m upward. The wax melts lower (35–42 °C instead of 40–48) so wax
 *         cooled at the top stays soft enough to sink. On a 128-wide grid wax goes up and
 *         comes back down about once a minute.
 *   collide: two blobs on the centre line, in liquid at the crossover temperature with the bulb
 *         and cooling off: the lower one 2 °C warmer rises, the upper one 2 °C cooler sinks, and
 *         they meet in the middle. Shows the film drainage time and surfactant at work. The wax
         melts at 35–42 °C, so the cool blob is liquid, not set, and sinks.
 *   loaded: the settings file loaded last.
 */
export const PRESETS: Record<PresetName, { label: string; settings?: Partial<PresetSettings>; params?: Partial<PresetParams>; file?: LampSettings }> = {
  warm: { label: 'Warmed-up lamp' },
  layers: { label: 'Wax at top and bottom' },
  fast: {
    label: 'Fast lamp (time-lapse)',
    // tuned with the bulb heating the bottom half and the whole top third cooled
    settings: { thermalSpeedup: 30, realConduction: true, initLevel: 0.06, hCap: 20, hFan: 30, lampPower: 70, heatZone: 0.5, coolZone: 1 / 3, coolWhole: true },
    params: { Tsolid: 35, Tliquid: 42 },
  },
  collide: {
    label: 'Two blobs collide', settings: { lampPower: 0, hWall: 0, hCap: 0, hFan: 0 },
    params: { Tsolid: 35, Tliquid: 42 },   // both blobs fully molten: the cool one (48.4 °C) sinks freely
  },
  loaded: { label: 'Loaded settings file' },
};

/** Controls a preset may set; choosing a preset puts every control back to its default first. */
type PresetSettings = Pick<SimParams, 'thermalSpeedup' | 'realConduction' | 'initLevel' | 'hWall' | 'hCap' | 'hFan' | 'lampPower' | 'heatZone' | 'coolZone' | 'coolWhole'>;

/** Parameters without a control that a preset may change; the others use the defaults. */
type PresetParams = Pick<SimParams, 'Tsolid' | 'Tliquid'>;
const presetParams = (): PresetParams => ({ Tsolid: DEFAULTS.Tsolid, Tliquid: DEFAULTS.Tliquid, ...PRESETS[settings.preset].params });

/** The parameters of the settings file behind the current preset, if it comes from one. */
let fileParams: Partial<SimParams> | null = null;

/** What the controls show. */
export const settings = reactive({
  preset: 'warm' as PresetName,
  rho1: DEFAULTS.rho1, mu1: DEFAULTS.mu1, rho2: DEFAULTS.rho2, mu2: DEFAULTS.mu2, sigma: DEFAULTS.sigma,
  /** the wax's surface tension falls by this fraction per °C (1/K) */
  sigmaSlope: DEFAULTS.sigmaSlope,
  /** blobs: film drainage time (s; 0 = the wax is one field) and surfactant (0–1) */
  filmDrainage: DEFAULTS.filmDrainage, surfactant: DEFAULTS.surfactant,
  /** a drained film breaks at its thinnest spot and opens from there (off: all of it at once) */
  filmSpreads: true,
  /** the smallest pocket of liquid in the wax or speck of wax kept (cells; 0 = all kept) */
  minBubble: DEFAULTS.minBubble,
  /** buoyancy: expansion of the wax and of the liquid (1/K), and the temperature where their
   *  densities cross (°C); the wax density rho1 follows from these */
  beta1: DEFAULTS.beta1, beta2: DEFAULTS.beta2, crossover: crossoverTemperature(DEFAULTS),
  wetting: DEFAULTS.wetting, wallFilm: DEFAULTS.wallFilm, bottomWetting: DEFAULTS.bottomWetting ?? 1,
  /** heat: bulb power (W), room temperature (°C), cooling of the side glass and of the cap, and
   *  extra cooling of the cap and the top third (W/m²·K) */
  lampPower: DEFAULTS.lampPower, Troom: DEFAULTS.Troom, hWall: DEFAULTS.hWall, hCap: DEFAULTS.hCap, hFan: DEFAULTS.hFan,
  /** thermal time-lapse: heat moves this many times faster */
  thermalSpeedup: DEFAULTS.thermalSpeedup,
  /** whether the time-lapse also slows conduction to its real rate, and the conductivities (W/m·K) */
  realConduction: DEFAULTS.realConduction, k1: DEFAULTS.k1, k2: DEFAULTS.k2,
  /** the cooling zone at the top (fraction of the height), and whether it cools its whole volume */
  coolZone: DEFAULTS.coolZone, coolWhole: DEFAULTS.coolWhole,
  /** height of the zone the bulb heats (fraction of the height); with coolZone at most 0.95 */
  heatZone: DEFAULTS.heatZone,
  L: DEFAULTS.L, H: DEFAULTS.H, nx: DEFAULTS.nx,
  /** wax pool depth as a fraction of the height, and a small ripple on it to seed instabilities (m) */
  initLevel: DEFAULTS.initLevel, initWaveAmp: 0,
  view: 0 as ViewMode,
  speed: 1,
  /** time-step limits: advective Courant number, and factor on the capillary limit */
  cfl: 0.5, capf: 1.41,
  running: true,
});

/** Read-outs under the simulation. */
export const hud = reactive({
  time: 0, waxDrift: 0, liquidDrift: 0, maxSpeed: 0,
  /** heat in from the bulb and out through the walls (W/m), stored above room temperature (kJ/m), hottest and coldest (°C) */
  heatIn: 0, heatOut: 0, heatStored: 0, Tmax: 0, Tmin: 0,
  speedRatio: 1, fps: 0, stepsPerFrame: 0,
  /** last time step (s) and the limit that set it */
  dt: 0, dtLimit: '–',
  grid: '–', engine: '–',
  error: '',
  /** changing it makes the stage render a new <canvas> element */
  canvasKey: 0,
  profile: '',
  profiling: false,
  /** what the last snapshot action did */
  snapshot: '',
  /** name of the settings file loaded last (offered as a start) */
  loadedSettings: '',
  /** blobs: their number, bounces, merges and forced merges so far, contacts now */
  blobs: 0, bounces: 0, merges: 0, forced: 0, contacts: 0,
  /** the films draining now, and where to label them in the blob view (CSS pixels); blobsOn: whether blobs are in use */
  films: [] as Film[], filmsAt: [] as [number, number][], blobsOn: true,
  /** pockets of liquid inside the wax filled, and specks of wax taken out, so far */
  bubbles: 0, specks: 0,
});

let sim: Solver | null = null;      // deliberately not reactive: it holds GPU objects
let canvas: HTMLCanvasElement;
let getCanvas: () => HTMLCanvasElement;

// ---------- parameters ----------

/** Parameters that may change while the simulation runs. */
function liveParams(): Partial<SimParams> {
  return {
    rho1: settings.rho1, mu1: settings.mu1, rho2: settings.rho2, mu2: settings.mu2, sigma: settings.sigma, sigmaSlope: settings.sigmaSlope,
    filmDrainage: settings.filmDrainage, surfactant: settings.surfactant, filmOpening: settings.filmSpreads ? DEFAULTS.filmOpening : 0, minBubble: settings.minBubble,
    beta1: settings.beta1, beta2: settings.beta2,
    wetting: settings.wetting, wallFilm: settings.wallFilm, bottomWetting: settings.bottomWetting, cfl: settings.cfl, capf: settings.capf,
    lampPower: settings.lampPower, Troom: settings.Troom, hWall: settings.hWall, hCap: settings.hCap, hFan: settings.hFan,
    thermalSpeedup: settings.thermalSpeedup, realConduction: settings.realConduction, k1: settings.k1, k2: settings.k2,
    coolZone: settings.coolZone, coolWhole: settings.coolWhole, heatZone: settings.heatZone,
  };
}
/** All parameters; container size, resolution and the initial state need a reset. */
function allParams(): Partial<SimParams> {
  // ?coarse=N in the address sets the WebGPU coarsest multigrid level size (for profiling)
  const coarse = Number(new URLSearchParams(location.search).get('coarse'));
  if (fileParams) {
    // a settings file: its values under the controls (which it has set), everything else from DEFAULTS
    return {
      ...DEFAULTS, ...fileParams, ...liveParams(), ...(coarse > 0 ? { coarseCells: coarse } : {}),
      L: settings.L, H: settings.H, nx: settings.nx, initLevel: settings.initLevel, initWaveAmp: settings.initWaveAmp,
      TinitWax: fileParams.TinitWax,
    };
  }
  return {
    ...DEFAULTS, ...liveParams(), ...(coarse > 0 ? { coarseCells: coarse } : {}), L: settings.L, H: settings.H, nx: settings.nx,
    ...presetParams(), ...startTemperatures(),
    ...(settings.preset === 'collide' ? { dropR: 0.024 } : {}),
    init: settings.preset === 'layers' ? 'layers' : settings.preset === 'collide' ? 'collide' : 'flat', initLevel: settings.initLevel, initTilt: 0,
    initWaveAmp: settings.preset === 'layers' && !settings.initWaveAmp ? -0.001 : settings.initWaveAmp, initWaveMode: 2,   // -cos(2πx/L): one crest, in the middle
  };
}

/** Starting temperatures of the liquid and the wax for the chosen preset (°C). */
function startTemperatures(): Partial<SimParams> {
  if (settings.preset === 'fast') return { Tinit: 60, TinitSlope: -50, TinitWax: undefined };   // one profile for wax and liquid
  if (settings.preset === 'collide') return { Tinit: settings.crossover, TinitSlope: 0, TinitWax: undefined, collideDT: 2 };
  const p = { ...DEFAULTS, ...liveParams(), ...presetParams(), L: settings.L, H: settings.H, nx: settings.nx };
  const Teq = warmEquilibrium(p, gridLayout(p).Hs);
  const Tc = settings.crossover;
  // wax at top and bottom: one profile for wax and liquid, 3 °C over the crossover at the bottom
  // (the pool lifts off) to 2 °C under it at the top (the layer under the cap sinks), all molten
  if (settings.preset === 'layers') {
    const Hs = gridLayout(p).Hs, Tb = Tc + 3, Tt = Tc - 2;
    return { Tinit: Tb, TinitSlope: (Tt - Tb) / Hs, TinitWax: undefined };
  }
  // the warmed-up lamp: the wax a little lighter than the liquid, so it goes up first thing. The
  // bulb power does not move the start, only where the lamp goes from there
  if (settings.preset === 'warm') return { Tinit: Tc - 2, TinitSlope: 0, TinitWax: Tc };
  return { Tinit: Teq, TinitSlope: 0, TinitWax: undefined };   // wax and liquid at one temperature
}

function applyLive(): void { if (sim) Object.assign(sim.p, liveParams()); }

export function restart(): void {
  if (!sim) return;
  sim.reset(allParams());
  loop.lastLabel = 0;
  Object.assign(hud, { blobs: 0, bounces: 0, merges: 0, forced: 0, contacts: 0, bubbles: 0, specks: 0 });
  hud.grid = sim.nx + ' × ' + sim.ny;
  hud.engine = sim.backend === 'webgpu' ? 'WebGPU' : 'WebGL2';
}

export function applyPreset(name: PresetName): void {
  const file = name === 'loaded' ? loadedSettings : PRESETS[name].file;
  if (file) { useSettings(file, name); return; }
  settings.preset = name;
  loadingSnapshot = true;   // the settings below change with the preset, then one restart
  fileParams = null;
  // every control back to its default, then the preset's own values: nothing carries over from
  // the previous start, a settings file or slider changes. The container (width, height and
  // resolution) is the user's choice and stays.
  const { L, H, nx } = settings;
  Object.assign(settings, controlsFor(DEFAULTS), { initWaveAmp: 0, L, H, nx }, PRESETS[name].settings);
  nextTick(() => { loadingSnapshot = false; });
  restart();
}

/** The controls' values for a set of parameters (the crossover from the densities). */
function controlsFor(p: SimParams): Partial<typeof settings> {
  return {
    rho2: p.rho2, mu1: p.mu1, mu2: p.mu2, sigma: p.sigma, sigmaSlope: p.sigmaSlope, filmDrainage: p.filmDrainage ?? DEFAULTS.filmDrainage, surfactant: p.surfactant ?? DEFAULTS.surfactant, filmSpreads: p.filmOpening !== 0, minBubble: p.minBubble ?? DEFAULTS.minBubble, wetting: p.wetting, wallFilm: p.wallFilm ?? 0, bottomWetting: p.bottomWetting ?? 0,
    beta1: p.beta1, beta2: p.beta2, crossover: crossoverTemperature(p),
    lampPower: p.lampPower, Troom: p.Troom, hWall: p.hWall, hCap: p.hCap, hFan: p.hFan, L: p.L, H: p.H, nx: p.nx, initLevel: p.initLevel,
    initWaveAmp: p.initWaveAmp ?? 0,
    thermalSpeedup: p.thermalSpeedup ?? 1, realConduction: p.realConduction ?? false, k1: p.k1, k2: p.k2,
    coolZone: p.coolZone ?? 1 / 3, coolWhole: p.coolWhole ?? false, heatZone: p.heatZone ?? p.baseCover,
    rho1: p.rho1,   // last: exactly the given density, not re-solved from the crossover
  };
}

/** Start a fresh lamp from a settings file: its values go to the controls, the rest to the solver. */
function useSettings(file: LampSettings, preset: PresetName): void {
  settings.preset = preset;
  fileParams = file.params;
  loadingSnapshot = true;
  Object.assign(settings, controlsFor({ ...DEFAULTS, ...file.params }));
  nextTick(() => { loadingSnapshot = false; });
  restart();
}

// the wax density keeps the crossover where it was set when the expansions or the liquid change
watch(() => [settings.crossover, settings.beta1, settings.beta2, settings.rho2], () => {
  settings.rho1 = waxDensityForCrossover({ ...DEFAULTS, ...settings }, settings.crossover);
}, { flush: 'sync' });
watch(() => [settings.beta1, settings.beta2, settings.rho1, settings.mu1, settings.rho2, settings.mu2, settings.sigma, settings.sigmaSlope, settings.filmDrainage, settings.surfactant, settings.filmSpreads, settings.minBubble, settings.wetting, settings.wallFilm, settings.bottomWetting, settings.cfl, settings.capf,
  settings.lampPower, settings.Troom, settings.hWall, settings.hCap, settings.hFan, settings.thermalSpeedup, settings.realConduction, settings.k1, settings.k2, settings.coolZone, settings.coolWhole, settings.heatZone], applyLive);
// the heated and cooled zones may not overlap: the one moved last pushes the other back
watch(() => settings.heatZone, v => { if (v + settings.coolZone > 0.95) settings.coolZone = Math.max(0.05, 0.95 - v); }, { flush: 'sync' });
watch(() => settings.coolZone, v => { if (v + settings.heatZone > 0.95) settings.heatZone = Math.max(0, 0.95 - v); }, { flush: 'sync' });
watch(() => [settings.L, settings.H, settings.nx, settings.initLevel], (now, before) => {
  if (loadingSnapshot || now.every((v, i) => v === before[i])) return;
  restart();
});

// ---------- snapshots ----------
// A run can be saved to a file or remembered in the browser, and carried on later.

let loadingSnapshot = false;
const STORAGE_KEY = 'lava-lamp-snapshot';

async function snapshotText(): Promise<string> { return serializeState(await captureState(sim!)); }

function useSnapshot(text: string): void {
  const s = parseState(text), p = s.params;
  loadingSnapshot = true;   // the settings below follow the snapshot without restarting
  Object.assign(settings, controlsFor(p));
  sim!.loadState(s);
  hud.grid = sim!.nx + ' × ' + sim!.ny;
  nextTick(() => { loadingSnapshot = false; });
}

/** Download the current state as a file. */
export async function saveSnapshotFile(): Promise<void> {
  if (!sim) return;
  const blob = new Blob([await snapshotText()], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `lava-lamp-${Math.round(sim.time)}s.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export async function loadSnapshotFile(file: File): Promise<void> {
  if (!sim) return;
  try { useSnapshot(await file.text()); hud.snapshot = 'Loaded ' + file.name; }
  catch (e) { hud.snapshot = 'Could not load: ' + (e as Error).message; }
}

// ---------- settings files ----------
// Parameters only, no fields: loading one starts a fresh lamp with them (see sim/settings.ts).

let loadedSettings: LampSettings | null = null;

/** Download the current parameters as a settings file. */
export function saveSettingsFile(): void {
  if (!sim) return;
  const name = `Lamp settings (${PRESETS[settings.preset].label})`;
  const blob = new Blob([serializeSettings(sim.p, name)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'lava-lamp-settings.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export async function loadSettingsFile(file: File): Promise<void> {
  if (!sim) return;
  try {
    loadedSettings = parseSettings(await file.text());
    hud.loadedSettings = loadedSettings.name;
    useSettings(loadedSettings, 'loaded');
    hud.snapshot = 'Started from ' + file.name;
  } catch (e) { hud.snapshot = 'Could not load the settings: ' + (e as Error).message; }
}

/** Remember the current state in this browser (one slot). */
export async function rememberSnapshot(): Promise<void> {
  if (!sim) return;
  try { localStorage.setItem(STORAGE_KEY, await snapshotText()); hud.snapshot = `Remembered the lamp at ${sim.time.toFixed(0)} s`; }
  catch (e) { hud.snapshot = 'Could not remember it (' + (e as Error).message + '); save a file instead'; }
}

export function restoreSnapshot(): void {
  const text = localStorage.getItem(STORAGE_KEY);
  if (!sim || !text) { hud.snapshot = 'Nothing remembered yet'; return; }
  try { useSnapshot(text); hud.snapshot = `Back to the lamp at ${sim.time.toFixed(0)} s`; }
  catch (e) { hud.snapshot = 'Could not restore: ' + (e as Error).message; }
}

// ---------- main loop ----------
// Each frame advances the simulation by the elapsed real time × playback speed, but never by more
// than `cap` steps. The cap adapts so the page stays responsive (about 30 fps or better).

const loop = {
  last: 0,
  cap: 4,                 // max steps per frame (WebGL) or per batch (WebGPU)
  inflight: 0,            // WebGPU batches submitted but not finished
  frames: 0, fpsStart: 0, fpsFrames: 0,
  stepsAvg: 0, speedAvg: 1,
  /** blobs: simulated time of the last bookkeeping round, and whether one is under way (WebGPU) */
  lastLabel: 0, labelling: false,
};

/**
 * The blob bookkeeping, and the removal of pockets and specks too small for the grid, every
 * blobEvery of simulated time. Returns false while it is under way.
 */
function sortBlobs(s: Solver): boolean {
  if (loop.labelling) return false;
  if (s.time < loop.lastLabel) loop.lastLabel = s.time;   // a restart
  if ((!s.blobsOn && !(s.p.minBubble > 0)) || s.time - loop.lastLabel < s.p.blobEvery - 1e-9) return true;
  const elapsed = s.time - loop.lastLabel, show = (c: BlobCounts) =>
    Object.assign(hud, { blobs: c.blobs, bounces: c.bounces, merges: c.merges, forced: c.forced, contacts: c.contacts, bubbles: c.bubbles, specks: c.specks });
  loop.lastLabel = s.time;
  const r = s.labelBlobs(elapsed);
  if (r instanceof Promise) {
    loop.labelling = true;
    r.then(show, e => console.error(e)).finally(() => { loop.labelling = false; });
    return false;
  }
  show(r);
  return true;
}

function advanceWebGPU(s: WebGPUSim, target: number): number {
  // WebGPU never blocks the page, so limit the queued work ourselves: at most two batches in
  // flight, each sized so the GPU finishes it in about 25 ms.
  if (loop.inflight >= 2) return 0;
  s.computeStatsAsync();
  const n = s.advance(target, loop.cap);
  loop.inflight++;
  const submitted = performance.now();
  s.dev.queue.onSubmittedWorkDone().catch(() => {}).then(() => {
    loop.inflight = Math.max(0, loop.inflight - 1);
    const ms = performance.now() - submitted;
    if (ms > 45 && loop.cap > 1) loop.cap = Math.max(1, Math.floor(loop.cap * 0.8));
    else if (ms < 25 && n >= loop.cap && loop.cap < 60) loop.cap++;
  });
  return n;
}

function advanceWebGL(s: Solver, target: number, frameMs: number): number {
  s.computeStatsAsync();
  const n = s.advance(target, loop.cap);
  // WebGL also runs asynchronously, so judge the load by the real time between frames
  // (which includes GPU time), not by how long the CPU took to queue the work.
  if (frameMs > 45 && loop.cap > 1) loop.cap = Math.max(1, Math.floor(loop.cap * 0.8));
  else if (frameMs < 30 && n >= loop.cap && loop.cap < 40) loop.cap++;
  return n;
}

function fitCanvas(): void {
  // the layout size, not getBoundingClientRect(): the stage may be rotated by CSS on phones
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

/** Temperatures at the ends of the heat view's colour scale (°C). */
export const HEAT_SCALE: [number, number] = [40, 60];

/** Metres per canvas pixel for the container to fit the canvas with a margin. */
function canvasScale(s: Solver): number {
  const margin = 0.04 * Math.max(s.p.L, s.Hs);
  return Math.max((s.p.L + 2 * margin) / canvas.width, (s.Hs + 2 * margin) / canvas.height);
}

/** Scale so the container fits the canvas, centred. */
function draw(s: Solver): void {
  fitCanvas();
  const scale = canvasScale(s);
  s.render({
    res: [canvas.width, canvas.height], view: [-canvas.width * scale / 2, -canvas.height * scale / 2, scale],
    mode: settings.view, wall: Math.max(3 * scale, 0.02 * s.p.L), tRange: HEAT_SCALE,
  });
}

function publishStats(s: Solver, now: number): void {
  loop.fpsFrames++;
  if (now - loop.fpsStart >= 500) {
    hud.fps = loop.fpsFrames * 1000 / (now - loop.fpsStart);
    loop.fpsFrames = 0; loop.fpsStart = now;
  }
  if (++loop.frames % 6) return;   // the read-outs need not change every frame
  const st = s.stats, cells = s.nx * s.ny;
  hud.time = s.time;
  hud.waxDrift = (st.vol1 - st.vol0) / st.vol0;
  hud.liquidDrift = ((cells - st.vol1) - (cells - st.vol0)) / (cells - st.vol0);
  hud.maxSpeed = st.umax;
  hud.dt = s.dtLast;
  // the tightest limit (steps are a little shorter: a frame's time is split into equal steps)
  const l = timeStepLimits(s.p, s.h, st.umax), m = Math.min(l.capillary, l.viscous, l.thermal, l.advective);
  hud.dtLimit = m === l.advective ? 'flow speed (CFL)' : m === l.capillary ? 'capillary' : m === l.viscous ? 'viscous' : 'heat conduction';
  hud.heatIn = heatInput(s.p); hud.heatOut = st.heatLoss; hud.heatStored = st.heat / 1000;
  hud.Tmax = st.Tmax; hud.Tmin = st.Tmin;
  hud.blobsOn = s.blobsOn; hud.films = s.blobsOn ? s.blobs.films : [];
  // beside each film's middle, in CSS pixels from the canvas's corner
  const px = s.h / canvasScale(s) * canvas.clientWidth / canvas.width;
  hud.filmsAt = hud.films.map(f => [
    canvas.clientWidth / 2 + (f.x + 0.5 - s.nx / 2) * px - 18 * Math.sin(f.angle), canvas.clientHeight / 2 - (f.y + 0.5 - s.ny / 2) * px - 18 * Math.cos(f.angle)]);
  hud.stepsPerFrame = settings.running ? loop.stepsAvg : 0;
  hud.speedRatio = loop.speedAvg;
}

function frame(now: number): void {
  try {
    const frameMs = now - loop.last;
    loop.last = now;
    if (sim && settings.running && !hud.profiling && sortBlobs(sim)) {
      const target = Math.min(0.05, frameMs / 1000) * settings.speed;   // at most 50 ms of real time per frame
      const t0 = sim.time;
      const n = sim instanceof WebGPUSim ? advanceWebGPU(sim, target) : advanceWebGL(sim, target, frameMs);
      loop.stepsAvg = 0.9 * loop.stepsAvg + 0.1 * n;
      loop.speedAvg = 0.9 * loop.speedAvg + 0.1 * (sim.time - t0) / Math.max(frameMs / 1000, 1e-3);
    }
    // a blown-up flow (NaN or infinite speeds) would stop the clock for good: start again
    if (sim && (!Number.isFinite(sim.time) || !Number.isFinite(sim.stats.umax))) {
      console.warn('The simulation became unstable; restarting.');
      hud.error = '';
      restart();
    }
    if (sim) { draw(sim); publishStats(sim, now); }
  } catch (e) { console.error(e); }
  requestAnimationFrame(frame);
}

// ---------- profiling ----------

export async function runProfile(): Promise<void> {
  if (!sim || hud.profiling) return;
  hud.profiling = true;
  try {
    if (sim instanceof WebGPUSim) await sim.dev.queue.onSubmittedWorkDone();
    const r = await sim.profile(20);
    const ms = (x: number) => x.toFixed(2);
    hud.profile = [
      'GPU: ' + r.renderer,
      'grid ' + r.grid + ', dt ' + (r.dt * 1000).toFixed(2) + ' ms',
      'per step ≈ ' + ms(r.perStepEstimateMs) + ' ms, ' + r.passesPerStep + ' passes',
      '  interface (VOF): ' + ms(r.vof.ms) + ' ms / ' + r.vof.passes + ' passes',
      '  curvature: ' + ms(r.curvature.ms) + ' ms / ' + r.curvature.passes,
      '  coefficients: ' + ms(r.coefficients.ms) + ' ms / ' + r.coefficients.passes,
      '  momentum ×2: ' + ms(r.momentum.ms) + ' ms / ' + r.momentum.passes + ' each',
      '  multigrid V-cycle ×3: ' + ms(r.vcycle.ms) + ' ms / ' + r.vcycle.passes + ' each',
      '  correction ×2: ' + ms(r.correction.ms) + ' ms / ' + r.correction.passes + ' each',
      'smoothing sweep per level (ms): ' + r.smoothPerLevel.map(l => l.level + ' ' + ms(l.msPerSweep)).join(', '),
      'empty pass: ' + r.emptyPassUs.toFixed(1) + ' µs, full-grid pass: ' + r.fullGridPassUs.toFixed(1) + ' µs',
    ].join('\n');
  } catch (e) {
    hud.profile = String(e);
  } finally {
    hud.profiling = false;
    loop.last = performance.now();
  }
}

// ---------- start-up ----------

export const usingWebGLOnly = () => location.hash === '#webgl';

/** Switch engines by reloading with or without #webgl. */
export function toggleEngine(): void {
  location.hash = usingWebGLOnly() ? '' : 'webgl';
  location.reload();
}

/** A canvas that has had a WebGPU context cannot get a WebGL one, so ask for a new element. */
async function freshCanvas(): Promise<void> {
  hud.canvasKey++;
  await nextTick();
  canvas = getCanvas();
}

async function startWebGL(): Promise<Solver | null> {
  for (let attempt = 0; attempt < 6; attempt++) {   // the browser may need a moment to restart its GPU process
    await freshCanvas();
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: false });
    if (gl) {
      hud.error = '';
      try { return new WebGLSim(gl, allParams()); }
      catch (e) { hud.error = 'This simulation needs WebGL2 with floating-point render targets. ' + (e as Error).message; throw e; }
    }
    await new Promise(r => setTimeout(r, 1000));
  }
  hud.error = 'This simulation needs WebGPU or WebGL2, which this browser does not provide.';
  return null;
}

/**
 * Start on the stage's canvas: WebGPU compute when available (add #webgl to the address to force
 * WebGL2), otherwise WebGL2. If the WebGPU device is lost or reports an error later, continue on
 * WebGL2 from a fresh start.
 */
export async function start(canvasElement: () => HTMLCanvasElement): Promise<void> {
  getCanvas = canvasElement;
  canvas = getCanvas();
  fitCanvas();
  if (navigator.gpu && !usingWebGLOnly()) {
    try { sim = await WebGPUSim.create(allParams(), canvas); }
    catch (e) { console.warn('WebGPU unavailable, using WebGL2:', e); sim = null; }
  }
  if (sim instanceof WebGPUSim) {
    let switched = false;
    const fallBack = (why: string) => {
      if (switched) return;
      switched = true;
      console.warn('WebGPU failed, switching to WebGL2:', why);
      sim = null; loop.inflight = 0;
      startWebGL().then(s => { if (s) { sim = s; restart(); } });
    };
    sim.dev.lost.then(info => fallBack(info.message));
    sim.dev.onuncapturederror = e => fallBack(e.error.message);
  } else {
    sim = await startWebGL();
    if (!sim) return;
  }
  applyPreset(settings.preset);
  loop.last = loop.fpsStart = performance.now();
  requestAnimationFrame(frame);
  (window as unknown as { __sim: () => Solver | null }).__sim = () => sim;   // for debugging from the console
}
