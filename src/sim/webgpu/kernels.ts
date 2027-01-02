// WGSL compute kernels of the WebGPU solver, plus the drawing shader. Each kernel lists its
// bindings as [name, kind]; the solver creates bind groups from the same lists by name.

import { SMALL_SOLVE_CELLS, SMALL_BODY, SMALL_FIT, SMALL_FIT_SIGMA, DEFAULTS } from '../physics';

type Axis = 'x' | 'y';
export type BindingKind = 'grid' | 'params' | 'level' | 'reduce' | 'variant' | 'read' | 'write' | 'read4' | 'write4';
export type Binding = [name: string, kind: BindingKind];
/** tile: cells per workgroup along each axis (WORKGROUP if not set). */
export interface Kernel { bindings: Binding[]; src: string; tile?: number }

export const WORKGROUP = 8;   // 8×8 invocations per workgroup
/** Red-black sweeps in each leg of the V-cycle (preSmooth and postSmooth, which are equal); built into the kernels. */
const SMOOTH_SWEEPS = DEFAULTS.preSmooth;

// ======================================================================================
// WGSL kernels
// ======================================================================================

// Uniform blocks. The host writes them with the same layouts (see reset() and writeParams()).
export const STRUCTS = `
struct Grid { nx: i32, ny: i32, h: f32, _pad: f32, pivot: vec2f, _pad2: vec2f };
struct Stage {                // one Runge–Kutta stage, see the momentum kernels
  wOld: f32, wNew: f32, dtProj: f32, omega: f32,
  gEff: vec2f, alpha: f32, _pad: f32,
};
struct Params {               // rewritten before every step
  dt: f32, rho1: f32, rho2: f32, mu1: f32,
  mu2: f32, sigma: f32, rho0: f32, advect: f32,
  stage: array<Stage, 2>,
  wall: vec4f,                // x: wetting of the glass by the liquid; y: coolY, z: hv (the cooling zone, see zoneLoss); w: heatY
  heatA: vec4f,               // Troom, q0 (peak lamp heat, W/m³), lampS (its width, m), baseY (top of the insulated part, m)
  heatB: vec4f,               // hWall, hCap, hFan, -
  heatC: vec4f,               // k1, k2, rho1·cp1, rho2·cp2
  buoy: vec4f,                // beta1, beta2 (expansion, 1/K), Tref, meltShrink
  dev: vec4f,                 // rho1 - rho0, rho2 - rho0 (densities at Tref minus the reference density), filmSuction, -
  wax: vec4f,                 // Tsolid, Tliquid, rho1·latent (J/m³), mushC
  wax2: vec4f,                // mushEps, Tmu, muSlope1, muSlope2
  wax3: vec4f,                // sigmaSlope, wallFilm, bottomWetting, time since the films were set
};
struct Level { nx: i32, ny: i32, coarseNx: i32, coarseNy: i32, h: f32, _pad: f32, sorOmega: f32, _pad2: f32 };
struct Reduce { nx: i32, ny: i32, inNx: i32, inNy: i32 };
struct Variant { color: i32, zeroGuess: i32, stage: i32, _pad: i32 };   // selects what a shared kernel does
`;

// Binding declarations from a list of [name, kind]; bindings are numbered in list order.
const BINDING_TYPES: Record<BindingKind, string> = {
  grid: 'var<uniform> {n}: Grid', params: 'var<uniform> {n}: Params', level: 'var<uniform> {n}: Level',
  reduce: 'var<uniform> {n}: Reduce', variant: 'var<uniform> {n}: Variant',
  read: 'var<storage, read> {n}: array<f32>', write: 'var<storage, read_write> {n}: array<f32>',
  read4: 'var<storage, read> {n}: array<vec4f>', write4: 'var<storage, read_write> {n}: array<vec4f>',
};
export const declareBindings = (list: Binding[]) =>
  list.map(([name, kind], i) => `@group(0) @binding(${i}) ${BINDING_TYPES[kind].replace('{n}', name)};`).join('\n');

// Entry point over the main grid (nx, ny, h in scope) ...
const onGrid = (body: string) => `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  let nx = grid.nx; let ny = grid.ny; let h = grid.h;
  ${body}
}`;
// ... and over one multigrid level (w, hh, hl in scope)
const onLevel = (body: string) => `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  let w = lvl.nx; let hh = lvl.ny; let hl = lvl.h;
  ${body}
}`;

// Several bodies written for onGrid / onLevel run by one dispatch: each becomes a function of the
// cell, so its early returns only end its own part. Dispatch over the largest of their ranges.
const fusedOnGrid = (bodies: string[]) => bodies.map((b, i) => `
fn part${i}(c: vec2i) {
  let nx = grid.nx; let ny = grid.ny; let h = grid.h;
  ${b}
}`).join('') + `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  ${bodies.map((_, i) => `part${i}(c);`).join(' ')}
}`;
const fusedOnLevel = (bodies: string[]) => bodies.map((b, i) => `
fn part${i}(c: vec2i) {
  let w = lvl.nx; let hh = lvl.ny; let hl = lvl.h;
  ${b}
}`).join('') + `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  ${bodies.map((_, i) => `part${i}(c);`).join(' ')}
}`;

// wax fraction with cells outside the grid clamped to the nearest edge (reads buffer Fs)
const CELL_AT = `
fn cellAt(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(grid.nx - 1, grid.ny - 1)); return Fs[q.x + q.y * grid.nx]; }
`;

const PLIC = `
fn cutVolume(m1: f32, m2: f32, a: f32) -> f32 {
  if (a <= 0.0) { return 0.0; }
  if (a >= 1.0) { return 1.0; }
  let mn = min(m1, m2); let mx = max(m1, m2);
  if (a < mn) { return a * a / (2.0 * mn * mx); }
  if (a <= mx) { return (a - 0.5 * mn) / mx; }
  let b = 1.0 - a; return 1.0 - b * b / (2.0 * mn * mx);
}
fn lineConstant(m1: f32, m2: f32, V0: f32) -> f32 {
  let V = clamp(V0, 0.0, 1.0);
  let mn = min(m1, m2); let mx = max(m1, m2);
  let V1 = 0.5 * mn / mx;
  if (V < V1) { return sqrt(2.0 * mn * mx * V); }
  if (V <= 1.0 - V1) { return V * mx + 0.5 * mn; }
  return 1.0 - sqrt(2.0 * mn * mx * (1.0 - V));
}
fn ff(c: vec2i, a: i32, b: i32) -> f32 { return cellAt(c + vec2i(a, b)); }
fn interfaceNormal(c: vec2i) -> vec2f {
  let gx = (ff(c,1,1) + 2.0*ff(c,1,0) + ff(c,1,-1)) - (ff(c,-1,1) + 2.0*ff(c,-1,0) + ff(c,-1,-1));
  let gy = (ff(c,1,1) + 2.0*ff(c,0,1) + ff(c,-1,1)) - (ff(c,1,-1) + 2.0*ff(c,0,-1) + ff(c,-1,-1));
  var mY = -vec2f(gx, gy);
  let sY = abs(mY.x) + abs(mY.y);
  if (sY < 1e-9) { return vec2f(0.0); }
  mY = mY / sY;
  let hl = ff(c,-1,-1) + ff(c,-1,0) + ff(c,-1,1); let hr = ff(c,1,-1) + ff(c,1,0) + ff(c,1,1);
  var mCy = vec2f(-(hr - hl) * 0.5, select(-1.0, 1.0, mY.y >= 0.0));
  mCy = mCy / (abs(mCy.x) + abs(mCy.y));
  let wb = ff(c,-1,-1) + ff(c,0,-1) + ff(c,1,-1); let wt = ff(c,-1,1) + ff(c,0,1) + ff(c,1,1);
  var mCx = vec2f(select(-1.0, 1.0, mY.x >= 0.0), -(wt - wb) * 0.5);
  mCx = mCx / (abs(mCx.x) + abs(mCx.y));
  let mC = select(mCx, mCy, abs(mCy.y) >= abs(mCx.x));
  let dY = max(abs(mY.x), abs(mY.y)); let dC = max(abs(mC.x), abs(mC.y));
  return select(mC, mY, dY > dC);
}
`;

export const KERNELS: Record<string, Kernel> = {};

// ---------- interface advection ----------
// One directional sweep per dispatch: each cell computes the fluxes through its own two faces
// (every inner face is computed by both its cells, the same way, so the volume stays conserved).
// axis 'x': faces are (nx+1) × ny, velocity U;  axis 'y': nx × (ny+1), velocity V.
const advectKernel = (axis: Axis): Kernel => {
  const X = axis === 'x', along = axis, across = X ? 'y' : 'x';
  return {
    bindings: [['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['Fstart', 'read'], ['Vel', 'read'], ['Fout', 'write']],
    src: CELL_AT + PLIC + `
// the fraction of a cell's volume carried through face c (the face below / left of cell c)
fn faceFlux(c: vec2i) -> f32 {
  let nx = grid.nx; let ny = grid.ny; let h = grid.h;
  let o = ${X ? 'c.x + c.y * (nx + 1)' : 'c.x + c.y * nx'};
  if (c.${along} == 0 || c.${along} == n${along}) { return 0.0; }
  let dt = params.dt;
  let u = Vel[o];
  let courant = abs(u) * dt / h;
  let up = select(c, c - ${X ? 'vec2i(1, 0)' : 'vec2i(0, 1)'}, u > 0.0);
  let Fup = Fs[up.x + up.y * nx];
  var frac = Fup;
  if (Fup > 1e-6 && Fup < 1.0 - 1e-6 && courant > 0.0) {
    let m = interfaceNormal(up);
    if (any(m != vec2f(0.0))) {
      let a = lineConstant(abs(m.x), abs(m.y), Fup);
      var s0 = select(0.0, 1.0 - courant, u > 0.0);
      if (m.${along} < 0.0) { s0 = 1.0 - s0 - courant; }
      let m1 = abs(m.${along}) * courant; let m2 = abs(m.${across}); let s = m1 + m2;
      frac = cutVolume(m1 / s, m2 / s, (a - abs(m.${along}) * s0) / s);
    }
  }
  return sign(u) * courant * frac;
}
` + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let dt = params.dt;
  let o = c.x + c.y * nx;
  let cc = select(0.0, 1.0, Fstart[o] > 0.5);
  ${X ? 'let f = c.x + c.y * (nx + 1); let next = f + 1; let e = vec2i(1, 0);'      // faces left and right of the cell
      : 'let f = o; let next = o + nx; let e = vec2i(0, 1);'}                     // faces below and above
  // In full cells the flux difference and the dilation term nearly cancel: combine them first
  // (adding them to F one at a time loses volume to rounding).
  let dF = -(faceFlux(c + e) - faceFlux(c)) + cc * (Vel[next] - Vel[f]) * dt / h;
  Fout[o] = Fs[o] + dF;`),
  };
};
KERNELS.advectX = advectKernel('x');
KERNELS.advectY = advectKernel('y');

// ---------- heat (see the WebGL kernels for the method) ----------
const TEMP_AT = `
fn tAt(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(grid.nx - 1, grid.ny - 1)); return Ts[q.x + q.y * grid.nx]; }
`;
const heatAdvectKernel = (axis: Axis): Kernel => {
  const X = axis === 'x', along = axis;
  const e = X ? 'vec2i(1, 0)' : 'vec2i(0, 1)';
  return {
    bindings: [['grid', 'grid'], ['params', 'params'], ['Ts', 'read'], ['Tstart', 'read'], ['Vel', 'read'], ['Tout', 'write']],
    src: TEMP_AT + `
fn velAt(f: vec2i) -> f32 { return Vel[${X ? 'f.x + f.y * (grid.nx + 1)' : 'f.x + f.y * grid.nx'}]; }
fn faceFlux(f: vec2i, T0: f32) -> f32 {
  if (f.${along} == 0 || f.${along} == grid.n${along}) { return 0.0; }
  let u = velAt(f); let cr = u * params.dt / grid.h;
  let pos = u > 0.0;
  let Tu = tAt(select(f, f - ${e}, pos)); let Td = tAt(select(f - ${e}, f, pos)); let Tuu = tAt(select(f + ${e}, f - 2 * ${e}, pos));
  let dd = Td - Tu; let du = Tu - Tuu;
  let slope = select(0.0, 2.0 * du * dd / (du + dd), du * dd > 0.0);
  return cr * ((Tu - T0) + 0.5 * (1.0 - abs(cr)) * slope);
}
// Writing the update as the sum of cr·(T_face − T_start) makes the flux and dilation terms cancel
// exactly where T is uniform, whatever the GPU's float shortcuts.
` + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  let T0 = Tstart[o];
  Tout[o] = Ts[o] + (faceFlux(c, T0) - faceFlux(c + ${e}, T0));`),
  };
};
KERNELS.heatAdvectX = heatAdvectKernel('x');
KERNELS.heatAdvectY = heatAdvectKernel('y');

// Each liquid's heat carried with that liquid (see heatPhaseKernel in the WebGL kernels). The heat
// state is T (Ts, what everything else reads) and H = (D, Fh, -, -): D = T_wax - T_water in cells
// holding both, Fh the wax fraction as the heat sweeps see it. variant.stage: 0 in the first sweep
// (the wax is F0, the step's start), 1 in the second (the wax is Hs.y, after the first sweep).
const heatPhaseKernel = (axis: Axis): Kernel => {
  const X = axis === 'x', along = axis, across = X ? 'y' : 'x';
  const e = X ? 'vec2i(1, 0)' : 'vec2i(0, 1)';
  return {
    bindings: [['grid', 'grid'], ['params', 'params'], ['variant', 'variant'], ['Ts', 'read'], ['Hs', 'read4'],
      ['Tstart', 'read'], ['Hstart', 'read4'], ['F0', 'read'], ['Vel', 'read'], ['Tout', 'write'], ['Hout', 'write4']],
    src: `
fn idx(c: vec2i) -> i32 { let q = clamp(c, vec2i(0), vec2i(grid.nx - 1, grid.ny - 1)); return q.x + q.y * grid.nx; }
fn cellAt(c: vec2i) -> f32 { let o = idx(c); return select(Hs[o].y, F0[o], variant.stage == 0); }
fn Fnow(c: vec2i) -> f32 { return clamp(cellAt(c), 0.0, 1.0); }
` + PLIC + `
fn velAt(f: vec2i) -> f32 { return Vel[${X ? 'f.x + f.y * (grid.nx + 1)' : 'f.x + f.y * grid.nx'}]; }
fn waxFlux(f: vec2i, u: f32) -> f32 {
  let courant = abs(u) * params.dt / grid.h;
  let up = select(f, f - ${e}, u > 0.0);
  let Fup = cellAt(up);
  var frac = Fup;
  if (Fup > 1e-6 && Fup < 1.0 - 1e-6 && courant > 0.0) {
    let m = interfaceNormal(up);
    if (any(m != vec2f(0.0))) {
      let a = lineConstant(abs(m.x), abs(m.y), Fup);
      var s0 = select(0.0, 1.0 - courant, u > 0.0);
      if (m.${along} < 0.0) { s0 = 1.0 - s0 - courant; }
      let m1 = abs(m.${along}) * courant; let m2 = abs(m.${across}); let s = m1 + m2;
      frac = cutVolume(m1 / s, m2 / s, (a - abs(m.${along}) * s0) / s);
    }
  }
  return sign(u) * courant * frac;
}
fn waxShare(F: f32) -> f32 { let a = F * params.heatC.z; return a / (a + (1.0 - F) * params.heatC.w); }
fn split(T: f32, D: f32, F: f32) -> vec2f { let w = waxShare(F); return vec2f(T + (1.0 - w) * D, T - w * D); }
fn phasesNow(c: vec2i) -> vec2f { let o = idx(c); return split(Ts[o], Hs[o].x, Fnow(c)); }
fn vanLeer(du: f32, dd: f32) -> f32 { return select(0.0, 2.0 * du * dd / (du + dd), du * dd > 0.0); }
fn faceT(f: vec2i, cr: f32) -> vec2f {
  let pos = cr > 0.0;
  let u = select(f, f - ${e}, pos); let d = select(f - ${e}, f, pos); let uu = select(f + ${e}, f - 2 * ${e}, pos);
  let Tu = phasesNow(u); let Td = phasesNow(d); let Tuu = phasesNow(uu);
  let Fu = Fnow(u); let Fd = Fnow(d); let Fuu = Fnow(uu);
  let k = 0.5 * (1.0 - abs(cr));
  let s1 = select(0.0, vanLeer(Tu.x - Tuu.x, Td.x - Tu.x), min(Fu, min(Fd, Fuu)) > 0.01);
  let s2 = select(0.0, vanLeer(Tu.y - Tuu.y, Td.y - Tu.y), max(Fu, max(Fd, Fuu)) < 0.99);
  return Tu + k * vec2f(s1, s2);
}
fn courant(f: vec2i) -> f32 {
  if (f.${along} == 0 || f.${along} == grid.n${along}) { return 0.0; }
  return velAt(f) * params.dt / grid.h;
}
` + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx; let r = c + ${e};
  let Fs0 = F0[o]; let F = Fnow(c);
  let Tst = split(Tstart[o], Hstart[o].x, clamp(Fs0, 0.0, 1.0)); let Tc = phasesNow(c);
  let cc = select(0.0, 1.0, Fs0 > 0.5);
  let crL = courant(c); let crR = courant(r);
  // wax volume in through the left (lower) face and out through the right (upper) one
  let phL = select(0.0, waxFlux(c, velAt(c)), crL != 0.0); let phR = select(0.0, waxFlux(r, velAt(r)), crR != 0.0);
  let fL = select(Tc, faceT(c, crL), crL != 0.0); let fR = select(Tc, faceT(r, crR), crR != 0.0);
  let du = velAt(r) - velAt(c);
  var Fn = cellAt(c) + (-(phR - phL) + cc * du * params.dt / h);
  let n1 = F * (Tc.x - Tst.x) + phL * (fL.x - Tst.x) - phR * (fR.x - Tst.x);
  let n2 = (1.0 - F) * (Tc.y - Tst.y) + (crL - phL) * (fL.y - Tst.y) - (crR - phR) * (fR.y - Tst.y);
  let lo = min(min(Tc, Tst), min(fL, fR)); let hi = max(max(Tc, Tst), max(fL, fR));
  var T1 = clamp(Tst.x + n1 / max(Fn, 1e-6), lo.x, hi.x); var T2 = clamp(Tst.y + n2 / max(1.0 - Fn, 1e-6), lo.y, hi.y);
  Fn = clamp(Fn, 0.0, 1.0);
  if (Fn < 1e-6) { T1 = T2; }
  if (Fn > 1.0 - 1e-6) { T2 = T1; }
  let w = waxShare(Fn);
  Tout[o] = T2 + w * (T1 - T2);   // exactly T where T1 = T2
  Hout[o] = vec4f(T1 - T2, Fn, 0.0, 0.0);`),
  };
};
KERNELS.heatPhaseX = heatPhaseKernel('x');
KERNELS.heatPhaseY = heatPhaseKernel('y');

const HEAT = `
fn cellK(F0: f32) -> f32 { let F = clamp(F0, 0.0, 1.0); return F * params.heatC.x + (1.0 - F) * params.heatC.y; }
fn molten(T: f32) -> f32 { return clamp((T - params.wax.x) / (params.wax.y - params.wax.x), 0.0, 1.0); }
fn enthalpy(F0: f32, T: f32) -> f32 {
  let F = clamp(F0, 0.0, 1.0); let Troom = params.heatA.x;
  return F * (params.heatC.z * (T - Troom) + params.wax.z * (molten(T) - molten(Troom))) + (1.0 - F) * params.heatC.w * (T - Troom);
}
// see addHeat in the WebGL kernels
fn addHeat(F0: f32, T0: f32, dH0: f32) -> f32 {
  let F = clamp(F0, 0.0, 1.0); let Ts = params.wax.x; let Tl = params.wax.y;
  let lat = params.wax.z / (Tl - Ts);
  var T = T0; var dH = dH0;
  for (var k = 0; k < 3; k++) {
    let up = dH > 0.0;
    let melting = select(T > Ts && T <= Tl, T >= Ts && T < Tl, up);
    let c = F * (params.heatC.z + select(0.0, lat, melting)) + (1.0 - F) * params.heatC.w;
    let Tn = T + dH / c;
    let b = select(select(select(-1e30, Ts, T > Ts), Tl, T > Tl), select(select(1e30, Tl, T < Tl), Ts, T < Ts), up);
    if (select(Tn >= b, Tn <= b, up)) { return Tn; }
    dH -= c * (b - T); T = b;
  }
  return T;
}
fn robin(hc: f32, T: f32, k: f32) -> f32 { return hc * (T - params.heatA.x) / (1.0 + 0.5 * hc * grid.h / k); }
// see heatLoss and zoneLoss in the WebGL kernels
fn heatLoss(c: vec2i, T: f32, k: f32) -> f32 {
  let h = grid.h; let y = (f32(c.y) + 0.5) * h;
  let whole = params.wall.z > 0.0;
  let hw = select(params.heatB.x + select(0.0, params.heatB.z, y > params.wall.y && !whole), 0.0, y < params.heatA.w);
  var s = 0.0;
  if (c.x == 0) { s += robin(hw, T, k); }
  if (c.x == grid.nx - 1) { s += robin(hw, T, k); }
  if (c.y == grid.ny - 1 && !whole) { s += robin(params.heatB.y + params.heatB.z, T, k); }
  return s;
}
fn zoneLoss(c: vec2i, T: f32, F0: f32, dt: f32) -> f32 {
  let hv = params.wall.z;
  if (hv == 0.0 || (f32(c.y) + 0.5) * grid.h <= params.wall.y) { return 0.0; }
  let F = clamp(F0, 0.0, 1.0); let cv = F * params.heatC.z + (1.0 - F) * params.heatC.w;
  return hv * (T - params.heatA.x) / (1.0 + dt * hv / cv);
}
// bulb heat absorbed in this cell, times h: every cell inside the base (and the bottom row) gets
// q0·exp(-(x - L/2)²/2s²) W/m³
fn lampFlux(c: vec2i) -> f32 {
  if (c.y != 0 && (f32(c.y) + 0.5) * grid.h >= params.wall.w) { return 0.0; }
  let x = (f32(c.x) + 0.5) * grid.h - 0.5 * f32(grid.nx) * grid.h;
  let sd = params.heatA.z;
  return params.heatA.y * exp(-x * x / (2.0 * sd * sd)) * grid.h;
}
`;
// variant.stage 1: the heat state carries D (Hs.x, written to Hout with the wax fraction); 0: D = 0
KERNELS.heatDiffuse = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['variant', 'variant'], ['Ts', 'read'], ['Fs', 'read'], ['Hs', 'read4'], ['Tout', 'write'], ['Hout', 'write4']],
  src: TEMP_AT + CELL_AT + HEAT + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  let T = Ts[o]; let F = Fs[o]; let k = cellK(F);
  var s = 0.0;
  var nb = array<vec2i, 4>(vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1));
  for (var q = 0; q < 4; q++) {
    let n = c + nb[q];
    if (any(n < vec2i(0)) || n.x >= nx || n.y >= ny) { continue; }
    let kn = cellK(cellAt(n));
    s += 2.0 * k * kn / (k + kn) * (tAt(n) - T) / (h * h);
  }
  s += (lampFlux(c) - heatLoss(c, T, k)) / h - zoneLoss(c, T, F, params.dt);
  // the difference between the two liquids relaxes inside the cell (see heatDiffuse in the WebGL kernels)
  var D = select(0.0, Hs[o].x, variant.stage == 1);
  let k1 = params.heatC.x; let k2 = params.heatC.y;
  if (F < 1e-6 || F > 1.0 - 1e-6) { D = 0.0; }
  else { D /= 1.0 + params.dt * 2.0 / (h * h * (F / k1 + (1.0 - F) / k2)) * (1.0 / (F * params.heatC.z) + 1.0 / ((1.0 - F) * params.heatC.w)); }
  Tout[o] = addHeat(F, T, params.dt * s);
  Hout[o] = vec4f(D, F, 0.0, 0.0);`),
};
KERNELS.heatStats = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['Ts', 'read'], ['Fs', 'read'], ['Out', 'write4']],
  src: HEAT + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  let T = Ts[o]; let F = Fs[o];
  Out[o] = vec4f(enthalpy(F, T) * h * h, heatLoss(c, T, cellK(F)) * h + zoneLoss(c, T, F, 0.0) * h * h, T, -T);`),
};

// ---------- curvature ----------
// ---------- bodies, for the small-body curvature (see bodiesInit in the WebGL kernels) ----------
const BODIES = `
const LARGE = 4095.0;
fn unpackR(v: f32) -> vec2f { let lo = floor(v / 4096.0); return vec2f(lo, v - lo * 4096.0); }
fn packR(r: vec2f) -> f32 { return r.x * 4096.0 + r.y; }
fn smallBody(r: vec2f) -> bool { return r.x >= 0.0 && r.x != LARGE; }
// the cells of a small body (its ranges), and m cells around it, that lie within R of c: lowest and highest (x, y)
fn bodyBox(body: vec2f, c: vec2i, R: i32, m: i32) -> vec4i {
  let x = vec2i(unpackR(body.x)); let y = vec2i(unpackR(body.y));
  return vec4i(max(c - R, vec2i(x.x, y.x) - m), min(c + R, vec2i(x.y, y.y) + m));
}
`;
// SMALL_BODY rounds of growing every cell's ranges over its 3×3 neighbours, half of them in each of
// two dispatches. A workgroup copies its BODY_TILE² cells and BODY_ROUNDS more on every side into shared
// memory and does the rounds there, in a region that shrinks by a cell a round, so the result is the
// one that whole-grid rounds give, without the cost of a dispatch for each. There a range is a mask of
// the columns (or rows) it spans, so the union of connected ranges is their bitwise or: 0 where the cell
// is not of that kind, all ones for LARGE. A LARGE range stays LARGE, so tiles that hold nothing else
// are written at once (scan looks for them first).
const BODY_ROUNDS = SMALL_BODY / 2, BODY_TILE = 12, BODY_WINDOW = BODY_TILE + 2 * BODY_ROUNDS;   // window + 2·BODY_ROUNDS ≤ 32 bits
const bodiesKernel = (bindings: Binding[], load: string, scan: string, unsettled: string, settled: string): Kernel => ({
  bindings, tile: BODY_TILE,
  src: BODIES + `
const R = ${BODY_ROUNDS}; const W = ${BODY_WINDOW}; const CELLS = ${BODY_WINDOW ** 2}; const THREADS = 256;
const ALL = 0xffffffffu;
var<workgroup> a: array<vec4u, CELLS>;   // columns and rows of the wax body, columns and rows of the pocket
var<workgroup> b: array<vec4u, CELLS>;
var<workgroup> kinds: atomic<u32>;
var<workgroup> seen: u32;
// a packed range as a mask whose lowest bit is column (or row) low, and back
fn toMask(r: f32, low: i32) -> u32 {
  let v = vec2i(unpackR(r)) - low;
  return ((2u << u32(v.y)) - 1u) & ~((1u << u32(v.x)) - 1u);
}
fn masks(r: vec2f, low: vec2i) -> vec2u {
  if (r.x < 0.0) { return vec2u(0u); }
  if (r.x == LARGE) { return vec2u(ALL); }
  return vec2u(toMask(r.x, low.x), toMask(r.y, low.y));
}
fn toRange(m: u32, low: i32) -> f32 { return packR(vec2f(f32(low + i32(firstTrailingBit(m))), f32(low + i32(firstLeadingBit(m))))); }
fn ranges(m: vec2u, low: vec2i) -> vec2f {
  if (m.x == 0u) { return vec2f(-1.0); }
  if (m.x == ALL) { return vec2f(LARGE); }
  return vec2f(toRange(m.x, low.x), toRange(m.y, low.y));
}
fn limited(own: vec2u, all: vec2u) -> vec2u {
  let wide = any(countOneBits(all) > vec2u(${SMALL_BODY}u));
  return select(select(all, vec2u(ALL), wide), vec2u(0u), own.x == 0u);
}
fn grown(k: i32, odd: bool) -> vec4u {
  var own: vec4u; var m: vec4u;
  if (odd) {
    own = b[k];
    m = own | b[k - 1] | b[k + 1] | b[k - W - 1] | b[k - W] | b[k - W + 1] | b[k + W - 1] | b[k + W] | b[k + W + 1];
  } else {
    own = a[k];
    m = own | a[k - 1] | a[k + 1] | a[k - W - 1] | a[k - W] | a[k - W + 1] | a[k + W - 1] | a[k + W] | a[k + W + 1];
  }
  return vec4u(limited(own.xy, m.xy), limited(own.zw, m.zw));
}
${load}
@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = i32(li); let nx = grid.nx;
  let org = vec2i(wg.xy) * ${BODY_TILE} - R; let low = org - R;
  let at = vec2i(t % ${BODY_TILE}, t / ${BODY_TILE}) + R; let c = org + at;   // this thread's cell of the tile, if any
  let mine = t < ${BODY_TILE ** 2} && c.x < nx && c.y < grid.ny; let o = c.x + c.y * nx;
  ${scan}
  workgroupBarrier();
  if (li == 0u) { seen = atomicLoad(&kinds); }
  let kind = workgroupUniformLoad(&seen);
  if (${unsettled}) {
    for (var k = t; k < CELLS; k += THREADS) {
      let q = org + vec2i(k % W, k / W);
      a[k] = vec4u(0u); b[k] = vec4u(0u);
      if (all(q >= vec2i(0)) && q.x < nx && q.y < grid.ny) { let r = loadCell(q); a[k] = vec4u(masks(r.xy, low), masks(r.zw, low)); }
    }
    workgroupBarrier();
    for (var s = 0; s < R; s++) {
      for (var k = t; k < CELLS; k += THREADS) {
        let x = k % W; let y = k / W;
        if (min(x, y) <= s || max(x, y) >= W - 1 - s) { continue; }
        let g = grown(k, (s & 1) == 1);
        if ((s & 1) == 1) { a[k] = g; } else { b[k] = g; }
      }
      workgroupBarrier();
    }
    if (mine) { let m = ${BODY_ROUNDS % 2 ? 'b' : 'a'}[at.x + at.y * W]; Rout[o] = vec4f(ranges(m.xy, low), ranges(m.zw, low)); }
  } else if (mine) { Rout[o] = ${settled}; }
}`,
});
// the first half, from the wax. In a tile of nothing but wax or nothing but liquid, and away from the
// walls, every range is SMALL_BODY wide after these rounds: LARGE
KERNELS.bodiesInit = bodiesKernel([['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['Rout', 'write4']], `
fn loadCell(c: vec2i) -> vec4f {
  let f = Fs[c.x + c.y * grid.nx];
  let wall = c.y == 0 || (params.wall.x < 0.5 && (c.x == 0 || c.x == grid.nx - 1 || c.y == grid.ny - 1));
  let r = select(vec2f(packR(vec2f(f32(c.x), f32(c.x))), packR(vec2f(f32(c.y), f32(c.y)))), vec2f(LARGE), wall);
  return vec4f(select(vec2f(-1.0), r, f > 0.01), select(vec2f(-1.0), r, f < 0.99));
}`, `
  var found = 0u;
  for (var k = t; k < CELLS; k += THREADS) {
    let q = org + vec2i(k % W, k / W);
    if (any(q < vec2i(0)) || q.x >= nx || q.y >= grid.ny) { found |= 4u; continue; }
    let f = Fs[q.x + q.y * nx];
    found |= select(0u, 1u, f > 0.01) | select(0u, 2u, f < 0.99);
  }
  atomicOr(&kinds, found);`, 'kind > 2u', 'select(vec4f(-1.0, -1.0, LARGE, LARGE), vec4f(LARGE, LARGE, -1.0, -1.0), kind == 1u)');
// the other half, from the first
KERNELS.bodiesStep = bodiesKernel([['grid', 'grid'], ['Rin', 'read4'], ['Rout', 'write4']], `
fn loadCell(c: vec2i) -> vec4f { return Rin[c.x + c.y * grid.nx]; }`, `
  if (mine) { let r = Rin[o]; if (smallBody(r.xy) || smallBody(r.zw)) { atomicOr(&kinds, 1u); } }`,
'kind == 1u', 'Rin[o]');

// the same a round per dispatch over the whole grid (see WebGPUSim.tiled)
KERNELS.bodiesInitGrid = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['Rout', 'write4']],
  src: BODIES + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  let f = Fs[o];
  let wall = c.y == 0 || (params.wall.x < 0.5 && (c.x == 0 || c.x == nx - 1 || c.y == ny - 1));
  let r = select(vec2f(packR(vec2f(f32(c.x), f32(c.x))), packR(vec2f(f32(c.y), f32(c.y)))), vec2f(LARGE), wall);
  Rout[o] = vec4f(select(vec2f(-1.0), r, f > 0.01), select(vec2f(-1.0), r, f < 0.99));`),
};
KERNELS.bodiesStepGrid = {
  bindings: [['grid', 'grid'], ['Rin', 'read4'], ['Rout', 'write4']],
  src: BODIES + `
fn grow(a: vec2f, b: vec2f) -> vec2f {
  var x = unpackR(a.x); var y = unpackR(a.y); let u = unpackR(b.x); let v = unpackR(b.y);
  x = vec2f(min(x.x, u.x), max(x.y, u.y)); y = vec2f(min(y.x, v.x), max(y.y, v.y));
  return select(vec2f(packR(x), packR(y)), vec2f(LARGE), x.y - x.x >= f32(${SMALL_BODY}) || y.y - y.x >= f32(${SMALL_BODY}));
}
` + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  var r = Rin[c.x + c.y * nx];
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let q = c + vec2i(dx, dy);
    if (any(q < vec2i(0)) || q.x >= nx || q.y >= ny) { continue; }
    let n = Rin[q.x + q.y * nx];
    if (r.x >= 0.0 && n.x >= 0.0) { let g = grow(r.xy, n.xy); r = vec4f(g, r.zw); }
    if (r.z >= 0.0 && n.z >= 0.0) { let g = grow(r.zw, n.zw); r = vec4f(r.xy, g); }
  } }
  Rout[c.x + c.y * nx] = r;`),
};

KERNELS.curvature = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['Ft', 'read'], ['Rs', 'read4'], ['Kout', 'write4']],
  src: CELL_AT + PLIC + BODIES + `
// cells beyond the walls hold liquid in proportion to the wetting, below the bottom wax (see the WebGL kernel)
var<private> floorWet: f32;   // the bottom's wetting near this cell (set first in main)
fn floorWetting(c: vec2i) -> f32 {   // none where another blob stands on the floor in the same column (see the WebGL kernel)
  if (c.y > 3) { return params.wax3.z; }
  var other = 0.0;
  for (var j = 0; j <= 2; j++) { other = max(other, Ft[c.x + j * grid.nx] - Fs[c.x + j * grid.nx]); }
  return params.wax3.z * (1.0 - clamp(other, 0.0, 1.0));
}
fn ghost(c: vec2i, f: f32) -> f32 { return select(f * (1.0 - params.wall.x), f + (1.0 - f) * floorWet, c.y < 0); }
fn Fc(c: vec2i) -> f32 {
  let f = clamp(cellAt(c), 0.0, 1.0);
  let inside = all(c >= vec2i(0)) && c.x < grid.nx && c.y < grid.ny;
  return select(ghost(c, f), f, inside);
}
fn youngs(q: vec2i) -> vec2f {
  let gx = (Fc(q+vec2i(1,1)) + 2.0*Fc(q+vec2i(1,0)) + Fc(q+vec2i(1,-1))) - (Fc(q+vec2i(-1,1)) + 2.0*Fc(q+vec2i(-1,0)) + Fc(q+vec2i(-1,-1)));
  let gy = (Fc(q+vec2i(1,1)) + 2.0*Fc(q+vec2i(0,1)) + Fc(q+vec2i(-1,1))) - (Fc(q+vec2i(1,-1)) + 2.0*Fc(q+vec2i(0,-1)) + Fc(q+vec2i(-1,-1)));
  return -vec2f(gx, gy);
}
// the middle of cell q's PLIC segment relative to the centre of cell c (xy, cell units) and its length (z); z = 0: none.
// Reads the field clamped at the walls, not Fc with its ghosts: with Fc, SwiftShader took minutes to compile this kernel.
fn segment(q: vec2i, c: vec2i) -> vec3f {
  let f = cellAt(q);
  if (f <= 1e-3 || f >= 1.0 - 1e-3 || any(q < vec2i(0)) || q.x >= grid.nx || q.y >= grid.ny) { return vec3f(0.0); }
  let gx = (cellAt(q+vec2i(1,1)) + 2.0*cellAt(q+vec2i(1,0)) + cellAt(q+vec2i(1,-1))) - (cellAt(q+vec2i(-1,1)) + 2.0*cellAt(q+vec2i(-1,0)) + cellAt(q+vec2i(-1,-1)));
  let gy = (cellAt(q+vec2i(1,1)) + 2.0*cellAt(q+vec2i(0,1)) + cellAt(q+vec2i(-1,1))) - (cellAt(q+vec2i(1,-1)) + 2.0*cellAt(q+vec2i(0,-1)) + cellAt(q+vec2i(-1,-1)));
  var m = -vec2f(gx, gy); let s = abs(m.x) + abs(m.y);
  if (s < 1e-9) { return vec3f(0.0); }
  m = m / s;
  let m1 = abs(m.x); let m2 = abs(m.y); let a = lineConstant(m1, m2, f);
  var r: vec2f; var len: f32;
  if (m1 < 1e-6) { r = vec2f(0.5, a / m2); len = 1.0; }
  else if (m2 < 1e-6) { r = vec2f(a / m1, 0.5); len = 1.0; }
  else {
    let x0 = max(0.0, (a - m2) / m1); let x1 = min(1.0, a / m1); let xm = 0.5 * (x0 + x1);
    r = vec2f(xm, (a - m1 * xm) / m2); len = (x1 - x0) * sqrt(1.0 + m1 * m1 / (m2 * m2));
  }
  let p = vec2f(select(r.x, 1.0 - r.x, m.x < 0.0), select(r.y, 1.0 - r.y, m.y < 0.0)) + vec2f(q - c) - 0.5;
  return vec3f(p, len);
}
// the same for wax against wetted side glass or cap: the cell's face on the wall (see the WebGL kernel)
fn glassSegment(q: vec2i, c: vec2i) -> vec3f {
  let wet = params.wall.x;
  if (wet <= 0.0 || cellAt(q) < 0.5 || any(q < vec2i(0)) || q.x >= grid.nx || q.y >= grid.ny) { return vec3f(0.0); }
  var p: vec2f;
  if (q.x == 0) { p = vec2f(-0.5, 0.0); } else if (q.x == grid.nx - 1) { p = vec2f(0.5, 0.0); }
  else if (q.y == grid.ny - 1) { p = vec2f(0.0, 0.5); } else { return vec3f(0.0); }
  return vec3f(p + vec2f(q - c), wet);
}
fn idxR(c: vec2i) -> i32 { let q = clamp(c, vec2i(0), vec2i(grid.nx - 1, grid.ny - 1)); return q.x + q.y * grid.nx; }
// curvature at c of a small body from a circle fitted to the nearby PLIC segments (see the WebGL kernel); 0: none fits
fn fittedCurvature(c: vec2i, m: vec2f, h: f32, body: vec2f, wax: bool) -> f32 {
  var S1 = 0.0; var Sx = 0.0; var Sy = 0.0; var Sxx = 0.0; var Sxy = 0.0; var Syy = 0.0; var Sz = 0.0; var Sxz = 0.0; var Syz = 0.0;
  var n = 0;
  // (only over the body's own cells; fixed bounds would also be unrolled, which made the shader so large
  // that SwiftShader took minutes over it)
  let R = ${SMALL_FIT}; let box = bodyBox(body, c, R, 0);
  for (var qy = box.y; qy <= box.w; qy++) { for (var qx = box.x; qx <= box.z; qx++) {
    let q = vec2i(qx, qy);
    let bq = Rs[idxR(q)];
    if (any(select(bq.zw, bq.xy, wax) != body)) { continue; }   // only this body's own interface
    var sg = segment(q, c);
    if (sg.z <= 0.0 && wax) { sg = glassSegment(q, c); }
    if (sg.z <= 0.0) { continue; }
    let p = sg.xy; let z = dot(p, p);
    let t = max(0.0, 1.0 - z / f32(R * R));
    let w = sg.z * exp(-z / (2.0 * ${SMALL_FIT_SIGMA} * ${SMALL_FIT_SIGMA})) * t * t;
    if (w <= 0.0) { continue; }
    S1 += w; Sx += w * p.x; Sy += w * p.y; Sxx += w * p.x * p.x; Sxy += w * p.x * p.y; Syy += w * p.y * p.y;
    Sz += w * z; Sxz += w * p.x * z; Syz += w * p.y * z; n++;
  } }
  if (n < 3) { return 0.0; }
  let mean = vec2f(Sx, Sy) / S1;
  let cxx = Sxx / S1 - mean.x * mean.x; let cxy = Sxy / S1 - mean.x * mean.y; let cyy = Syy / S1 - mean.y * mean.y;
  let zm = Sz / S1; let cxz = Sxz / S1 - mean.x * zm; let cyz = Syz / S1 - mean.y * zm;
  let det = cxx * cyy - cxy * cxy;
  if (det < 1e-6 * (cxx + cyy) * (cxx + cyy)) { return 0.0; }
  let ctr = 0.5 * vec2f(cyy * cxz - cxy * cyz, cxx * cyz - cxy * cxz) / det;
  let R2 = dot(ctr, ctr) - 2.0 * dot(ctr, mean) + zm;
  if (!(R2 > 0.0)) { return 0.0; }
  return select(-1.0, 1.0, dot(ctr, m) < 0.0) / (h * sqrt(R2));
}
` + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  floorWet = floorWetting(c);
  var fmin = 1.0; var fmax = 0.0;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) { let f = Fc(c + vec2i(dx, dy)); fmin = min(fmin, f); fmax = max(fmax, f); } }
  if (fmax - fmin < 1e-4) { Kout[o] = vec4f(0.0); return; }
  // a body at most SMALL cells across, not standing on the floor: the curvature of a circle fitted to its
  // interface near this cell, or if none fits, of the circle of its area; decided per body (see the WebGL kernel)
  let S = ${SMALL_BODY};
  var body = vec4f(-1.0); var wax = false; var pocket = false;
  for (var k = 0; k < 9; k++) {
    let m = (k + 4) % 9;
    let b = Rs[idxR(c + vec2i(m % 3 - 1, m / 3 - 1))];
    if (!wax && smallBody(b.xy)) { body = b; wax = true; }
  }
  for (var k = 0; k < 9; k++) {
    let m = (k + 4) % 9;
    let b = Rs[idxR(c + vec2i(m % 3 - 1, m / 3 - 1))];
    if (!wax && !pocket && smallBody(b.zw)) { body = b; pocket = true; }
  }
  if (wax || pocket) {
    let id = select(body.zw, body.xy, wax);
    var A = 0.0;
    let box = bodyBox(id, c, S - 1, 0);
    for (var qy = box.y; qy <= box.w; qy++) { for (var qx = box.x; qx <= box.z; qx++) {
      let q = vec2i(qx, qy);
      let bq = Rs[q.x + q.y * nx];
      let f = clamp(Fs[q.x + q.y * nx], 0.0, 1.0);
      if (all(select(bq.zw, bq.xy, wax) == id)) { A += select(1.0 - f, f, wax); }
    } }
    if (A > 0.5) {
      var k = select(-1.0, 1.0, wax) / (h * sqrt(A / 3.14159265));
      if (${SMALL_FIT} > 0) { let kf = fittedCurvature(c, youngs(c), h, id, wax); if (kf != 0.0) { k = kf; } }
      // y, z: the body's ranges + 1, for curvatureFill (which sets them back to 1); w: 1 wax, 2 pocket
      Kout[o] = vec4f(clamp(k, -1.0 / h, 1.0 / h), id + 1.0, select(2.0, 1.0, wax)); return;
    }
  }
  let gx = (Fc(c+vec2i(1,1)) + 2.0*Fc(c+vec2i(1,0)) + Fc(c+vec2i(1,-1))) - (Fc(c+vec2i(-1,1)) + 2.0*Fc(c+vec2i(-1,0)) + Fc(c+vec2i(-1,-1)));
  let gy = (Fc(c+vec2i(1,1)) + 2.0*Fc(c+vec2i(0,1)) + Fc(c+vec2i(-1,1))) - (Fc(c+vec2i(1,-1)) + 2.0*Fc(c+vec2i(0,-1)) + Fc(c+vec2i(-1,-1)));
  let vertical = abs(gy) >= abs(gx);
  let ea = select(vec2i(1, 0), vec2i(0, 1), vertical);
  let eb = select(vec2i(0, 1), vec2i(1, 0), vertical);
  let g = select(gx, gy, vertical);
  let lowEnd = select(0.0, 1.0, g < 0.0);
  var hs = array<f32, 3>(0.0, 0.0, 0.0); var ok = true;
  for (var k = -1; k <= 1; k++) {
    var s = 0.0;
    for (var l = -3; l <= 3; l++) { s += Fc(c + k * eb + l * ea); }
    hs[k + 1] = s;
    let fa = Fc(c + k * eb - 3 * ea); let fb = Fc(c + k * eb + 3 * ea);
    if (abs(fa - lowEnd) > 0.02 || abs(fb - (1.0 - lowEnd)) > 0.02) { ok = false; }
  }
  var kappa: f32;
  if (ok) {
    let hp = 0.5 * (hs[2] - hs[0]); let hpp = hs[2] - 2.0 * hs[1] + hs[0];
    kappa = -hpp / (h * pow(1.0 + hp * hp, 1.5));
  } else {
    var nn: array<vec2f, 4>; var q = 0;
    for (var cy = 0; cy <= 1; cy++) { for (var cx = 0; cx <= 1; cx++) {
      let b = c + vec2i(cx - 1, cy - 1);
      let f00 = Fc(b); let f10 = Fc(b + vec2i(1, 0)); let f01 = Fc(b + vec2i(0, 1)); let f11 = Fc(b + vec2i(1, 1));
      let g2 = vec2f((f10 + f11) - (f00 + f01), (f01 + f11) - (f00 + f10));
      nn[q] = g2 / max(length(g2), 1e-8); q++;
    } }
    kappa = -(0.5 * (nn[3].x + nn[1].x - nn[2].x - nn[0].x) + 0.5 * (nn[3].y + nn[2].y - nn[1].y - nn[0].y)) / h;
    kappa = clamp(kappa, -1.0 / h, 1.0 / h);
  }
  Kout[o] = vec4f(kappa, select(0.02, 1.0, ok), select(0.0, 1.0, ok), 0.0);`),
};
KERNELS.curvatureFill = {
  // and on a small body (K.w > 0) takes out the part of the fitted curvature that pushes it as a whole (see the WebGL kernel)
  bindings: [['grid', 'grid'], ['Kin', 'read4'], ['Fs', 'read'], ['Kout', 'write4']],
  src: CELL_AT + BODIES + `
fn gradF(q: vec2i) -> vec2f { return 0.5 * vec2f(cellAt(q + vec2i(1, 0)) - cellAt(q - vec2i(1, 0)), cellAt(q + vec2i(0, 1)) - cellAt(q - vec2i(0, 1))); }
` + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  var k = Kin[o];
  if (k.w > 0.0) {
    var r = vec2f(0.0); var mxx = 0.0; var mxy = 0.0; var myy = 0.0;
    let box = bodyBox(k.yz - 1.0, c, ${SMALL_BODY}, 1);   // the curvature is set one cell around the body too
    for (var qy = box.y; qy <= box.w; qy++) { for (var qx = box.x; qx <= box.z; qx++) {
      let q = vec2i(qx, qy);
      if (any(q < vec2i(0)) || q.x >= nx || q.y >= ny) { continue; }
      let kk = Kin[q.x + q.y * nx];
      if (kk.w != k.w || any(kk.yz != k.yz)) { continue; }   // this body only
      let g = gradF(q); let gl = length(g);
      if (gl < 1e-6) { continue; }
      r += kk.x * g; mxx += g.x * g.x / gl; mxy += g.x * g.y / gl; myy += g.y * g.y / gl;
    } }
    let det = mxx * myy - mxy * mxy;
    let g = gradF(c); let gl = length(g);
    if (det > 1e-12 && gl > 1e-6) {
      var b = vec2f(myy * r.x - mxy * r.y, mxx * r.y - mxy * r.x) / det;
      let x = unpackR(k.y - 1.0); let y = unpackR(k.z - 1.0);
      let side = x.x == 0.0 || x.y == f32(nx - 1); let lid = y.x == 0.0 || y.y == f32(ny - 1);
      if (side) { b = vec2f(0.0, select(r.y / myy, 0.0, lid)); } else if (lid) { b = vec2f(r.x / mxx, 0.0); }
      k.x -= dot(b, g / gl);
    }
    Kout[o] = vec4f(k.x, 1.0, 1.0, k.w); return;
  }
  if (k.y == 0.0 || k.z > 0.0) { Kout[o] = k; return; }
  var s = 0.0; var w = 0.0;
  for (var dy = -2; dy <= 2; dy++) { for (var dx = -2; dx <= 2; dx++) {
    let q = clamp(c + vec2i(dx, dy), vec2i(0), vec2i(nx - 1, ny - 1));
    let kk = Kin[q.x + q.y * nx];
    if (kk.z > 0.0) { let ww = 1.0 / f32(1 + dx * dx + dy * dy); s += ww * kk.x; w += ww; }
  } }
  Kout[o] = select(k, vec4f(s / w, 0.5, 0.0, 0.0), w > 0.0);`),
};

// ---------- momentum ----------
// density of a cell with wax fraction F at temperature T, and the same minus the reference density
const DENSITY_T = `
fn density(F0: f32, T: f32) -> f32 {
  let F = clamp(F0, 0.0, 1.0); let dT = T - params.buoy.z;
  return F * params.rho1 * (1.0 - params.buoy.x * dT + params.buoy.w * (1.0 - moltenW(T))) + (1.0 - F) * params.rho2 * (1.0 - params.buoy.y * dT);
}
fn densityDev(F0: f32, T: f32) -> f32 {
  let F = clamp(F0, 0.0, 1.0); let dT = T - params.buoy.z;
  return F * (params.dev.x - params.rho1 * params.buoy.x * dT + params.rho1 * params.buoy.w * (1.0 - moltenW(T))) + (1.0 - F) * (params.dev.y - params.rho2 * params.buoy.y * dT);
}`;
// wax behaviour: see the WebGL kernels
const WAX = `
fn moltenW(T: f32) -> f32 { return clamp((T - params.wax.x) / (params.wax.y - params.wax.x), 0.0, 1.0); }
fn drag(F: f32, T: f32) -> f32 { let fl = moltenW(T); return clamp(F, 0.0, 1.0) * params.wax.w * (1.0 - fl) * (1.0 - fl) / (fl * fl * fl + params.wax2.x); }
fn viscosity(F0: f32, T: f32) -> f32 {
  let F = clamp(F0, 0.0, 1.0);
  return F * params.mu1 * exp(-params.wax2.z * (max(T, params.wax.y) - params.wax2.y)) + (1.0 - F) * params.mu2 * exp(-params.wax2.w * (T - params.wax2.y));
}
fn sigmaAt(T: f32) -> f32 { return params.sigma * max(1.0 - params.wax3.x * (T - params.wax2.y), 0.1); }`;
const MOMENTUM_COMMON = CELL_AT + TEMP_AT + DENSITY_T + WAX + `
fn muCell(i: i32, j: i32) -> f32 { return viscosity(cellAt(vec2i(i, j)), tAt(vec2i(i, j))); }
fn muCorner(i: i32, j: i32) -> f32 { return 4.0 / (1.0 / muCell(i-1, j-1) + 1.0 / muCell(i, j-1) + 1.0 / muCell(i-1, j) + 1.0 / muCell(i, j)); }
fn Ug(i0: i32, j0: i32) -> f32 { var i = i0; var j = j0; var s = 1.0; let nx = grid.nx; let ny = grid.ny;
  if (i < 0) { i = -i; s = -s; } else if (i > nx) { i = 2 * nx - i; s = -s; }
  if (j < 0) { j = -1 - j; s = -s; } else if (j > ny - 1) { j = 2 * ny - 1 - j; s = -s; }
  i = clamp(i, 0, nx); j = clamp(j, 0, ny - 1);
  return s * U[i + j * (nx + 1)]; }
fn Vg(i0: i32, j0: i32) -> f32 { var i = i0; var j = j0; var s = 1.0; let nx = grid.nx; let ny = grid.ny;
  if (j < 0) { j = -j; s = -s; } else if (j > ny) { j = 2 * ny - j; s = -s; }
  if (i < 0) { i = -1 - i; s = -s; } else if (i > nx - 1) { i = 2 * nx - 1 - i; s = -s; }
  i = clamp(i, 0, nx - 1); j = clamp(j, 0, ny);
  return s * V[i + j * nx]; }
fn tauxy(i: i32, j: i32) -> f32 { return muCorner(i, j) * ((Ug(i, j) - Ug(i, j - 1)) + (Vg(i, j) - Vg(i - 1, j))) / grid.h; }
fn upwind3(um2: f32, um1: f32, u0: f32, up1: f32, up2: f32, a: f32) -> f32 {
  return select(a * (-up2 + 6.0 * up1 - 3.0 * u0 - 2.0 * um1) / 6.0, a * (2.0 * up1 + 3.0 * u0 - 6.0 * um1 + um2) / 6.0, a > 0.0);
}
fn faceCurvature(ka: vec4f, kb: vec4f) -> f32 { let w = ka.y + kb.y; return select(0.0, (ka.x * ka.y + kb.x * kb.y) / w, w > 0.0); }
`;
const MOMENTUM_BINDINGS: Binding[] = [['grid', 'grid'], ['params', 'params'], ['variant', 'variant'],
  ['U', 'read'], ['V', 'read'], ['Fs', 'read'], ['K', 'read4'], ['P', 'read'], ['Ts', 'read']];

const MOMENTUM_U = `
  if (c.x > nx || c.y >= ny) { return; }
  let i = c.x; let j = c.y; let o = i + j * (nx + 1);
  if (i == 0 || i == nx) { Uout[o] = 0.0; return; }
  let S = params.stage[variant.stage];
  let dt = params.dt;
  let u0 = Ug(i, j);
  let vbar = 0.25 * (Vg(i-1, j) + Vg(i, j) + Vg(i-1, j+1) + Vg(i, j+1));
  let adv = (upwind3(Ug(i-2,j), Ug(i-1,j), u0, Ug(i+1,j), Ug(i+2,j), u0) + upwind3(Ug(i,j-2), Ug(i,j-1), u0, Ug(i,j+1), Ug(i,j+2), vbar)) / h;
  let Fl = cellAt(vec2i(i-1, j)); let Fr = cellAt(vec2i(i, j)); let Tl = tAt(vec2i(i-1, j)); let Tr = tAt(vec2i(i, j));
  let rho = 0.5 * (density(Fl, Tl) + density(Fr, Tr));
  let txr = 2.0 * muCell(i, j) * (Ug(i+1, j) - u0) / h; let txl = 2.0 * muCell(i-1, j) * (u0 - Ug(i-1, j)) / h;
  let visc = ((txr - txl) + (tauxy(i, j+1) - tauxy(i, j))) / (h * rho);
  let kf = faceCurvature(K[(i-1) + j * nx], K[i + j * nx]);
  var tension = sigmaAt(0.5 * (Tl + Tr)) * kf * (Fr - Fl) / (h * rho);
  // the liquid film on the side glass (see the WebGL kernel)
  if (i == 1) { tension += params.wax3.y * sigmaAt(Tl) * clamp(Fl, 0.0, 1.0) / (h * h * rho); }
  if (i == nx - 1) { tension -= params.wax3.y * sigmaAt(Tr) * clamp(Fr, 0.0, 1.0) / (h * h * rho); }
  let D = dt * 0.5 * (drag(Fl, Tl) + drag(Fr, Tr));
  let r = vec2f(f32(i) * h, (f32(j) + 0.5) * h) - grid.pivot;
  let body = 0.5 * (densityDev(Fl, Tl) + densityDev(Fr, Tr)) / rho * S.gEff.x + S.alpha * r.y + S.omega * S.omega * r.x + 2.0 * S.omega * vbar;
  let gradP = (P[i + j * nx] - P[(i-1) + j * nx]) / (h * (rho + D));
  let rhs = -params.advect * adv + visc + tension + body;
  Uout[o] = (S.wOld * Ubase[o] + S.wNew * (u0 + dt * rhs)) * rho / (rho + D) - S.dtProj * gradP;`;
const MOMENTUM_V = `
  if (c.x >= nx || c.y > ny) { return; }
  let i = c.x; let j = c.y; let o = i + j * nx;
  if (j == 0 || j == ny) { Vout[o] = 0.0; return; }
  let S = params.stage[variant.stage];
  let dt = params.dt;
  let v0 = Vg(i, j);
  let ubar = 0.25 * (Ug(i, j-1) + Ug(i+1, j-1) + Ug(i, j) + Ug(i+1, j));
  let adv = (upwind3(Vg(i-2,j), Vg(i-1,j), v0, Vg(i+1,j), Vg(i+2,j), ubar) + upwind3(Vg(i,j-2), Vg(i,j-1), v0, Vg(i,j+1), Vg(i,j+2), v0)) / h;
  let Fb = cellAt(vec2i(i, j-1)); let Ft = cellAt(vec2i(i, j)); let Tb = tAt(vec2i(i, j-1)); let Tt = tAt(vec2i(i, j));
  let rho = 0.5 * (density(Fb, Tb) + density(Ft, Tt));
  let tyt = 2.0 * muCell(i, j) * (Vg(i, j+1) - v0) / h; let tyb = 2.0 * muCell(i, j-1) * (v0 - Vg(i, j-1)) / h;
  let visc = ((tyt - tyb) + (tauxy(i+1, j) - tauxy(i, j))) / (h * rho);
  let kf = faceCurvature(K[i + (j-1) * nx], K[i + j * nx]);
  let tension = sigmaAt(0.5 * (Tb + Tt)) * kf * (Ft - Fb) / (h * rho);
  let D = dt * 0.5 * (drag(Fb, Tb) + drag(Ft, Tt));
  let r = vec2f((f32(i) + 0.5) * h, f32(j) * h) - grid.pivot;
  let body = 0.5 * (densityDev(Fb, Tb) + densityDev(Ft, Tt)) / rho * S.gEff.y - S.alpha * r.x + S.omega * S.omega * r.y - 2.0 * S.omega * ubar;
  let gradP = (P[i + j * nx] - P[i + (j-1) * nx]) / (h * (rho + D));
  let rhs = -params.advect * adv + visc + tension + body;
  Vout[o] = (S.wOld * Vbase[o] + S.wNew * (v0 + dt * rhs)) * rho / (rho + D) - S.dtProj * gradP;`;
KERNELS.momentumU = { bindings: [...MOMENTUM_BINDINGS, ['Ubase', 'read'], ['Uout', 'write']], src: MOMENTUM_COMMON + onGrid(MOMENTUM_U) };
KERNELS.momentumV = { bindings: [...MOMENTUM_BINDINGS, ['Vbase', 'read'], ['Vout', 'write']], src: MOMENTUM_COMMON + onGrid(MOMENTUM_V) };
// both components in one dispatch over (nx + 1) × (ny + 1); needs 10 storage buffers, so only
// where the device allows more than WebGPU's guaranteed 8 (the separate kernels need 8)
KERNELS.momentum = {
  bindings: [...MOMENTUM_BINDINGS, ['Ubase', 'read'], ['Uout', 'write'], ['Vbase', 'read'], ['Vout', 'write']],
  src: MOMENTUM_COMMON + fusedOnGrid([MOMENTUM_U, MOMENTUM_V]),
};
// blobs: the summed tension of the colours (KERNELS.tension) in place of the single field's
const blobBody = (src: string, kf: string, tension: string, comp: number) => {
  if (!src.includes(kf) || !src.includes(tension)) throw new Error('blobBody: kernel changed');
  return src.replace(kf, '').replace(tension, `var tension = Ten[2 * (i + j * (nx + 1)) + ${comp}] / rho;`);
};
const MOMENTUM_U_BLOBS = blobBody(MOMENTUM_U, 'let kf = faceCurvature(K[(i-1) + j * nx], K[i + j * nx]);',
  'var tension = sigmaAt(0.5 * (Tl + Tr)) * kf * (Fr - Fl) / (h * rho);', 0);
const MOMENTUM_V_BLOBS = blobBody(MOMENTUM_V, 'let kf = faceCurvature(K[i + (j-1) * nx], K[i + j * nx]);',
  'let tension = sigmaAt(0.5 * (Tb + Tt)) * kf * (Ft - Fb) / (h * rho);', 1);
const BLOB_BINDINGS = MOMENTUM_BINDINGS.map(b => (b[0] === 'K' ? ['Ten', 'read'] : b) as Binding);
KERNELS.momentumUBlobs = { bindings: [...BLOB_BINDINGS, ['Ubase', 'read'], ['Uout', 'write']], src: MOMENTUM_COMMON + onGrid(MOMENTUM_U_BLOBS) };
KERNELS.momentumVBlobs = { bindings: [...BLOB_BINDINGS, ['Vbase', 'read'], ['Vout', 'write']], src: MOMENTUM_COMMON + onGrid(MOMENTUM_V_BLOBS) };
KERNELS.momentumBlobs = {
  bindings: [...BLOB_BINDINGS, ['Ubase', 'read'], ['Uout', 'write'], ['Vbase', 'read'], ['Vout', 'write']],
  src: MOMENTUM_COMMON + fusedOnGrid([MOMENTUM_U_BLOBS, MOMENTUM_V_BLOBS]),
};

// ---------- blobs (blobs.ts; see the WebGL kernels) ----------
KERNELS.sumColours = {
  bindings: [['grid', 'grid'], ['C0', 'read'], ['C1', 'read'], ['C2', 'read'], ['C3', 'read'], ['Fout', 'write']],
  src: onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  let a = C0[o]; let b = C1[o]; let d = C2[o]; let e = C3[o];
  Fout[o] = max(max(max(a, b), max(d, e)), min(((a + b) + d) + e, 1.0));`),
};
// one colour's surface tension on the faces, added to Ten (variant.zeroGuess = 1: the first colour,
// which overwrites; variant.color = 1: the wax as a whole, where the films have opened; Film:
// BlobTracker.film, params.wax3.w: the time since it was set); Ten holds (x face, y face) for each node of (nx + 1) × (ny + 1)
KERNELS.tension = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['variant', 'variant'], ['Cs', 'read'], ['Ks', 'read4'], ['Ts', 'read'], ['Film', 'read'], ['Ten', 'write']],
  src: `
fn sigmaAt(T: f32) -> f32 { return params.sigma * max(1.0 - params.wax3.x * (T - params.wax2.y), 0.1); }
fn faceCurvature(ka: vec4f, kb: vec4f) -> f32 { let w = ka.y + kb.y; return select(0.0, (ka.x * ka.y + kb.x * kb.y) / w, w > 0.0); }
fn term(a: i32, b: i32) -> f32 {
  let open = min(Film[2 * a], Film[2 * b]) <= params.wax3.w;
  if (open != (variant.color == 1)) { return 0.0; }
  return sigmaAt(0.5 * (Ts[a] + Ts[b])) * faceCurvature(Ks[a], Ks[b]) * (Cs[b] - Cs[a]) / grid.h;
}
` + onGrid(`
  if (c.x > nx || c.y > ny) { return; }
  let o = c.x + c.y * (nx + 1); let q = c.x + c.y * nx;
  var s = select(vec2f(Ten[2 * o], Ten[2 * o + 1]), vec2f(0.0), variant.zeroGuess == 1);
  if (c.x > 0 && c.x < nx && c.y < ny) { s.x += term(q - 1, q); }
  if (c.y > 0 && c.y < ny && c.x < nx) { s.y += term(q - nx, q); }
  Ten[2 * o] = s.x; Ten[2 * o + 1] = s.y;`),
};

// the stress of the films between blobs, added to Ten (see the WebGL kernel)
KERNELS.filmStress = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['U', 'read'], ['V', 'read'], ['Fs', 'read'], ['Ts', 'read'], ['Film', 'read'], ['Ten', 'write']],
  src: WAX + `
const STIFF = 0.3;
fn extra(c: vec2i) -> f32 {
  if (c.x < 0 || c.y < 0 || c.x >= grid.nx || c.y >= grid.ny) { return 0.0; }
  let o = c.x + c.y * grid.nx; let drained = Film[2 * o + 1];
  if (drained <= 0.0 || Film[2 * o] <= params.wax3.w) { return 0.0; }
  return min(params.dev.z * drained / STIFF, 1.0) * max(viscosity(1.0, Ts[o]) - viscosity(Fs[o], Ts[o]), 0.0);
}
fn Uf(c0: vec2i) -> f32 { let c = clamp(c0, vec2i(0), vec2i(grid.nx, grid.ny - 1)); return U[c.x + c.y * (grid.nx + 1)]; }
fn Vf(c0: vec2i) -> f32 { let c = clamp(c0, vec2i(0), vec2i(grid.nx - 1, grid.ny)); return V[c.x + c.y * grid.nx]; }
const X = vec2i(1, 0); const Y = vec2i(0, 1);
fn normalX(c: vec2i) -> f32 { return 2.0 * extra(c) * (Uf(c + X) - Uf(c)) / grid.h; }
fn normalY(c: vec2i) -> f32 { return 2.0 * extra(c) * (Vf(c + Y) - Vf(c)) / grid.h; }
fn shear(c: vec2i) -> f32 { return 0.25 * (extra(c) + extra(c - X) + extra(c - Y) + extra(c - X - Y)) * ((Uf(c) - Uf(c - Y)) + (Vf(c) - Vf(c - X))) / grid.h; }
` + onGrid(`
  if (c.x > nx || c.y > ny) { return; }
  let o = c.x + c.y * (nx + 1);
  if (c.x > 0 && c.x < nx && c.y < ny) { Ten[2 * o] += (normalX(c) - normalX(c - X) + shear(c + Y) - shear(c)) / h; }
  if (c.y > 0 && c.y < ny && c.x < nx) { Ten[2 * o + 1] += (normalY(c) - normalY(c - Y) + shear(c + X) - shear(c)) / h; }`),
};

// ---------- pressure projection and multigrid ----------
KERNELS.beta = {       // β on the x and y faces, one dispatch over (nx + 1) × (ny + 1)
  bindings: [['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['Ts', 'read'], ['BetaX', 'write'], ['BetaY', 'write']],
  src: CELL_AT + TEMP_AT + DENSITY_T + WAX + `
fn coef(c: vec2i) -> f32 { let F = cellAt(c); let T = tAt(c); return density(F, T) + params.dt * drag(F, T); }
` + fusedOnGrid([`
  if (c.x > nx || c.y >= ny) { return; }
  let o = c.x + c.y * (nx + 1);
  if (c.x == 0 || c.x == nx) { BetaX[o] = 0.0; return; }
  BetaX[o] = 2.0 / (coef(c - vec2i(1, 0)) + coef(c));`, `
  if (c.x >= nx || c.y > ny) { return; }
  let o = c.x + c.y * nx;
  if (c.y == 0 || c.y == ny) { BetaY[o] = 0.0; return; }
  BetaY[o] = 2.0 / (coef(c - vec2i(0, 1)) + coef(c));`]),
};
// dispatched over (w + 1) × (h + 1) with the coarse level's uniforms; the fine level is twice as large
KERNELS.coarsenBeta = {
  bindings: [['lvl', 'level'], ['FineX', 'read'], ['FineY', 'read'], ['BetaX', 'write'], ['BetaY', 'write']],
  src: fusedOnLevel([`
  if (c.x > w || c.y >= hh) { return; }
  let wf = 2 * w;
  BetaX[c.x + c.y * (w + 1)] = 0.5 * (FineX[2 * c.x + 2 * c.y * (wf + 1)] + FineX[2 * c.x + (2 * c.y + 1) * (wf + 1)]);`, `
  if (c.x >= w || c.y > hh) { return; }
  let wf = 2 * w;
  BetaY[c.x + c.y * w] = 0.5 * (FineY[2 * c.x + 2 * c.y * wf] + FineY[2 * c.x + 1 + 2 * c.y * wf]);`]),
};
KERNELS.divergence = {
  bindings: [['grid', 'grid'], ['U', 'read'], ['V', 'read'], ['Rhs', 'write']],
  src: onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx; let ou = c.x + c.y * (nx + 1);
  Rhs[o] = (U[ou + 1] - U[ou] + V[o + nx] - V[o]) / h;`),
};
// returns (weighted sum of the neighbours, sum of the weights)
const STENCIL = `
fn phiAt(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(lvl.nx - 1, lvl.ny - 1)); return Phi[q.x + q.y * lvl.nx]; }
fn stencil(c: vec2i) -> vec2f {
  let w = lvl.nx;
  let bw = Bx[c.x + c.y * (w + 1)]; let be = Bx[c.x + 1 + c.y * (w + 1)];
  let bs = By[c.x + c.y * w]; let bn = By[c.x + (c.y + 1) * w];
  let s = bw * phiAt(c - vec2i(1, 0)) + be * phiAt(c + vec2i(1, 0)) + bs * phiAt(c - vec2i(0, 1)) + bn * phiAt(c + vec2i(0, 1));
  return vec2f(s, bw + be + bs + bn);
}`;
// in-place half sweep of red-black Gauss–Seidel; with zeroGuess the other colour is set to 0
KERNELS.smooth = {
  bindings: [['lvl', 'level'], ['variant', 'variant'], ['Phi', 'write'], ['Rhs', 'read'], ['Bx', 'read'], ['By', 'read']],
  src: STENCIL + onLevel(`
  if (c.x >= w || c.y >= hh) { return; }
  let o = c.x + c.y * w;
  if (((c.x + c.y) & 1) != variant.color) { if (variant.zeroGuess == 1) { Phi[o] = 0.0; } return; }
  let sd = stencil(c);
  let s = select(sd.x, 0.0, variant.zeroGuess == 1);
  Phi[o] = (s - hl * hl * Rhs[o]) / sd.y;`),
};
// The two legs of a V-cycle, one dispatch per level each: smoothDown smooths and averages the residual
// onto the coarse level, smoothUp adds the coarse level's correction and smooths. Each workgroup copies
// its 16×16 cells and MG_HALO more on every side into shared memory and does all SMOOTH_SWEEPS red-black
// sweeps there, in a region that shrinks by a cell per half sweep. The arithmetic and the result are
// those of sweeps over the whole grid; those took a dispatch per half sweep, which on small levels cost
// far more than the work in them. φ is read from Phi and written to PhiOut, as neighbours read it too.
const MG_TILE = 16, MG_HALO = 2 * SMOOTH_SWEEPS + 1, MG_WINDOW = MG_TILE + 2 * MG_HALO;
const tiledSmoother = (bindings: Binding[], functions: string, load: string, finish: string): Kernel => ({
  tile: MG_TILE,
  bindings: [['lvl', 'level'], ...bindings, ['Rhs', 'read'], ['Bx', 'read'], ['By', 'read'], ['PhiOut', 'write']],
  src: `
const W = ${MG_WINDOW}; const CELLS = ${MG_WINDOW ** 2}; const THREADS = ${MG_TILE ** 2};
var<workgroup> x: array<f32, CELLS>;
var<workgroup> d: array<f32, CELLS>;    // h²·right-hand side
var<workgroup> bw: array<f32, CELLS>;   // β on the left and the lower face of each cell
var<workgroup> bs: array<f32, CELLS>;
fn inside(c: vec2i) -> bool { return all(c >= vec2i(0)) && c.x < lvl.nx && c.y < lvl.ny; }
// (weighted sum of the neighbours, sum of the weights); β is 0 on the walls, so nothing outside counts
fn stencil(k: i32) -> vec2f {
  let w = bw[k]; let e = bw[k + 1]; let s = bs[k]; let n = bs[k + W];
  return vec2f(w * x[k - 1] + e * x[k + 1] + s * x[k - W] + n * x[k + W], w + e + s + n);
}
${functions}
@compute @workgroup_size(${MG_TILE}, ${MG_TILE})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let org = vec2i(wg.xy) * ${MG_TILE} - ${MG_HALO}; let w = lvl.nx; let h2 = lvl.h * lvl.h;
  for (var k = i32(li); k < CELLS; k += THREADS) {
    let c = org + vec2i(k % W, k / W); let o = c.x + c.y * w;
    let row = c.y >= 0 && c.y < lvl.ny; let column = c.x >= 0 && c.x < w;
    bw[k] = 0.0; bs[k] = 0.0; x[k] = 0.0; d[k] = 0.0;
    if (row && c.x >= 0 && c.x <= w) { bw[k] = Bx[o + c.y]; }
    if (column && c.y >= 0 && c.y <= lvl.ny) { bs[k] = By[o]; }
    if (row && column) { d[k] = h2 * Rhs[o]; x[k] = ${load}; }
  }
  workgroupBarrier();
  for (var s = 0; s < ${2 * SMOOTH_SWEEPS}; s++) {
    for (var k = i32(li); k < CELLS; k += THREADS) {
      let p = vec2i(k % W, k / W); let c = org + p;
      if (((c.x + c.y) & 1) != (s & 1) || min(p.x, p.y) <= s || max(p.x, p.y) >= W - 1 - s || !inside(c)) { continue; }
      let sd = stencil(k);
      x[k] = (sd.x - d[k]) / sd.y;
    }
    workgroupBarrier();
  }
  let p = vec2i(lid.xy) + ${MG_HALO}; let c = org + p; let k = p.x + p.y * W;
  if (!inside(c)) { return; }
  PhiOut[c.x + c.y * w] = x[k];
  ${finish}
}`,
});
// variant.zeroGuess = 1: φ starts at 0
KERNELS.smoothDown = tiledSmoother([['variant', 'variant'], ['Phi', 'read'], ['RhsCoarse', 'write']], `
fn residual(k: i32) -> f32 { let sd = stencil(k); return (d[k] - (sd.x - sd.y * x[k])) / (lvl.h * lvl.h); }`,
'select(Phi[o], 0.0, variant.zeroGuess == 1)', `
  if (((c.x | c.y) & 1) != 0) { return; }
  let cc = c / 2;   // levels with a coarser one are even
  RhsCoarse[cc.x + cc.y * lvl.coarseNx] = 0.25 * (residual(k) + residual(k + 1) + residual(k + W) + residual(k + W + 1));`);
KERNELS.smoothUp = tiledSmoother([['Phi', 'read'], ['Coarse', 'read']], `
fn E(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(lvl.coarseNx - 1, lvl.coarseNy - 1)); return Coarse[q.x + q.y * lvl.coarseNx]; }
fn correction(c: vec2i) -> f32 {
  let I = c / 2; let s = vec2i(select(1, -1, (c.x & 1) == 0), select(1, -1, (c.y & 1) == 0));
  return 0.5625 * E(I) + 0.1875 * (E(I + vec2i(s.x, 0)) + E(I + vec2i(0, s.y))) + 0.0625 * E(I + s);
}`, 'Phi[o] + correction(c)', '');
// the same in separate dispatches over the whole grid, with KERNELS.smooth (see WebGPUSim.tiled)
// residual of the fine level averaged onto the coarse one: dispatched over coarse cells with the fine level's uniforms
KERNELS.restrictResidual = {
  bindings: [['lvl', 'level'], ['Phi', 'read'], ['Rhs', 'read'], ['Bx', 'read'], ['By', 'read'], ['RhsCoarse', 'write']],
  src: STENCIL + `
fn residual(c: vec2i) -> f32 { let sd = stencil(c); return Rhs[c.x + c.y * lvl.nx] - (sd.x - sd.y * Phi[c.x + c.y * lvl.nx]) / (lvl.h * lvl.h); }
` + onLevel(`
  let wc = lvl.coarseNx; let hc = lvl.coarseNy;
  if (c.x >= wc || c.y >= hc) { return; }
  let f = c * 2;
  RhsCoarse[c.x + c.y * wc] = 0.25 * (residual(f) + residual(f + vec2i(1, 0)) + residual(f + vec2i(0, 1)) + residual(f + vec2i(1, 1)));`),
};
KERNELS.prolong = {
  bindings: [['lvl', 'level'], ['Phi', 'write'], ['Coarse', 'read']],
  src: `
fn E(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(lvl.coarseNx - 1, lvl.coarseNy - 1)); return Coarse[q.x + q.y * lvl.coarseNx]; }
` + onLevel(`
  if (c.x >= w || c.y >= hh) { return; }
  let I = c / 2; let s = vec2i(select(1, -1, (c.x & 1) == 0), select(1, -1, (c.y & 1) == 0));
  let e = 0.5625 * E(I) + 0.1875 * (E(I + vec2i(s.x, 0)) + E(I + vec2i(0, s.y))) + 0.0625 * E(I + s);
  Phi[c.x + c.y * w] += e;`),
};
// The whole coarsest level in one workgroup: red-black SOR on φ held in shared memory, enough
// iterations to cut the error about a hundredfold, then the mean removed (pure Neumann problem).
// Dispatched as a single workgroup.
KERNELS.smallSolve = {
  bindings: [['lvl', 'level'], ['Phi', 'write'], ['Rhs', 'read'], ['Bx', 'read'], ['By', 'read']],
  src: `
const T = 256;
var<workgroup> x: array<f32, ${SMALL_SOLVE_CELLS}>;
var<workgroup> part: array<f32, T>;
@compute @workgroup_size(T)
fn main(@builtin(local_invocation_index) li: u32) {
  let t = i32(li);
  let w = lvl.nx; let hh = lvl.ny; let n = w * hh; let h2 = lvl.h * lvl.h; let omega = lvl.sorOmega;
  for (var k = t; k < n; k += T) { x[k] = 0.0; }
  workgroupBarrier();
  let iters = i32(0.6 * f32(max(w, hh))) + 10;
  for (var it = 0; it < iters; it++) {
    for (var color = 0; color < 2; color++) {
      for (var k = t; k < n; k += T) {
        let i = k % w; let j = k / w;
        if (((i + j) & 1) == color) {
          let bw = Bx[i + j * (w + 1)]; let be = Bx[i + 1 + j * (w + 1)];
          let bs = By[i + j * w]; let bn = By[i + (j + 1) * w];
          var s = 0.0;
          if (i > 0) { s += bw * x[k - 1]; }
          if (i < w - 1) { s += be * x[k + 1]; }
          if (j > 0) { s += bs * x[k - w]; }
          if (j < hh - 1) { s += bn * x[k + w]; }
          x[k] += omega * ((s - h2 * Rhs[k]) / (bw + be + bs + bn) - x[k]);
        }
      }
      workgroupBarrier();
    }
  }
  var m = 0.0;
  for (var k = t; k < n; k += T) { m += x[k]; }
  part[t] = m;
  workgroupBarrier();
  for (var s = T / 2; s > 0; s /= 2) {
    if (t < s) { part[t] += part[t + s]; }
    workgroupBarrier();
  }
  let mean = part[0] / f32(n);
  for (var k = t; k < n; k += T) { Phi[k] = x[k] - mean; }
}`,
};
// u and v made divergence-free, and the pressure updated: one dispatch over (nx + 1) × (ny + 1)
KERNELS.correct = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['variant', 'variant'], ['U', 'read'], ['V', 'read'], ['Phi', 'read'],
    ['Bx', 'read'], ['By', 'read'], ['Uout', 'write'], ['Vout', 'write'], ['P', 'write']],
  src: fusedOnGrid([`
  if (c.x > nx || c.y >= ny) { return; }
  let o = c.x + c.y * (nx + 1);
  if (c.x == 0 || c.x == nx) { Uout[o] = 0.0; return; }
  Uout[o] = U[o] - Bx[o] * (Phi[c.x + c.y * nx] - Phi[c.x - 1 + c.y * nx]) / h;`, `
  if (c.x >= nx || c.y > ny) { return; }
  let o = c.x + c.y * nx;
  if (c.y == 0 || c.y == ny) { Vout[o] = 0.0; return; }
  Vout[o] = V[o] - By[o] * (Phi[o] - Phi[o - nx]) / h;`, `
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  P[o] += Phi[o] / params.stage[variant.stage].dtProj;`]),
};
KERNELS.copy = {
  bindings: [['grid', 'grid'], ['Src', 'read'], ['Dst', 'write']],
  src: onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  Dst[c.x + c.y * nx] = Src[c.x + c.y * nx];`),
};

// ---------- diagnostics ----------
KERNELS.stats = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['U', 'read'], ['V', 'read'], ['Out', 'write4']],
  src: onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx; let ou = c.x + c.y * (nx + 1);
  let F = Fs[o];
  let u = 0.5 * (U[ou] + U[ou + 1]); let v = 0.5 * (V[o] + V[o + nx]);
  let um = max(max(abs(U[ou]), abs(U[ou + 1])), max(abs(V[o]), abs(V[o + nx])));
  let Fq = clamp(F, 0.0, 1.0); let rho = Fq * params.rho1 + (1.0 - Fq) * params.rho2;
  Out[o] = vec4f(F, 0.5 * rho * (u * u + v * v) * h * h, um, max(-F, F - 1.0));`),
};
KERNELS.reduce = {
  bindings: [['red', 'reduce'], ['In', 'read4'], ['Out', 'write4']],
  src: `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  if (c.x >= red.nx || c.y >= red.ny) { return; }
  var a = vec4f(0.0, 0.0, 0.0, -1e30);
  for (var y = 0; y < 4; y++) { for (var x = 0; x < 4; x++) {
    let q = c * 4 + vec2i(x, y);
    if (q.x < red.inNx && q.y < red.inNy) { let t = In[q.x + q.y * red.inNx]; a = vec4f(a.xy + t.xy, max(a.z, t.z), max(a.w, t.w)); }
  } }
  Out[c.x + c.y * red.nx] = a;
}`,
};

// ---------- drawing (same picture as the WebGL render shader) ----------
export const RENDER_WGSL = `
struct View {
  res: vec2f, origin: vec2f,          // canvas size (px); lab position of pixel (0,0)
  scale: f32, X: f32, th: f32, wall: f32,   // metres per pixel; offset and angle (both 0); wall thickness
  L: f32, Hs: f32, pivot: vec2f,
  nx: i32, ny: i32, mode: i32, blobs: i32,   // blobs: draw where blobs of different colours meet
  tRange: vec2f, zones: vec2f,        // ends of the heat colour scale (°C); tops of the heated zone and bottom of the cooled one (m)
  now: vec4f,                         // x: the time since the films were set
};
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> Fb: array<f32>;
@group(0) @binding(2) var<storage, read> Ub: array<f32>;
@group(0) @binding(3) var<storage, read> Vb: array<f32>;
@group(0) @binding(4) var<storage, read> Tb: array<f32>;
@group(0) @binding(5) var<storage, read> C0b: array<f32>;
@group(0) @binding(6) var<storage, read> C1b: array<f32>;
@group(0) @binding(7) var<storage, read> C2b: array<f32>;
@group(0) @binding(8) var<storage, read> C3b: array<f32>;
@group(0) @binding(9) var filmTex: texture_2d<f32>;   // BlobTracker.film (a texture: the storage buffers are used up)
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(p * 2.0 - 1.0, 0.0, 1.0); }
fn Fat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(view.nx - 1, view.ny - 1)); return Fb[q.x + q.y * view.nx]; }
fn Uat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(view.nx, view.ny - 1)); return Ub[q.x + q.y * (view.nx + 1)]; }
fn Vat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(view.nx - 1, view.ny)); return Vb[q.x + q.y * view.nx]; }
fn Tat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(view.nx - 1, view.ny - 1)); return Tb[q.x + q.y * view.nx]; }
fn Cat(c: vec2i) -> vec4f { let q = clamp(c, vec2i(0), vec2i(view.nx - 1, view.ny - 1)); let o = q.x + q.y * view.nx;
  return vec4f(C0b[o], C1b[o], C2b[o], C3b[o]); }
// the blob view (see the WebGL shader)
fn groupColour(k: i32) -> vec3f {
  return select(select(select(vec3f(0.74, 0.76, 0.78), vec3f(0.90, 0.50, 0.74), k == 2), vec3f(0.60, 0.46, 0.90), k == 1), vec3f(0.78, 0.54, 0.34), k == 0); }
const FILL = 0.32; const OPEN = vec3f(1.0, 0.12, 0.1);
fn filmColour(d: f32) -> vec3f {
  return select(mix(vec3f(0.1, 0.85, 0.55), vec3f(1.0, 0.9, 0.15), 2.0 * d - 1.0), mix(vec3f(0.2, 0.45, 1.0), vec3f(0.1, 0.85, 0.55), 2.0 * d), d < 0.5); }
fn largestTwo(v0: vec4f) -> vec2i {
  var v = v0; var k1 = 0;
  for (var k = 1; k < 4; k++) { if (v[k] > v[k1]) { k1 = k; } }
  var k2 = select(0, 1, k1 == 0);
  for (var k = 0; k < 4; k++) { if (k != k1 && v[k] > v[k2]) { k2 = k; } }
  return vec2i(k1, k2);
}
fn heatColour(t0: f32) -> vec3f {
  let t = clamp(t0, 0.0, 1.0);
  let c0 = vec3f(0.000218, 0.001651, -0.019480); let c1 = vec3f(0.106513, 0.563956, 3.932712);
  let c2 = vec3f(11.602493, -3.972854, -15.942394); let c3 = vec3f(-41.703996, 17.436398, 44.354145);
  let c4 = vec3f(77.162935, -33.402359, -81.807311); let c5 = vec3f(-71.319428, 32.626064, 73.209519);
  let c6 = vec3f(25.131126, -12.242669, -23.070325);
  return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), vec3f(0.0), vec3f(1.0));
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fc = vec2f(pos.x, view.res.y - pos.y);                 // y up, like gl_FragCoord
  let w = view.origin + fc * view.scale;
  let d = w - vec2f(view.X, 0.0);
  let cs = cos(view.th); let sn = sin(view.th);
  let b = vec2f(cs * d.x + sn * d.y, -sn * d.x + cs * d.y) + view.pivot;
  let h = view.L / f32(view.nx);
  let q = b / h - 0.5; let i = vec2i(floor(q)); let fr = q - vec2f(i);
  let f = mix(mix(Fat(i), Fat(i + vec2i(1, 0)), fr.x), mix(Fat(i + vec2i(0, 1)), Fat(i + vec2i(1, 1)), fr.x), fr.y);
  let fw = max(fwidth(f), 1e-4);
  let T = mix(mix(Tat(i), Tat(i + vec2i(1, 0)), fr.x), mix(Tat(i + vec2i(0, 1)), Tat(i + vec2i(1, 1)), fr.x), fr.y);
  let Tw = max(fwidth(T), 1e-6);
  // blobs: the two largest colours here; where they are equal two blobs meet (see the WebGL shader)
  let cc = mix(mix(Cat(i), Cat(i + vec2i(1, 0)), fr.x), mix(Cat(i + vec2i(0, 1)), Cat(i + vec2i(1, 1)), fr.x), fr.y);
  let m1 = max(max(cc.x, cc.y), max(cc.z, cc.w));
  let m2 = select(select(select(max(max(cc.x, cc.y), cc.z), max(max(cc.x, cc.y), cc.w), cc.z == m1), max(max(cc.x, cc.z), cc.w), cc.y == m1), max(max(cc.y, cc.z), cc.w), cc.x == m1);
  let dd = m1 - m2; let ddw = max(fwidth(dd), 1e-4);
  let joined = textureLoad(filmTex, clamp(vec2i(floor(b / h)), vec2i(0), vec2i(view.nx - 1, view.ny - 1)), 0).r <= view.now.x;   // the film has opened here
  let split = select(0.0, 1.0 - smoothstep(0.5, 1.6, dd / ddw), view.blobs == 1 && m2 > 0.1 && !joined);
  // the blob view: the colours within R cells, by distance (see the WebGL shader); here because
  // fwidth must come before the first return
  var two = vec2i(0); var film = 0.0; var drained = -1.0; var opened = false; var waxNear = 0.0; var total = 0.0; var mid = 0.0; var line = 0.0; var both = false;
  if (view.mode == 4 && view.blobs == 1) {
    let R = clamp(3.0 * f32(view.nx) / 128.0, 1.5, 3.0);
    var s = vec4f(0.0);
    for (var dy = -2; dy <= 3; dy++) { for (var dx = -2; dx <= 3; dx++) {
      let k = i + vec2i(dx, dy); let r = q - vec2f(k);
      if (all(k >= vec2i(0)) && k.x < view.nx && k.y < view.ny) {
        let near = max(1.0 - dot(r, r) / (R * R), 0.0); let m = textureLoad(filmTex, k, 0).rg;
        total += near; s += near * Cat(k);
        if (m.g >= 0.0) { film += near; }
      }
    } }
    two = largestTwo(s); both = s[two.y] > 0.2 * s[two.x]; waxNear = s[two.x] + s[two.y];
    mid = (s[min(two.x, two.y)] - s[max(two.x, two.y)]) / max(s[two.x] + s[two.y], 1e-6);
    line = 1.0 - smoothstep(0.5, 1.6, abs(mid) / max(fwidth(mid), 1e-4));
    // the film here: of its cells straight across it, the most drained (that is where it breaks), and whether it has opened
    var across = vec2f(dpdx(mid), -dpdy(mid)); across /= max(length(across), 1e-12);
    for (var dy = -2; dy <= 3; dy++) { for (var dx = -2; dx <= 3; dx++) {
      let k = i + vec2i(dx, dy); let r = q - vec2f(k);
      if (any(k < vec2i(0)) || k.x >= view.nx || k.y >= view.ny || abs(r.x * across.y - r.y * across.x) > 0.6 || abs(dot(r, across)) > 2.0) { continue; }
      let m = textureLoad(filmTex, k, 0).rg;
      if (m.g >= 0.0) { drained = max(drained, m.g); opened = opened || m.r <= view.now.x; }
    } }
  }
  let L = view.L; let Hs = view.Hs;
  let outside = max(max(-b.x, b.x - L), max(-b.y, b.y - Hs));
  let bg = mix(vec3f(0.04, 0.025, 0.03), vec3f(0.07, 0.045, 0.05), fc.y / view.res.y);
  if (outside > 0.0) {
    var col = bg;
    if (outside < view.wall) {
      col = vec3f(0.62, 0.62, 0.66) * (0.8 + 0.2 * smoothstep(0.0, view.wall, outside));
      // the heated zone in red and the cooled one in blue, on the glass beside them
      if (b.y >= 0.0 && b.y < view.zones.x) { col = mix(col, vec3f(0.95, 0.25, 0.15), 0.55); }
      if (b.y <= view.Hs && b.y > view.zones.y) { col = mix(col, vec3f(0.2, 0.55, 1.0), 0.55); }
    }
    return vec4f(col, 1.0);
  }
  let a = clamp((f - 0.5) / fw + 0.5, 0.0, 1.0);
  let yb = b.y / Hs;
  let liquid = mix(vec3f(0.46, 0.17, 0.52), vec3f(0.24, 0.08, 0.30), yb);
  let wax = mix(vec3f(1.0, 0.52, 0.16), vec3f(0.90, 0.30, 0.10), yb);
  var col = mix(liquid, wax, a);
  let edge = 1.0 - smoothstep(0.5, 1.6, abs(f - 0.5) / fw);
  let rim = 1.0 - smoothstep(0.5, 3.5, abs(f - 0.5) / fw);
  col = mix(col, vec3f(1.0, 0.72, 0.38), 0.45 * rim * a);
  col = mix(col, vec3f(0.16, 0.05, 0.08), 0.6 * edge);
  col = mix(col, vec3f(0.16, 0.05, 0.08), 0.75 * split);
  if (view.mode == 3) {
    let tr = view.tRange; let every = select(5.0, 1.0, a > 0.5);   // 1 °C isotherms inside the wax
    col = heatColour((T - tr.x) / (tr.y - tr.x));
    let iso = abs(fract((T - tr.x) / every + 0.5) - 0.5) * every / Tw;
    col = mix(col, vec3f(1.0), 0.25 * (1.0 - smoothstep(0.5, 1.5, iso)));
    col = mix(col, vec3f(0.75, 0.95, 1.0), 0.8 * max(edge, split));
  } else if (view.mode == 4) {
    // each blob in the colour of its group, muted, and the film between two touching ones by how far it has drained
    let group = groupColour(largestTwo(select(vec4f(f, 0.0, 0.0, 0.0), cc, view.blobs == 1)).x);
    col = mix(mix(vec3f(0.05, 0.05, 0.07), liquid, 0.18), FILL * group, a);
    col = mix(col, group, edge);
    if (view.blobs == 1) {
      if (film > 0.3 * total && f > 0.4 && both) {
        col = mix(col, FILL * groupColour(two.x), smoothstep(0.3, 0.45, film / total) * (1.0 - smoothstep(0.3, 0.6, abs(mid))));   // the blobs up to the line: the film's own width is the grid's, not real
      }
      if (drained >= 0.0 && both && waxNear > 0.3 * total) { col = mix(col, select(filmColour(min(drained, 1.0)), OPEN, opened), line); }
    }
  } else if (view.mode > 0) {
    let k = vec2i(floor(b / h + 0.5));
    let vort = ((Vat(k) - Vat(k - vec2i(1, 0))) - (Uat(k) - Uat(k - vec2i(0, 1)))) / h;
    let ic = vec2i(floor(b / h));
    let uc = 0.5 * (Uat(ic) + Uat(ic + vec2i(1, 0))); let vc = 0.5 * (Vat(ic) + Vat(ic + vec2i(0, 1)));
    let gcol = vec3f(0.10, 0.12, 0.14);
    var m: vec3f;
    if (view.mode == 1) {
      let t = clamp(vort / 2.0, -1.0, 1.0);
      m = select(mix(gcol, vec3f(0.2, 0.75, 1.0), sqrt(-t)), mix(gcol, vec3f(1.0, 0.35, 0.2), sqrt(max(t, 0.0))), t > 0.0);
    } else {
      let t = clamp(length(vec2f(uc, vc)) / 0.01, 0.0, 1.0);   // full scale 10 mm/s
      m = mix(vec3f(0.05, 0.05, 0.12), vec3f(0.95, 0.9, 0.4), sqrt(t));
    }
    col = mix(m, col, 0.18);
    col = mix(col, vec3f(0.0), 0.6 * edge);
  }
  return vec4f(pow(col, vec3f(0.95)), 1.0);
}`;
