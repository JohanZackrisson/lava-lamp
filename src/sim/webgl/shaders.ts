// GLSL fragment shaders of the WebGL2 solver. Each one computes one output texture
// (one value per pixel = per grid cell or face). See solver.ts for the order they run in.

import { DIRECT_SOLVE_CELLS, FLOOR_REACH, SMALL_BODY, SMALL_FIT, SMALL_FIT_SIGMA } from '../physics';

type Axis = 'x' | 'y';

// ======================================================================================
// GLSL kernels
// ======================================================================================

// Common header. N = size of the output grid, h = cell size.
const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform ivec2 N;
uniform float h;
out vec4 o;
// value of a cell-centred texture, with cells outside the grid clamped to the nearest edge
float cellAt(sampler2D t, ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(t,c,0).r; }
`;

// PLIC geometry in a unit cell. The interface is the line m1·x + m2·y = a with m1, m2 >= 0, m1 + m2 = 1.
const PLIC = `
// area below the line, given the line constant a
float cutVolume(float m1, float m2, float a){
  if (a <= 0.0) return 0.0;
  if (a >= 1.0) return 1.0;
  float mn = min(m1,m2), mx = max(m1,m2);
  if (a < mn) return a*a/(2.0*mn*mx);
  if (a <= mx) return (a - 0.5*mn)/mx;
  float b = 1.0 - a; return 1.0 - b*b/(2.0*mn*mx);
}
// inverse: the line constant a that cuts off volume V
float lineConstant(float m1, float m2, float V){
  V = clamp(V,0.0,1.0);
  float mn = min(m1,m2), mx = max(m1,m2);
  float V1 = 0.5*mn/mx;
  if (V < V1) return sqrt(2.0*mn*mx*V);
  if (V <= 1.0 - V1) return V*mx + 0.5*mn;
  return 1.0 - sqrt(2.0*mn*mx*(1.0-V));
}
// Mixed Youngs-centred interface normal m = -grad F (points from wax into the liquid), scaled so |mx|+|my| = 1.
// Picks whichever of the Youngs and the centred-column estimates is closer to a grid axis.
vec2 interfaceNormal(sampler2D t, ivec2 c){
  float f[9];
  for (int dy=-1; dy<=1; dy++) for (int dx=-1; dx<=1; dx++) f[(dx+1)+3*(dy+1)] = cellAt(t, c+ivec2(dx,dy));
  #define FF(a,b) f[(a+1)+3*(b+1)]
  // Youngs: Sobel-type gradient
  float gx = (FF(1,1)+2.0*FF(1,0)+FF(1,-1)) - (FF(-1,1)+2.0*FF(-1,0)+FF(-1,-1));
  float gy = (FF(1,1)+2.0*FF(0,1)+FF(-1,1)) - (FF(1,-1)+2.0*FF(0,-1)+FF(-1,-1));
  vec2 mY = -vec2(gx,gy);
  float sY = abs(mY.x)+abs(mY.y);
  if (sY < 1e-9) return vec2(0.0);
  mY /= sY;
  // centred: column heights (interface as y(x)) and row widths (interface as x(y))
  float hl = FF(-1,-1)+FF(-1,0)+FF(-1,1), hr = FF(1,-1)+FF(1,0)+FF(1,1);
  vec2 mCy = vec2(-(hr-hl)*0.5, mY.y >= 0.0 ? 1.0 : -1.0);
  mCy /= abs(mCy.x)+abs(mCy.y);
  float wb = FF(-1,-1)+FF(0,-1)+FF(1,-1), wt = FF(-1,1)+FF(0,1)+FF(1,1);
  vec2 mCx = vec2(mY.x >= 0.0 ? 1.0 : -1.0, -(wt-wb)*0.5);
  mCx /= abs(mCx.x)+abs(mCx.y);
  vec2 mC = abs(mCy.y) >= abs(mCx.x) ? mCy : mCx;
  float dY = max(abs(mY.x),abs(mY.y)), dC = max(abs(mC.x),abs(mC.y));
  return dY > dC ? mY : mC;
  #undef FF
}
`;

// Wax volume (in cell units) carried through each face during one directional sweep:
// the part of the upwind cell's PLIC polygon that lies within distance |u|·dt of the face.
// Written for the x direction; the y version swaps the roles of the axes.
// The same, as a function of the face f (below / left of cell f) and its velocity u, reading the
// wax fraction with F(c) and its normal with normal(c): shared by fluxKernel and heatPhaseKernel.
const waxFlux = (axis: Axis, F: string, normal: string) => {
  const X = axis === 'x';
  const e = X ? 'ivec2(1,0)' : 'ivec2(0,1)';
  const along = X ? 'x' : 'y', across = X ? 'y' : 'x';
  return `
float waxFlux(ivec2 f, float u){
  float courant = abs(u)*dt/h;
  ivec2 up = u > 0.0 ? f - ${e} : f;                         // upwind cell
  float Fup = ${F}(up);
  float frac = Fup;                                           // full or empty cell: no geometry needed
  if (Fup > 1e-6 && Fup < 1.0-1e-6 && courant > 0.0) {
    vec2 m = ${normal}(up);
    if (m != vec2(0.0)) {
      float a = lineConstant(abs(m.x),abs(m.y),Fup);
      float s0 = u > 0.0 ? 1.0 - courant : 0.0;              // start of the outgoing strip
      if (m.${along} < 0.0) s0 = 1.0 - s0 - courant;
      float m1 = abs(m.${along})*courant, m2 = abs(m.${across}), s = m1+m2;
      frac = cutVolume(m1/s, m2/s, (a - abs(m.${along})*s0)/s);
    }
  }
  return sign(u)*courant*frac;
}`;
};
const fluxKernel = (axis: Axis) => {
  const along = axis === 'x' ? 'x' : 'y';
  return HEADER + PLIC + `
uniform sampler2D tF, tVel; uniform float dt;
float Fraw(ivec2 c){ return texelFetch(tF,c,0).r; }
vec2 normalF(ivec2 c){ return interfaceNormal(tF,c); }
` + waxFlux(axis, 'Fraw', 'normalF') + `
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  if (c.${along}==0 || c.${along}==N.${along}) { o = vec4(0); return; }   // walls
  o = vec4(waxFlux(c, texelFetch(tVel,c,0).r), 0, 0, 0);
}`;
};

// Apply one directional sweep. The dilation term (cc · du/dx · dt, with cc fixed from the start of
// the step) makes the split scheme exactly conservative (Weymouth & Yue 2010).
const updateKernel = (axis: Axis) => {
  const e = axis === 'x' ? 'ivec2(1,0)' : 'ivec2(0,1)';
  return HEADER + `
uniform sampler2D tF, tFstart, tFlux, tVel; uniform float dt;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float F = texelFetch(tF,c,0).r;
  float cc = texelFetch(tFstart,c,0).r > 0.5 ? 1.0 : 0.0;
  float du = texelFetch(tVel,c+${e},0).r - texelFetch(tVel,c,0).r;
  F += -(texelFetch(tFlux,c+${e},0).r - texelFetch(tFlux,c,0).r) + cc*du*dt/h;
  o = vec4(F,0,0,0);
}`;
};

// ---------- heat ----------
// Temperature is carried by the same face velocities, in the same two directional sweeps as the
// interface, in conservative form: T += (flux in - flux out) + T_start·(du/dx)·dt. As in the VOF
// update, the last (dilation) term uses the value from the start of the step, so a uniform T stays
// exactly uniform and the sum of T over the grid is conserved over the two sweeps. The face value
// is the upwind value plus a van Leer limited slope (second order where T is smooth, no new
// extremes at fronts).
const heatAdvectKernel = (axis: Axis) => {
  const e = axis === 'x' ? 'ivec2(1,0)' : 'ivec2(0,1)', along = axis;
  return HEADER + `
uniform sampler2D tT, tTstart, tVel; uniform float dt;
float faceFlux(ivec2 f, float T0){                           // through the face below / left of cell f
  if (f.${along}==0 || f.${along}==N.${along}) return 0.0;      // walls
  float u = texelFetch(tVel,f,0).r, cr = u*dt/h;
  bool pos = u > 0.0;
  float Tu = cellAt(tT, pos ? f-${e} : f), Td = cellAt(tT, pos ? f : f-${e}), Tuu = cellAt(tT, pos ? f-2*${e} : f+${e});
  float dd = Td - Tu, du = Tu - Tuu;
  float slope = du*dd > 0.0 ? 2.0*du*dd/(du+dd) : 0.0;     // van Leer limiter
  return cr*((Tu - T0) + 0.5*(1.0-abs(cr))*slope);
}
// Writing the update as the sum of cr·(T_face − T_start) makes the flux and dilation terms cancel
// exactly where T is uniform, whatever the GPU's float shortcuts.
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float T0 = texelFetch(tTstart,c,0).r;
  o = vec4(texelFetch(tT,c,0).r + (faceFlux(c,T0) - faceFlux(c+${e},T0)),0,0,0);
}`;
};

// With the wax moving (the usual case), the heat of each liquid is carried separately, so a warm
// drop takes its heat along instead of smearing it over the cells around it. The heat state is
// (T, D, Fh): T the cell's temperature (the heat-capacity weighted mean of the two liquids, what
// everything else reads), D = T_wax - T_water inside cells that hold both, and Fh the wax fraction
// as the heat sweeps see it. Each liquid's temperature-volume moves with that liquid's own volume
// flux through the face: the wax with the geometric VOF flux Φ (tPhi, the sum over all colours),
// the water with the rest of the face's volume, cr - Φ, each at a van Leer face value of its own
// temperature. The dilation term goes to the liquid that gets it in the VOF update (the wax where
// F > 1/2 at the start of the step). The update is written relative to the start values, like
// heatAdvect, so a uniform temperature stays exactly uniform.
const heatPhaseKernel = (axis: Axis) => {
  const e = axis === 'x' ? 'ivec2(1,0)' : 'ivec2(0,1)', along = axis;
  return HEADER + `
uniform sampler2D tT, tTstart, tF, tVel; uniform float dt, rc1, rc2; uniform int first;
// tT: (T, D, Fh) before this sweep; tTstart, tF: the heat state and the wax at the start of the step
ivec2 inGrid(ivec2 c){ return clamp(c, ivec2(0), N-1); }
float Fraw(ivec2 c){ c = inGrid(c); return first == 1 ? texelFetch(tF,c,0).r : texelFetch(tT,c,0).b; }
float Fnow(ivec2 c){ return clamp(Fraw(c), 0.0, 1.0); }
` + PLIC.replace('vec2 interfaceNormal(sampler2D t, ivec2 c)', 'vec2 normalNow(ivec2 c)').replace(/cellAt\(t, /g, 'Fraw(')
  + waxFlux(axis, 'Fraw', 'normalNow') + `
float waxShare(float F){ float a = F*rc1; return a/(a + (1.0-F)*rc2); }   // the wax's share of the heat capacity
// (T_wax, T_water) of a cell; where a liquid is absent its temperature is the cell's (D = 0 there)
vec2 split(vec4 s, float F){ float w = waxShare(F); return vec2(s.r + (1.0-w)*s.g, s.r - w*s.g); }
vec2 phasesNow(ivec2 c){ c = inGrid(c); return split(texelFetch(tT,c,0), Fnow(c)); }
float vanLeer(float du, float dd){ return du*dd > 0.0 ? 2.0*du*dd/(du+dd) : 0.0; }
// face values (wax, water) through the face below / left of cell f. A liquid's slope is used only
// where all three cells of the stencil hold some of it: elsewhere its upwind value alone.
vec2 faceT(ivec2 f, float cr){
  bool pos = cr > 0.0;
  ivec2 u = pos ? f-${e} : f, d = pos ? f : f-${e}, uu = pos ? f-2*${e} : f+${e};
  vec2 Tu = phasesNow(u), Td = phasesNow(d), Tuu = phasesNow(uu);
  float Fu = Fnow(u), Fd = Fnow(d), Fuu = Fnow(uu);
  float k = 0.5*(1.0-abs(cr));
  float s1 = min(Fu, min(Fd, Fuu)) > 0.01 ? vanLeer(Tu.x - Tuu.x, Td.x - Tu.x) : 0.0;
  float s2 = max(Fu, max(Fd, Fuu)) < 0.99 ? vanLeer(Tu.y - Tuu.y, Td.y - Tu.y) : 0.0;
  return Tu + k*vec2(s1, s2);
}
float courant(ivec2 f){ return (f.${along}==0 || f.${along}==N.${along}) ? 0.0 : texelFetch(tVel,f,0).r*dt/h; }
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy), r = c + ${e};
  float F0 = texelFetch(tF,c,0).r, F = Fnow(c);
  vec2 Ts = split(texelFetch(tTstart,c,0), clamp(F0, 0.0, 1.0)), Tc = phasesNow(c);
  float cc = F0 > 0.5 ? 1.0 : 0.0;
  float crL = courant(c), crR = courant(r);
  // wax volume in through the left (lower) face and out through the right (upper) one
  float phL = crL != 0.0 ? waxFlux(c, texelFetch(tVel,c,0).r) : 0.0, phR = crR != 0.0 ? waxFlux(r, texelFetch(tVel,r,0).r) : 0.0;
  vec2 fL = crL != 0.0 ? faceT(c, crL) : Tc, fR = crR != 0.0 ? faceT(r, crR) : Tc;
  float du = texelFetch(tVel,r,0).r - texelFetch(tVel,c,0).r;
  float Fn = Fraw(c) + (-(phR - phL) + cc*du*dt/h);
  float n1 = F*(Tc.x - Ts.x) + phL*(fL.x - Ts.x) - phR*(fR.x - Ts.x);
  float n2 = (1.0-F)*(Tc.y - Ts.y) + (crL-phL)*(fL.y - Ts.y) - (crR-phR)*(fR.y - Ts.y);
  // no new extremes: a liquid nearly gone from the cell can otherwise divide by a tiny volume
  vec2 lo = min(min(Tc, Ts), min(fL, fR)), hi = max(max(Tc, Ts), max(fL, fR));
  float T1 = clamp(Ts.x + n1/max(Fn, 1e-6), lo.x, hi.x), T2 = clamp(Ts.y + n2/max(1.0-Fn, 1e-6), lo.y, hi.y);
  Fn = clamp(Fn, 0.0, 1.0);
  if (Fn < 1e-6) T1 = T2;
  if (Fn > 1.0-1e-6) T2 = T1;
  float w = waxShare(Fn);
  o = vec4(T2 + w*(T1 - T2), T1 - T2, Fn, 0);   // exactly T where T1 = T2
}`;
};

// Heat sources and losses:
//   heat:   the bulb, q0·exp(-(x - L/2)²/2s²) W/m³ into every cell of the heated zone (below
//           heatY, and always the bottom row);
//   sides:  below baseY (inside the metal base) no loss; above, a loss hWall (plus hFan in the
//           cooling zone, unless it cools its whole volume) times (T - Troom) (W/m² through the face);
//   top:    the cap, hCap + hFan, or with the whole zone cooled, hv·(T - Troom) W/m³ in every
//           cell above coolY (zoneLoss).
// The wall sits half a cell from the cell centre, so the loss uses the conduction across that
// half cell in series with the outside coefficient: q = hc(T - Troom)/(1 + hc·h/2k).
const HEAT = `
uniform float Troom, q0, lampS, baseY, hWall, hCap, hFan, k1, k2, rc1, rc2;
uniform float coolY, hv, heatY;   // cooling zone: cells above coolY lose hv·(T - Troom) W/m³ (hv = 0: walls and cap only)
uniform float Tsolid, Tliquid, latV;   // melt range of the wax, and its latent heat per unit volume (J/m³)
float cellK(float F){ F = clamp(F,0.0,1.0); return F*k1 + (1.0-F)*k2; }
float molten(float T){ return clamp((T - Tsolid)/(Tliquid - Tsolid), 0.0, 1.0); }
// heat held above Troom per unit volume, latent heat included
float enthalpy(float F, float T){ F = clamp(F,0.0,1.0);
  return F*(rc1*(T - Troom) + latV*(molten(T) - molten(Troom))) + (1.0-F)*rc2*(T - Troom); }
// Temperature after adding heat dH (J/m³) to a cell at T. Heat capacity is piecewise constant
// (raised by the latent heat across the melt range), so the step is taken segment by segment:
// exactly dH goes in, even when T crosses Tsolid or Tliquid.
float addHeat(float F, float T, float dH){
  F = clamp(F,0.0,1.0);
  float lat = latV/(Tliquid - Tsolid);
  for (int k=0; k<3; k++){
    bool up = dH > 0.0;
    bool melting = up ? (T >= Tsolid && T < Tliquid) : (T > Tsolid && T <= Tliquid);
    float c = F*(rc1 + (melting ? lat : 0.0)) + (1.0-F)*rc2;
    float Tn = T + dH/c;
    float b = up ? (T < Tsolid ? Tsolid : (T < Tliquid ? Tliquid : 1e30)) : (T > Tliquid ? Tliquid : (T > Tsolid ? Tsolid : -1e30));
    if (up ? Tn <= b : Tn >= b) return Tn;
    dH -= c*(b - T); T = b;
  }
  return T;
}
float robin(float hc, float T, float k){ return hc*(T - Troom)/(1.0 + 0.5*hc*h/k); }
float heatLoss(ivec2 c, float T, float k){
  float y = (float(c.y)+0.5)*h;
  bool whole = hv > 0.0;   // the fan and the cap act through the whole zone instead (zoneLoss)
  float hw = y < baseY ? 0.0 : hWall + (y > coolY && !whole ? hFan : 0.0);
  float s = 0.0;
  if (c.x == 0) s += robin(hw,T,k);
  if (c.x == N.x-1) s += robin(hw,T,k);
  if (c.y == N.y-1 && !whole) s += robin(hCap+hFan,T,k);
  return s;
}
// Loss from inside the cooling zone (W/m³), taken implicitly over dt so it can never cool a cell
// past Troom, however strong (dt = 0: the plain rate, for the statistics).
float zoneLoss(ivec2 c, float T, float F, float dt){
  if (hv == 0.0 || (float(c.y)+0.5)*h <= coolY) return 0.0;
  float cv = clamp(F,0.0,1.0)*rc1 + (1.0-clamp(F,0.0,1.0))*rc2;
  return hv*(T - Troom)/(1.0 + dt*hv/cv);
}
// bulb heat absorbed in this cell, times h (W/m³ × h, so it adds to the face fluxes like them)
float lampFlux(ivec2 c){
  if (c.y != 0 && (float(c.y)+0.5)*h >= heatY) return 0.0;
  float x = (float(c.x)+0.5)*h - 0.5*float(N.x)*h;
  return q0*exp(-x*x/(2.0*lampS*lampS))*h;
}
`;

// packed cell ranges of the bodies (bodiesInit)
const BODIES = `
#ifndef SMALL
#define SMALL ${SMALL_BODY}
#endif
#define LARGE 4095.0
vec2 unpack(float v){ float lo = floor(v/4096.0); return vec2(lo, v - lo*4096.0); }
float pack(vec2 r){ return r.x*4096.0 + r.y; }
bool smallBody(vec2 r){ return r.x >= 0.0 && r.x != LARGE; }   // a member of a body under SMALL cells across
`;

export const SHADERS: Record<string, string> = {
  heatAdvectX: heatAdvectKernel('x'),
  heatAdvectY: heatAdvectKernel('y'),
  heatPhaseX: heatPhaseKernel('x'),
  heatPhaseY: heatPhaseKernel('y'),

  // Explicit conduction with the heat sources and losses:
  //   (H(T_new) - H(T))/dt = Σ_faces k_f (T_nb - T)/h² + (lamp - loss)/h
  // with H the enthalpy (latent heat of melting included)
  // k_f is the harmonic mean of the two cells' conductivities (series resistances), so heat
  // crosses the wax–liquid boundary at the right rate.
  heatDiffuse: HEADER + HEAT + `
uniform sampler2D tT, tF; uniform float dt;
float kAt(ivec2 c){ return cellK(cellAt(tF,c)); }
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float T = texelFetch(tT,c,0).r, F = texelFetch(tF,c,0).r, k = cellK(F);
  float s = 0.0;
  ivec2 nb[4] = ivec2[4](ivec2(-1,0), ivec2(1,0), ivec2(0,-1), ivec2(0,1));
  for (int q=0; q<4; q++){
    ivec2 n = c + nb[q];
    if (any(lessThan(n, ivec2(0))) || any(greaterThanEqual(n, N))) continue;   // boundary: below
    float kn = kAt(n);
    s += 2.0*k*kn/(k+kn)*(cellAt(tT,n) - T)/(h*h);
  }
  s += (lampFlux(c) - heatLoss(c,T,k))/h - zoneLoss(c,T,F,dt);
  // Both liquids of a cell warm by the same amount; then the difference D between them relaxes
  // through the interface inside the cell (length ~h, the liquids' centres F·h/2 and (1-F)·h/2
  // from it), implicitly, keeping T: a sliver of one liquid takes the other's temperature at once.
  float D = texelFetch(tT,c,0).g;
  if (F < 1e-6 || F > 1.0-1e-6) D = 0.0;
  else D /= 1.0 + dt*2.0/(h*h*(F/k1 + (1.0-F)/k2))*(1.0/(F*rc1) + 1.0/((1.0-F)*rc2));
  o = vec4(addHeat(F, T, dt*s), D, F, 0);
}`,

  // Per cell: (heat stored above room temperature (J/m), heat lost through its walls (W/m), T, -T),
  // summed (x, y) / maximised (z, w) by the reduce kernel.
  heatStats: HEADER + HEAT + `
uniform sampler2D tT, tF;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float T = texelFetch(tT,c,0).r, F = texelFetch(tF,c,0).r;
  o = vec4(enthalpy(F,T)*h*h, heatLoss(c,T,cellK(F))*h + zoneLoss(c,T,F,0.0)*h*h, T, -T);
}`,

  fluxX: fluxKernel('x'),
  fluxY: fluxKernel('y'),
  updateX: updateKernel('x'),
  updateY: updateKernel('y'),

  // Curvature from height functions: sum F over a 7-cell column (or row) for three neighbouring
  // columns and differentiate. Where the column does not span the interface cleanly, fall back to
  // the divergence of normals at the cell corners (flagged by K.z = 0 and replaced in curvatureFill).
  // Bodies, for the small-body curvature. Each cell gets the extent of the body it belongs to: the
  // x and y range (each packed as lo·4096 + hi) of the cells connected to it through wax (F > 0.01;
  // channels x, y) and through liquid (F < 0.99; z, w), -1 where it is not of that kind. Grown over
  // the 3×3 neighbours in SMALL rounds (bodiesStep), which covers every body up to SMALL cells
  // across, so all cells of such a body end with the same ranges: the ranges name the body, and
  // every cell of it decides the same way whether it is small. A range wider than SMALL becomes
  // (0, 4095), "large", and so does every body on the floor, or on glass that the liquid hardly wets
  // (bodiesInit): the fit knows nothing of the angle at which the surface meets a wall. With it, a
  // blob alone in a corner flickered at 30–60 mm/s for ever. Touching another blob changes nothing:
  // the fit sees only the body's own surface. (It used to make a body large, and height functions
  // then shook every small blob that leaned on another one, at 10–20 mm/s.)
  bodiesInit: HEADER + BODIES + `
uniform sampler2D tF; uniform float wetting;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float f = texelFetch(tF,c,0).r;
  bool wall = c.y == 0 || (wetting < 0.5 && (c.x == 0 || c.x == N.x-1 || c.y == N.y-1));
  vec2 r = wall ? vec2(LARGE) : vec2(pack(vec2(c.x,c.x)), pack(vec2(c.y,c.y)));
  o = vec4(f > 0.01 ? r : vec2(-1.0), f < 0.99 ? r : vec2(-1.0));
}`,
  bodiesStep: HEADER + BODIES + `
uniform sampler2D tR;
vec2 grow(vec2 a, vec2 b){                                       // the union of two packed ranges
  vec2 x = unpack(a.x), y = unpack(a.y), u = unpack(b.x), v = unpack(b.y);
  x = vec2(min(x.x,u.x), max(x.y,u.y)); y = vec2(min(y.x,v.x), max(y.y,v.y));
  return x.y - x.x >= float(SMALL) || y.y - y.x >= float(SMALL) ? vec2(LARGE) : vec2(pack(x), pack(y));
}
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 r = texelFetch(tR,c,0);
  for (int dy=-1; dy<=1; dy++) for (int dx=-1; dx<=1; dx++){
    ivec2 q = c+ivec2(dx,dy);
    if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, N))) continue;
    vec4 n = texelFetch(tR,q,0);
    if (r.x >= 0.0 && n.x >= 0.0) r.xy = grow(r.xy, n.xy);
    if (r.z >= 0.0 && n.z >= 0.0) r.zw = grow(r.zw, n.zw);
  }
  o = r;
}`,

  curvature: HEADER + PLIC + BODIES + `
#define FIT ${SMALL_FIT}
#define FLOOR_REACH ${FLOOR_REACH}
uniform sampler2D tF;
uniform sampler2D tFt;   // all wax (tF: this colour's)
uniform sampler2D tR;    // the bodies (bodiesInit)
uniform float wetting, bottomWet;
// Cells beyond the walls hold liquid in proportion to the wetting (0: a copy of the cell inside,
// so the surface meets the wall at 90°; 1: all liquid, so it meets the wall at 180° and wax is
// pulled off the glass). Below the bottom the wax wets instead, as far as bottomWet (1: all wax,
// so the wax meets the bottom at a small angle and spreads on it). Only curvature sees these values.
// Where wax of another colour stands on the floor within FLOOR_REACH cells, this colour doesn't spread
// there (90° instead). Otherwise both blobs were pulled over the same floor cells, which no state
// satisfies: they threw each other off them again and again, and kept a small blob in a corner jumping.
float floorWet = 0.0;   // bottomWet as it holds near this cell (set first in main)
float floorWetting(ivec2 c){
  if (c.y > 3) return bottomWet;                                // no column or normal reaches the floor
  float other = 0.0;
  for (int j=0; j<=2; j++) for (int i=max(c.x-FLOOR_REACH,0); i<=min(c.x+FLOOR_REACH,N.x-1); i++)
    other = max(other, texelFetch(tFt,ivec2(i,j),0).r - texelFetch(tF,ivec2(i,j),0).r);
  return bottomWet*(1.0 - clamp(other, 0.0, 1.0));
}
float ghost(ivec2 c, float f){ return c.y < 0 ? f + (1.0-f)*floorWet : f*(1.0-wetting); }
float Fc(ivec2 c){
  float f = clamp(cellAt(tF,c),0.0,1.0);
  bool inside = all(greaterThanEqual(c, ivec2(0))) && all(lessThan(c, N));
  return inside ? f : ghost(c, f);
}
// The middle of cell q's PLIC segment (cell units, relative to the centre of cell c) and its length.
// Cells outside the grid have none, and the normals read the field clamped at the walls (not the
// wetting ghosts): far simpler code, which the WebGPU engine needs (with Fc there, SwiftShader took
// minutes to compile the kernel); glassSegment stands for the surface a body has against wetted glass.
bool segment(ivec2 q, ivec2 c, out vec2 p, out float len){
  float f = cellAt(tF,q);
  if (f <= 1e-3 || f >= 1.0-1e-3 || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, N))) return false;
  float gx = (cellAt(tF,q+ivec2(1,1))+2.0*cellAt(tF,q+ivec2(1,0))+cellAt(tF,q+ivec2(1,-1))) - (cellAt(tF,q+ivec2(-1,1))+2.0*cellAt(tF,q+ivec2(-1,0))+cellAt(tF,q+ivec2(-1,-1)));
  float gy = (cellAt(tF,q+ivec2(1,1))+2.0*cellAt(tF,q+ivec2(0,1))+cellAt(tF,q+ivec2(-1,1))) - (cellAt(tF,q+ivec2(1,-1))+2.0*cellAt(tF,q+ivec2(0,-1))+cellAt(tF,q+ivec2(-1,-1)));
  vec2 m = -vec2(gx,gy); float s = abs(m.x)+abs(m.y);
  if (s < 1e-9) return false;
  m /= s;
  float m1 = abs(m.x), m2 = abs(m.y), a = lineConstant(m1,m2,f);
  vec2 r;
  if (m1 < 1e-6) { r = vec2(0.5, a/m2); len = 1.0; }
  else if (m2 < 1e-6) { r = vec2(a/m1, 0.5); len = 1.0; }
  else {
    float x0 = max(0.0,(a-m2)/m1), x1 = min(1.0,a/m1), xm = 0.5*(x0+x1);
    r = vec2(xm, (a-m1*xm)/m2); len = (x1-x0)*sqrt(1.0+m1*m1/(m2*m2));
  }
  p = vec2(m.x < 0.0 ? 1.0-r.x : r.x, m.y < 0.0 ? 1.0-r.y : r.y) + vec2(q-c) - 0.5;
  return true;
}
// The same for the surface between the wax filling cell q and the film of liquid on the side glass or
// the cap beside it, which the grid doesn't hold: the cell's face on the wall, by how far the liquid
// wets it. It closes the outline of a body pressed against the glass, so the body is pulled back to round.
bool glassSegment(ivec2 q, ivec2 c, out vec2 p, out float len){
  if (wetting <= 0.0 || cellAt(tF,q) < 0.5 || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, N))) return false;
  if (q.x == 0) p = vec2(-0.5, 0.0);
  else if (q.x == N.x-1) p = vec2(0.5, 0.0);
  else if (q.y == N.y-1) p = vec2(0.0, 0.5);
  else return false;
  p += vec2(q-c); len = wetting;
  return true;
}
// Curvature at cell c of a small body: a circle fitted (least squares, Kasa) to the middles of the
// PLIC segments within FIT cells, weighted by their length and a Gaussian of their distance, so it
// follows the body's own shape (a flattened drop gets more curvature at its ends and is pulled
// back to round). m: the interface normal at c (wax to liquid). Returns 0 if no circle fits.
float fittedCurvature(ivec2 c, vec2 m, vec4 body, bool wax){
  float S1=0.0, Sx=0.0, Sy=0.0, Sxx=0.0, Sxy=0.0, Syy=0.0, Sz=0.0, Sxz=0.0, Syz=0.0;
  int n = 0;
  for (int dy=-FIT; dy<=FIT; dy++) for (int dx=-FIT; dx<=FIT; dx++){
    vec2 p; float len; ivec2 q = c+ivec2(dx,dy);
    vec4 bq = texelFetch(tR, clamp(q, ivec2(0), N-1), 0);
    if ((wax ? bq.xy : bq.zw) != (wax ? body.xy : body.zw)) continue;   // only this body's own interface
    if (!segment(q, c, p, len) && !(wax && glassSegment(q, c, p, len))) continue;
    float z = dot(p,p), t = max(0.0, 1.0 - z/float(FIT*FIT));     // t: tapers the weight to 0 at FIT cells
    float w = len*exp(-z/(2.0*${SMALL_FIT_SIGMA}*${SMALL_FIT_SIGMA}))*t*t;
    if (w <= 0.0) continue;
    S1 += w; Sx += w*p.x; Sy += w*p.y; Sxx += w*p.x*p.x; Sxy += w*p.x*p.y; Syy += w*p.y*p.y;
    Sz += w*z; Sxz += w*p.x*z; Syz += w*p.y*z; n++;
  }
  if (n < 3) return 0.0;
  // centre the moments (better conditioned), then solve the 2×2 system for the circle's centre
  vec2 mean = vec2(Sx,Sy)/S1;
  float cxx = Sxx/S1 - mean.x*mean.x, cxy = Sxy/S1 - mean.x*mean.y, cyy = Syy/S1 - mean.y*mean.y;
  float zm = Sz/S1, cxz = Sxz/S1 - mean.x*zm, cyz = Syz/S1 - mean.y*zm;
  float det = cxx*cyy - cxy*cxy;
  if (det < 1e-6*(cxx+cyy)*(cxx+cyy)) return 0.0;               // points (nearly) on a line
  vec2 ctr = 0.5*vec2(cyy*cxz - cxy*cyz, cxx*cyz - cxy*cxz)/det;
  float R2 = dot(ctr,ctr) - 2.0*dot(ctr,mean) + zm;              // mean of |p - ctr|²
  if (!(R2 > 0.0)) return 0.0;
  return (dot(ctr, m) < 0.0 ? 1.0 : -1.0)/(h*sqrt(R2));         // centre on the wax side: wax convex
}
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  floorWet = floorWetting(c);
  float fmin = 1.0, fmax = 0.0;
  for (int dy=-1; dy<=1; dy++) for (int dx=-1; dx<=1; dx++){ float f = Fc(c+ivec2(dx,dy)); fmin=min(fmin,f); fmax=max(fmax,f); }
  if (fmax - fmin < 1e-4) { o = vec4(0); return; }            // no interface nearby
  // A body too small for height functions: a drop of wax, or a pocket of liquid inside wax of this
  // field, at most SMALL cells across and not standing on the floor (bodiesInit). Every
  // cell of it gets the curvature of a circle fitted to its own interface near the cell
  // (fittedCurvature), or if none fits, of the circle of the same area, 1/R with R = sqrt(A/π).
  // The test is the body's, not the cell's: with it made per cell (is the body inside a window
  // around this cell?), a blob with another 5–10 cells away got the fit on its near side and
  // height functions on its far side, and the mismatch pushed the two apart.
  // The cell's body: its own, or a neighbour's for a cell just outside it (a liquid cell next to a
  // drop belongs to the drop's surface too: its curvature goes into the faces between them).
  vec4 body = vec4(-1.0);
  bool wax = false, pocket = false;
  for (int k=0; k<9 && !wax; k++){                              // the cell itself first (k = 0: offset 0)
    int m = (k+4)%9;
    vec4 b = texelFetch(tR, clamp(c + ivec2(m%3-1, m/3-1), ivec2(0), N-1), 0);
    if (smallBody(b.xy)) { body = b; wax = true; }
  }
  for (int k=0; k<9 && !wax && !pocket; k++){
    int m = (k+4)%9;
    vec4 b = texelFetch(tR, clamp(c + ivec2(m%3-1, m/3-1), ivec2(0), N-1), 0);
    if (smallBody(b.zw)) { body = b; pocket = true; }
  }
  if (wax || pocket) {
    float A = 0.0;                                              // the body's area (cells)
    for (int dy=-SMALL+1; dy<SMALL; dy++) for (int dx=-SMALL+1; dx<SMALL; dx++){
      ivec2 q = c+ivec2(dx,dy);
      if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, N))) continue;
      vec4 bq = texelFetch(tR,q,0);
      float f = clamp(texelFetch(tF,q,0).r, 0.0, 1.0);
      if (wax ? bq.xy == body.xy : bq.zw == body.zw) A += wax ? f : 1.0-f;
    }
    // at most 1/h, as below: a faint remnant (A ≪ 1) must not get a huge curvature
    if (A > 0.5) {
      float k = (wax ? 1.0 : -1.0)/(h*sqrt(A/3.14159265));
      if (FIT > 0) {
        float gx = (Fc(c+ivec2(1,1))+2.0*Fc(c+ivec2(1,0))+Fc(c+ivec2(1,-1))) - (Fc(c+ivec2(-1,1))+2.0*Fc(c+ivec2(-1,0))+Fc(c+ivec2(-1,-1)));
        float gy = (Fc(c+ivec2(1,1))+2.0*Fc(c+ivec2(0,1))+Fc(c+ivec2(-1,1))) - (Fc(c+ivec2(1,-1))+2.0*Fc(c+ivec2(0,-1))+Fc(c+ivec2(-1,-1)));
        float kf = fittedCurvature(c, -vec2(gx,gy), body, wax);
        if (kf != 0.0) k = kf;
      }
      // y, z: the body's ranges + 1, for curvatureFill (which sets them back to 1); w: 1 wax, 2 pocket
      vec2 id = (wax ? body.xy : body.zw) + 1.0;
      o = vec4(clamp(k, -1.0/h, 1.0/h), id, wax ? 1.0 : 2.0); return;
    }
  }
  float gx = (Fc(c+ivec2(1,1))+2.0*Fc(c+ivec2(1,0))+Fc(c+ivec2(1,-1))) - (Fc(c+ivec2(-1,1))+2.0*Fc(c+ivec2(-1,0))+Fc(c+ivec2(-1,-1)));
  float gy = (Fc(c+ivec2(1,1))+2.0*Fc(c+ivec2(0,1))+Fc(c+ivec2(-1,1))) - (Fc(c+ivec2(1,-1))+2.0*Fc(c+ivec2(0,-1))+Fc(c+ivec2(-1,-1)));
  bool vertical = abs(gy) >= abs(gx);                         // interface closer to horizontal: use columns
  ivec2 ea = vertical ? ivec2(0,1) : ivec2(1,0);              // along a column
  ivec2 eb = vertical ? ivec2(1,0) : ivec2(0,1);              // across columns
  float g = vertical ? gy : gx;
  float lowEnd = g < 0.0 ? 1.0 : 0.0;                         // F expected at the low end of the column
  float hs[3]; bool ok = true;
  for (int k=-1; k<=1; k++){
    float s = 0.0;
    for (int l=-3; l<=3; l++) s += Fc(c + k*eb + l*ea);
    hs[k+1] = s;
    float fa = Fc(c + k*eb - 3*ea), fb = Fc(c + k*eb + 3*ea);
    if (abs(fa-lowEnd) > 0.02 || abs(fb-(1.0-lowEnd)) > 0.02) ok = false;   // column must be full at one end, empty at the other
  }
  float kappa;
  if (ok) {
    float hp = 0.5*(hs[2]-hs[0]), hpp = hs[2]-2.0*hs[1]+hs[0];
    kappa = -hpp/(h*pow(1.0+hp*hp,1.5));
  } else {
    vec2 nn[4]; int q = 0;                                     // corner normals: 0=SW, 1=SE, 2=NW, 3=NE
    for (int cy=0; cy<=1; cy++) for (int cx=0; cx<=1; cx++){
      ivec2 b = c + ivec2(cx-1, cy-1);
      float f00=Fc(b), f10=Fc(b+ivec2(1,0)), f01=Fc(b+ivec2(0,1)), f11=Fc(b+ivec2(1,1));
      vec2 gg = vec2((f10+f11)-(f00+f01), (f01+f11)-(f00+f10));
      nn[q++] = gg/max(length(gg),1e-8);
    }
    kappa = -(0.5*(nn[3].x+nn[1].x-nn[2].x-nn[0].x) + 0.5*(nn[3].y+nn[2].y-nn[1].y-nn[0].y))/h;
    kappa = clamp(kappa, -1.0/h, 1.0/h);
  }
  o = vec4(kappa, ok ? 1.0 : 0.02, ok ? 1.0 : 0.0, 0);
}`,

  // Replace fallback curvatures by a distance-weighted mean of height-function values within 2 cells.
  // On a small body (K.w > 0), take out the part of the fitted curvature that pushes the body as a
  // whole: the fit's small errors differ from side to side, and the net force they leave (the sum
  // of κ·∇F over the body, which is exactly zero for a constant κ) drove a pocket 2 cells across
  // off at a growing speed. κ − b·n, with b chosen so the sum is zero over the body (its own cells
  // only, by its ranges in K.yz; all of them lie within SMALL cells), keeps the pull that rounds it
  // and no push. Against a wall only the push along it is taken out: across it the wall pushes back.
  curvatureFill: HEADER + BODIES + `
uniform sampler2D tK, tF;
vec2 gradF(ivec2 q){ return 0.5*vec2(cellAt(tF,q+ivec2(1,0)) - cellAt(tF,q-ivec2(1,0)), cellAt(tF,q+ivec2(0,1)) - cellAt(tF,q-ivec2(0,1))); }
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 k = texelFetch(tK,c,0);
  if (k.w > 0.0) {
    vec2 r = vec2(0.0); float mxx = 0.0, mxy = 0.0, myy = 0.0;
    for (int dy=-SMALL; dy<=SMALL; dy++) for (int dx=-SMALL; dx<=SMALL; dx++){
      ivec2 q = c+ivec2(dx,dy);
      if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, N))) continue;
      vec4 kk = texelFetch(tK,q,0);
      if (kk.w != k.w || kk.yz != k.yz) continue;               // this body only
      vec2 g = gradF(q); float gl = length(g);
      if (gl < 1e-6) continue;
      r += kk.x*g; mxx += g.x*g.x/gl; mxy += g.x*g.y/gl; myy += g.y*g.y/gl;
    }
    float det = mxx*myy - mxy*mxy;
    vec2 g = gradF(c); float gl = length(g);
    if (det > 1e-12 && gl > 1e-6) {
      vec2 b = vec2(myy*r.x - mxy*r.y, mxx*r.y - mxy*r.x)/det;
      vec2 x = unpack(k.y-1.0), y = unpack(k.z-1.0);            // the body's ranges
      bool side = x.x == 0.0 || x.y == float(N.x-1), lid = y.x == 0.0 || y.y == float(N.y-1);
      if (side || lid) b = vec2(side ? 0.0 : r.x/mxx, lid ? 0.0 : r.y/myy);
      k.x -= dot(b, g/gl);
    }
    o = vec4(k.x, 1.0, 1.0, k.w); return;
  }
  if (k.y == 0.0 || k.z > 0.0) { o = k; return; }
  float s = 0.0, w = 0.0;
  for (int dy=-2; dy<=2; dy++) for (int dx=-2; dx<=2; dx++){
    ivec2 q = clamp(c+ivec2(dx,dy), ivec2(0), N-1);
    vec4 kk = texelFetch(tK,q,0);
    if (kk.z > 0.0) { float ww = 1.0/float(1+dx*dx+dy*dy); s += ww*kk.x; w += ww; }
  }
  o = w > 0.0 ? vec4(s/w, 0.5, 0.0, 0.0) : k;
}`,
};

// Density of a cell with wax fraction F at temperature T: each liquid expands linearly with T.
const DENSITY_T = `
// Set wax is denser than molten wax by shrink·(1-fl) of rho1 (needs WAX before it).
float density(float F, float T){ F = clamp(F,0.0,1.0); float dT = T - Tref; return F*rho1*(1.0-b1*dT+shrink*(1.0-molten(T))) + (1.0-F)*rho2*(1.0-b2*dT); }`;

// Wax behaviour: melting, and viscosities and tension that change with temperature (physics.ts).
// The drag holds solid and mushy wax in place (enthalpy–porosity): it is per unit volume, applied
// in proportion to the wax in the cell.
const WAX = `
uniform float Tsolid, Tliquid, mushC, mushEps, Tmu, ms1, ms2, sigSlope, shrink;
float molten(float T){ return clamp((T - Tsolid)/(Tliquid - Tsolid), 0.0, 1.0); }
float drag(float F, float T){ float fl = molten(T); return clamp(F,0.0,1.0)*mushC*(1.0-fl)*(1.0-fl)/(fl*fl*fl + mushEps); }
float viscosity(float F, float T){ F = clamp(F,0.0,1.0);
  return F*mu1*exp(-ms1*(max(T,Tliquid) - Tmu)) + (1.0-F)*mu2*exp(-ms2*(T - Tmu)); }
float sigmaAt(float T){ return sigma*max(1.0 - sigSlope*(T - Tmu), 0.1); }`;

// ---------- momentum ----------
// One RK stage for a face velocity:  out = (wOld·base + wNew·(u + dt·RHS(u)))·ρ/(ρ + D) - dtProj·∇P/(ρ + D)
// where RHS = -advection + viscous stress + surface tension + body forces, and D = dt × the drag on
// solid wax (implicit, so any drag is stable; zero in liquid and molten wax).
// Stage 1: wOld = 0, wNew = 1.  Stage 2: wOld = wNew = 1/2.
const MOMENTUM_COMMON = HEADER + `
uniform sampler2D tU, tV, tUbase, tVbase, tF, tK, tP, tT;
uniform float wOld, wNew, dt, dtProj, advect;
uniform float rho1, rho2, mu1, mu2, sigma;
uniform float b1, b2, Tref, d1, d2;   // expansion coefficients, their reference temperature, rho1 - rho0, rho2 - rho0
uniform float wallFilm;
` + WAX + `
uniform vec2 gEff;            // gravity, in container coordinates
uniform float omega, alpha;   // rotation rate and acceleration (0: the container stands still)
uniform vec2 pivot;
` + DENSITY_T + `
// density minus the reference density rho0, computed without subtracting two large numbers
float densityDev(float F, float T){ F = clamp(F,0.0,1.0); float dT = T - Tref; return F*(d1 - rho1*b1*dT + rho1*shrink*(1.0-molten(T))) + (1.0-F)*(d2 - rho2*b2*dT); }
float Fcell(int i,int j){ return cellAt(tF, ivec2(i,j)); }
float muCell(int i,int j){ return viscosity(Fcell(i,j), cellAt(tT,ivec2(i,j))); }
// harmonic mean of the four cells around corner (i,j)
float muCorner(int i,int j){ return 4.0/(1.0/muCell(i-1,j-1)+1.0/muCell(i,j-1)+1.0/muCell(i-1,j)+1.0/muCell(i,j)); }
// velocities with ghost values mirrored across no-slip walls
float Ug(int i,int j){ float s=1.0;
  if(i<0){i=-i;s=-s;} else if(i>N.x){i=2*N.x-i;s=-s;}
  if(j<0){j=-1-j;s=-s;} else if(j>N.y-1){j=2*N.y-1-j;s=-s;}
  i=clamp(i,0,N.x); j=clamp(j,0,N.y-1);
  return s*texelFetch(tU,ivec2(i,j),0).r; }
float Vg(int i,int j){ float s=1.0;
  if(j<0){j=-j;s=-s;} else if(j>N.y){j=2*N.y-j;s=-s;}
  if(i<0){i=-1-i;s=-s;} else if(i>N.x-1){i=2*N.x-1-i;s=-s;}
  i=clamp(i,0,N.x-1); j=clamp(j,0,N.y);
  return s*texelFetch(tV,ivec2(i,j),0).r; }
// shear stress at corner (i,j)
float tauxy(int i,int j){ return muCorner(i,j)*((Ug(i,j)-Ug(i,j-1)) + (Vg(i,j)-Vg(i-1,j)))/h; }
// a·du/dx with the 3rd-order upwind-biased stencil (times h)
float upwind3(float um2, float um1, float u0, float up1, float up2, float a){
  return a > 0.0 ? a*(2.0*up1 + 3.0*u0 - 6.0*um1 + um2)/6.0 : a*(-up2 + 6.0*up1 - 3.0*u0 - 2.0*um1)/6.0;
}
// curvature at a face: weighted mean of the two neighbouring cells
float faceCurvature(vec4 ka, vec4 kb){ float w = ka.y + kb.y; return w > 0.0 ? (ka.x*ka.y + kb.x*kb.y)/w : 0.0; }
`;

SHADERS.momentumU = MOMENTUM_COMMON + `
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy); int i=c.x, j=c.y;
  if (i==0 || i==N.x) { o = vec4(0); return; }
  float u0 = Ug(i,j);
  float vbar = 0.25*(Vg(i-1,j)+Vg(i,j)+Vg(i-1,j+1)+Vg(i,j+1));
  float adv = (upwind3(Ug(i-2,j),Ug(i-1,j),u0,Ug(i+1,j),Ug(i+2,j),u0) + upwind3(Ug(i,j-2),Ug(i,j-1),u0,Ug(i,j+1),Ug(i,j+2),vbar))/h;
  float Fl = Fcell(i-1,j), Fr = Fcell(i,j), Tl = cellAt(tT,ivec2(i-1,j)), Tr = cellAt(tT,ivec2(i,j));
  float rho = 0.5*(density(Fl,Tl)+density(Fr,Tr));
  float txr = 2.0*muCell(i,j)*(Ug(i+1,j)-u0)/h, txl = 2.0*muCell(i-1,j)*(u0-Ug(i-1,j))/h;
  float visc = ((txr-txl) + (tauxy(i,j+1)-tauxy(i,j)))/(h*rho);
  float kf = faceCurvature(texelFetch(tK,ivec2(i-1,j),0), texelFetch(tK,ivec2(i,j),0));
  float tension = sigmaAt(0.5*(Tl+Tr))*kf*(Fr-Fl)/(h*rho);
  // the liquid film on the side glass: wax in a wall cell is pushed off the wall (wallFilm·σ/h, over h)
  if (i == 1) tension += wallFilm*sigmaAt(Tl)*clamp(Fl,0.0,1.0)/(h*h*rho);
  if (i == N.x-1) tension -= wallFilm*sigmaAt(Tr)*clamp(Fr,0.0,1.0)/(h*h*rho);
  float D = dt*0.5*(drag(Fl,Tl)+drag(Fr,Tr));   // implicit drag on solid wax: u/(1 + dt·D/ρ)
  vec2 r = vec2(float(i)*h, (float(j)+0.5)*h) - pivot;
  // reduced gravity + Euler + centrifugal + Coriolis
  float body = 0.5*(densityDev(Fl,Tl)+densityDev(Fr,Tr))/rho*gEff.x + alpha*r.y + omega*omega*r.x + 2.0*omega*vbar;
  float gradP = (texelFetch(tP,ivec2(i,j),0).r - texelFetch(tP,ivec2(i-1,j),0).r)/(h*(rho + D));
  float rhs = -advect*adv + visc + tension + body;
  o = vec4((wOld*texelFetch(tUbase,c,0).r + wNew*(u0 + dt*rhs))*rho/(rho + D) - dtProj*gradP, 0,0,0);
}`;

SHADERS.momentumV = MOMENTUM_COMMON + `
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy); int i=c.x, j=c.y;
  if (j==0 || j==N.y) { o = vec4(0); return; }
  float v0 = Vg(i,j);
  float ubar = 0.25*(Ug(i,j-1)+Ug(i+1,j-1)+Ug(i,j)+Ug(i+1,j));
  float adv = (upwind3(Vg(i-2,j),Vg(i-1,j),v0,Vg(i+1,j),Vg(i+2,j),ubar) + upwind3(Vg(i,j-2),Vg(i,j-1),v0,Vg(i,j+1),Vg(i,j+2),v0))/h;
  float Fb = Fcell(i,j-1), Ft = Fcell(i,j), Tb = cellAt(tT,ivec2(i,j-1)), Tt = cellAt(tT,ivec2(i,j));
  float rho = 0.5*(density(Fb,Tb)+density(Ft,Tt));
  float tyt = 2.0*muCell(i,j)*(Vg(i,j+1)-v0)/h, tyb = 2.0*muCell(i,j-1)*(v0-Vg(i,j-1))/h;
  float visc = ((tyt-tyb) + (tauxy(i+1,j)-tauxy(i,j)))/(h*rho);
  float kf = faceCurvature(texelFetch(tK,ivec2(i,j-1),0), texelFetch(tK,ivec2(i,j),0));
  float tension = sigmaAt(0.5*(Tb+Tt))*kf*(Ft-Fb)/(h*rho);
  float D = dt*0.5*(drag(Fb,Tb)+drag(Ft,Tt));
  vec2 r = vec2((float(i)+0.5)*h, float(j)*h) - pivot;
  float body = 0.5*(densityDev(Fb,Tb)+densityDev(Ft,Tt))/rho*gEff.y - alpha*r.x + omega*omega*r.y - 2.0*omega*ubar;
  float gradP = (texelFetch(tP,ivec2(i,j),0).r - texelFetch(tP,ivec2(i,j-1),0).r)/(h*(rho + D));
  float rhs = -advect*adv + visc + tension + body;
  o = vec4((wOld*texelFetch(tVbase,c,0).r + wNew*(v0 + dt*rhs))*rho/(rho + D) - dtProj*gradP, 0,0,0);
}`;

// ---------- blobs (blobs.ts) ----------
// The wax fraction from the four colours: their sum, at most 1 unless one colour alone is above 1
// (so with one colour in use F is exactly that colour).
SHADERS.sumColours = HEADER + `
uniform sampler2D tC0, tC1, tC2, tC3;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float a = texelFetch(tC0,c,0).r, b = texelFetch(tC1,c,0).r, d = texelFetch(tC2,c,0).r, e = texelFetch(tC3,c,0).r;
  o = vec4(max(max(max(a,b),max(d,e)), min(((a+b)+d)+e, 1.0)),0,0,0);
}`;

// Surface tension of one colour on every face, σ(T)·κ_face·(C_b - C_a)/h (N/m³), added to the sum
// over the colours so far. Output over (nx + 1) × (ny + 1): r = the x face left of node (i, j),
// g = the y face below it. N is the cell grid. Where the film between two blobs has opened the
// colours count for nothing, and one more pass (whole = 1) adds the tension of the wax as a whole.
SHADERS.tension = HEADER + `
uniform sampler2D tC, tK, tT, tTen; uniform int accumulate;
uniform sampler2D tFilm; uniform float now; uniform int whole;   // BlobTracker.film, the time since it was set
uniform float sigma, sigSlope, Tmu;
float sigmaAt(float T){ return sigma*max(1.0 - sigSlope*(T - Tmu), 0.1); }
float faceCurvature(vec4 ka, vec4 kb){ float w = ka.y + kb.y; return w > 0.0 ? (ka.x*ka.y + kb.x*kb.y)/w : 0.0; }
float term(ivec2 a, ivec2 b){
  bool open = min(texelFetch(tFilm,a,0).r, texelFetch(tFilm,b,0).r) <= now;
  if (open != (whole == 1)) return 0.0;
  float kf = faceCurvature(texelFetch(tK,a,0), texelFetch(tK,b,0));
  return sigmaAt(0.5*(texelFetch(tT,a,0).r + texelFetch(tT,b,0).r))*kf*(texelFetch(tC,b,0).r - texelFetch(tC,a,0).r)/h;
}
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy); int i = c.x, j = c.y;
  vec4 s = accumulate == 1 ? texelFetch(tTen,c,0) : vec4(0);
  if (i > 0 && i < N.x && j < N.y) s.r += term(ivec2(i-1,j), c);
  if (j > 0 && j < N.y && i < N.x) s.g += term(ivec2(i,j-1), c);
  o = s;
}`;

// The film between two touching blobs, added to the tension on the faces. A real film is micrometres
// thick, and liquid can hardly get into it: pulling the blobs apart sucks them together, and
// sliding them drags one along with the other. The grid's film, a cell thick, lets go at once. So a
// film cell is made as stiff as molten wax (the stiffest the time step allows anyway), in
// proportion to how far it has drained, up to STIFF; this is the stress that adds.
SHADERS.filmStress = HEADER + `
uniform sampler2D tU, tV, tF, tT, tTen, tFilm; uniform float now, suction, rho1, rho2, mu1, mu2, sigma;
` + WAX + `
const float STIFF = 0.3;
float extra(ivec2 c){
  if (c.x < 0 || c.y < 0 || c.x >= N.x || c.y >= N.y) return 0.0;
  vec2 m = texelFetch(tFilm,c,0).rg;
  if (m.g <= 0.0 || m.r <= now) return 0.0;
  float T = texelFetch(tT,c,0).r;
  return min(suction*m.g/STIFF, 1.0)*max(viscosity(1.0, T) - viscosity(texelFetch(tF,c,0).r, T), 0.0);
}
float Uf(ivec2 c){ return texelFetch(tU, clamp(c, ivec2(0), ivec2(N.x, N.y-1)), 0).r; }
float Vf(ivec2 c){ return texelFetch(tV, clamp(c, ivec2(0), ivec2(N.x-1, N.y)), 0).r; }
const ivec2 X = ivec2(1,0), Y = ivec2(0,1);
float normalX(ivec2 c){ return 2.0*extra(c)*(Uf(c+X) - Uf(c))/h; }
float normalY(ivec2 c){ return 2.0*extra(c)*(Vf(c+Y) - Vf(c))/h; }
// at the lower left corner of cell c
float shear(ivec2 c){ return 0.25*(extra(c)+extra(c-X)+extra(c-Y)+extra(c-X-Y))*((Uf(c)-Uf(c-Y)) + (Vf(c)-Vf(c-X)))/h; }
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = texelFetch(tTen,c,0);
  if (c.x > 0 && c.x < N.x && c.y < N.y) s.r += (normalX(c) - normalX(c-X) + shear(c+Y) - shear(c))/h;
  if (c.y > 0 && c.y < N.y && c.x < N.x) s.g += (normalY(c) - normalY(c-Y) + shear(c+X) - shear(c))/h;
  o = s;
}`;

// ---------- pressure projection and multigrid ----------
// Solve  div( (1/ρ) grad φ ) = div u*  with the face coefficients β = 1/ρ, then u = u* - β grad φ.

// β on the faces of the finest level (zero on the walls, which gives the Neumann boundary condition)
const betaKernel = (axis: Axis) => {
  const e = axis === 'x' ? 'ivec2(1,0)' : 'ivec2(0,1)', along = axis;
  return HEADER + `
uniform sampler2D tF, tT; uniform float rho1, rho2, b1, b2, Tref, mu1, mu2, sigma, dt;
` + WAX + DENSITY_T + `
// 1/(ρ + dt·D): the drag on solid wax makes it respond to pressure like a much heavier liquid
float coef(ivec2 c){ float F = cellAt(tF,c), T = cellAt(tT,c); return density(F,T) + dt*drag(F,T); }
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  if (c.${along}==0 || c.${along}==N.${along}) { o = vec4(0); return; }
  o = vec4(2.0/(coef(c-${e}) + coef(c)),0,0,0); }`;
};
SHADERS.betaX = betaKernel('x');
SHADERS.betaY = betaKernel('y');

// β on a coarse level: mean of the two fine faces that make up each coarse face
SHADERS.coarsenBetaX = HEADER + `
uniform sampler2D tBeta; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  o = vec4(0.5*(texelFetch(tBeta,ivec2(2*c.x,2*c.y),0).r + texelFetch(tBeta,ivec2(2*c.x,2*c.y+1),0).r),0,0,0); }`;
SHADERS.coarsenBetaY = HEADER + `
uniform sampler2D tBeta; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  o = vec4(0.5*(texelFetch(tBeta,ivec2(2*c.x,2*c.y),0).r + texelFetch(tBeta,ivec2(2*c.x+1,2*c.y),0).r),0,0,0); }`;

SHADERS.divergence = HEADER + `
uniform sampler2D tU, tV; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  float d = texelFetch(tU,c+ivec2(1,0),0).r - texelFetch(tU,c,0).r + texelFetch(tV,c+ivec2(0,1),0).r - texelFetch(tV,c,0).r;
  o = vec4(d/h,0,0,0); }`;

// The 5-point variable-coefficient Laplacian, split as  L φ = (s - d·φ_c)/h²
// with s the weighted sum of the neighbours and d the sum of the weights.
// PN is the size of the grid φ lives on (N by default).
const LAPLACIAN = `
uniform sampler2D tPhi, tRhs, tBx, tBy;
#ifndef PN
#define PN N
#endif
float phiAt(ivec2 c){ c = clamp(c, ivec2(0), PN-1); return texelFetch(tPhi,c,0).r; }
void stencil(ivec2 c, out float s, out float d){
  float bw = texelFetch(tBx,c,0).r, be = texelFetch(tBx,c+ivec2(1,0),0).r;
  float bs = texelFetch(tBy,c,0).r, bn = texelFetch(tBy,c+ivec2(0,1),0).r;
  s = bw*phiAt(c-ivec2(1,0)) + be*phiAt(c+ivec2(1,0)) + bs*phiAt(c-ivec2(0,1)) + bn*phiAt(c+ivec2(0,1));
  d = bw+be+bs+bn;
}`;

// Half a red-black Gauss–Seidel sweep: update the cells of one colour, copy the others.
// With zeroGuess = 1 the current approximation is taken to be zero (saves clearing the texture).
SHADERS.smooth = HEADER + LAPLACIAN + `
uniform int color, zeroGuess;
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  float p = zeroGuess == 1 ? 0.0 : texelFetch(tPhi,c,0).r;
  if (((c.x+c.y)&1) != color) { o = vec4(p,0,0,0); return; }
  float s, d; stencil(c,s,d);
  if (zeroGuess == 1) s = 0.0;
  o = vec4((s - h*h*texelFetch(tRhs,c,0).r)/d,0,0,0); }`;

// Residual on the fine level, averaged straight onto the coarse level (output grid = coarse).
SHADERS.restrictResidual = HEADER + `
uniform ivec2 Nfine;
#define PN Nfine
` + LAPLACIAN + `
uniform float hFine;
float residual(ivec2 c){ float s, d; stencil(c,s,d); return texelFetch(tRhs,c,0).r - (s - d*texelFetch(tPhi,c,0).r)/(hFine*hFine); }
void main(){ ivec2 c = ivec2(gl_FragCoord.xy)*2;
  o = vec4(0.25*(residual(c)+residual(c+ivec2(1,0))+residual(c+ivec2(0,1))+residual(c+ivec2(1,1))),0,0,0); }`;

// Coarsest level (at most 64 cells): every fragment runs 60 SOR sweeps over the whole level
// in registers and keeps its own value. The mean is removed (the pressure is defined up to a constant).
SHADERS.coarseSolve = HEADER + `
uniform sampler2D tRhs, tBx, tBy; uniform float sorOmega;
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  float x[${DIRECT_SOLVE_CELLS}], r[${DIRECT_SOLVE_CELLS}], bw[${DIRECT_SOLVE_CELLS}], be[${DIRECT_SOLVE_CELLS}], bs[${DIRECT_SOLVE_CELLS}], bn[${DIRECT_SOLVE_CELLS}];
  int n = N.x*N.y;
  for (int k=0;k<${DIRECT_SOLVE_CELLS};k++){ if (k>=n) break; ivec2 q = ivec2(k%N.x, k/N.x);
    x[k]=0.0; r[k]=texelFetch(tRhs,q,0).r*h*h;
    bw[k]=texelFetch(tBx,q,0).r; be[k]=texelFetch(tBx,q+ivec2(1,0),0).r; bs[k]=texelFetch(tBy,q,0).r; bn[k]=texelFetch(tBy,q+ivec2(0,1),0).r; }
  for (int it=0; it<60; it++) for (int k=0;k<${DIRECT_SOLVE_CELLS};k++){ if (k>=n) break;
    int i = k%N.x, j = k/N.x;
    float s = 0.0;
    if (i>0) s += bw[k]*x[k-1]; if (i<N.x-1) s += be[k]*x[k+1];
    if (j>0) s += bs[k]*x[k-N.x]; if (j<N.y-1) s += bn[k]*x[k+N.x];
    float xn = (s - r[k])/(bw[k]+be[k]+bs[k]+bn[k]);
    x[k] += sorOmega*(xn - x[k]); }
  float m = 0.0; for (int k=0;k<${DIRECT_SOLVE_CELLS};k++){ if (k>=n) break; m += x[k]; }
  o = vec4(x[c.y*N.x+c.x] - m/float(n),0,0,0); }`;

// Add the bilinearly interpolated coarse correction to the fine level.
SHADERS.prolong = HEADER + `
uniform sampler2D tPhi, tCoarse; uniform ivec2 Ncoarse;
float E(ivec2 c){ c = clamp(c, ivec2(0), Ncoarse-1); return texelFetch(tCoarse,c,0).r; }
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  ivec2 I = c/2; ivec2 s = ivec2((c.x&1)==0 ? -1 : 1, (c.y&1)==0 ? -1 : 1);
  float e = 0.5625*E(I) + 0.1875*(E(I+ivec2(s.x,0)) + E(I+ivec2(0,s.y))) + 0.0625*E(I+s);
  o = vec4(texelFetch(tPhi,c,0).r + e,0,0,0); }`;

// u = u* - β ∂φ/∂x  (and the same for v)
SHADERS.correctU = HEADER + `
uniform sampler2D tU, tPhi, tBx; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  if (c.x==0 || c.x==N.x) { o = vec4(0); return; }
  o = vec4(texelFetch(tU,c,0).r - texelFetch(tBx,c,0).r*(texelFetch(tPhi,c,0).r - texelFetch(tPhi,c-ivec2(1,0),0).r)/h,0,0,0); }`;
SHADERS.correctV = HEADER + `
uniform sampler2D tV, tPhi, tBy; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  if (c.y==0 || c.y==N.y) { o = vec4(0); return; }
  o = vec4(texelFetch(tV,c,0).r - texelFetch(tBy,c,0).r*(texelFetch(tPhi,c,0).r - texelFetch(tPhi,c-ivec2(0,1),0).r)/h,0,0,0); }`;
// Incremental pressure: P += φ / dtProj
SHADERS.addPressure = HEADER + `
uniform sampler2D tP, tPhi; uniform float scale; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  o = vec4(texelFetch(tP,c,0).r + scale*texelFetch(tPhi,c,0).r,0,0,0); }`;

// ---------- diagnostics ----------
// Per cell: (F, kinetic energy, largest face speed, how far F is outside [0,1]),
// then summed (x, y) / maximised (z, w) over 4×4 blocks until one value remains.
SHADERS.stats = HEADER + `
uniform sampler2D tF, tU, tV; uniform float rho1, rho2;
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  float F = texelFetch(tF,c,0).r;
  float u = 0.5*(texelFetch(tU,c,0).r + texelFetch(tU,c+ivec2(1,0),0).r);
  float v = 0.5*(texelFetch(tV,c,0).r + texelFetch(tV,c+ivec2(0,1),0).r);
  float um = max(max(abs(texelFetch(tU,c,0).r),abs(texelFetch(tU,c+ivec2(1,0),0).r)), max(abs(texelFetch(tV,c,0).r),abs(texelFetch(tV,c+ivec2(0,1),0).r)));
  float Fc = clamp(F,0.0,1.0); float rho = Fc*rho1+(1.0-Fc)*rho2;
  o = vec4(F, 0.5*rho*(u*u+v*v)*h*h, um, max(-F, F-1.0)); }`;
SHADERS.reduce = HEADER + `
uniform sampler2D tIn; uniform ivec2 Nin;
void main(){ ivec2 c = ivec2(gl_FragCoord.xy)*4; vec4 a = vec4(0,0,0,-1e30);
  for (int y=0;y<4;y++) for (int x=0;x<4;x++){ ivec2 q = c+ivec2(x,y); if (q.x<Nin.x && q.y<Nin.y){ vec4 t = texelFetch(tIn,q,0); a.xy += t.xy; a.z = max(a.z,t.z); a.w = max(a.w,t.w);} }
  o = a; }`;

// Copy any texture into an RGBA one (readPixels can only read RGBA float targets).
SHADERS.copyRGBA = HEADER + `
uniform sampler2D tIn; void main(){ o = texelFetch(tIn, ivec2(gl_FragCoord.xy), 0); }`;

// ---------- drawing ----------
// Draws the container: each pixel is mapped into container coordinates, F is sampled
// bilinearly and the interface is anti-aliased over about one pixel.
// mode 0: liquids; 1: vorticity overlay; 2: speed overlay; 3: temperature; 4: blob colours and film drainage.
SHADERS.render = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D tF, tU, tV, tT; uniform ivec2 N; uniform float h, L, Hs;
uniform sampler2D tFilm; uniform float now;   // the films between blobs (BlobTracker.film) and the time since it was set
uniform sampler2D tC0, tC1, tC2, tC3; uniform int blobs;   // the wax's colours (blobs.ts), when in use
uniform vec2 tRange;                    // temperatures at the two ends of the heat colour scale (°C)
uniform vec2 res; uniform vec4 view;    // view = (x0, y0, metres per pixel, -)
uniform float X, th; uniform vec2 pivot; uniform int mode; uniform float wall;
uniform vec2 zones;                     // top of the heated zone, bottom of the cooled one (m)
out vec4 o;
float F(ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(tF,c,0).r; }
float Fbilinear(vec2 p){ vec2 q = p/h - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(F(i),F(i+ivec2(1,0)),f.x), mix(F(i+ivec2(0,1)),F(i+ivec2(1,1)),f.x), f.y); }
float U(ivec2 c){ c = clamp(c, ivec2(0), ivec2(N.x, N.y-1)); return texelFetch(tU,c,0).r; }
float V(ivec2 c){ c = clamp(c, ivec2(0), ivec2(N.x-1, N.y)); return texelFetch(tV,c,0).r; }
float Tc(ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(tT,c,0).r; }
float Tbilinear(vec2 p){ vec2 q = p/h - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(Tc(i),Tc(i+ivec2(1,0)),f.x), mix(Tc(i+ivec2(0,1)),Tc(i+ivec2(1,1)),f.x), f.y); }
// "inferno"-like colour scale, t in [0, 1] (polynomial fit to matplotlib's map)
vec3 heatColour(float t){
  t = clamp(t, 0.0, 1.0);
  const vec3 c0 = vec3(0.000218,0.001651,-0.019480), c1 = vec3(0.106513,0.563956,3.932712), c2 = vec3(11.602493,-3.972854,-15.942394);
  const vec3 c3 = vec3(-41.703996,17.436398,44.354145), c4 = vec3(77.162935,-33.402359,-81.807311), c5 = vec3(-71.319428,32.626064,73.209519);
  const vec3 c6 = vec3(25.131126,-12.242669,-23.070325);
  return clamp(c0+t*(c1+t*(c2+t*(c3+t*(c4+t*(c5+t*c6))))), 0.0, 1.0);
}
// the blob view: the wax and its outline, and the film's colours from fresh to about to break (the
// same as .legend i.film in style.css)
// The simulation's colour groups, in hues the film's scale does not use (the same as .legend .group
// in style.css): the outline, and FILL of it inside.
vec3 groupColour(int k){ return k == 0 ? vec3(0.78,0.54,0.34) : k == 1 ? vec3(0.60,0.46,0.90) : k == 2 ? vec3(0.90,0.50,0.74) : vec3(0.74,0.76,0.78); }
const float FILL = 0.32;
const vec3 OPEN = vec3(1.0,0.12,0.1);
vec3 filmColour(float d){ return d < 0.5 ? mix(vec3(0.2,0.45,1.0), vec3(0.1,0.85,0.55), 2.0*d) : mix(vec3(0.1,0.85,0.55), vec3(1.0,0.9,0.15), 2.0*d-1.0); }
void largestTwo(vec4 v, out int k1, out int k2){
  k1 = 0; for (int k=1; k<4; k++) if (v[k] > v[k1]) k1 = k;
  k2 = k1 == 0 ? 1 : 0; for (int k=0; k<4; k++) if (k != k1 && v[k] > v[k2]) k2 = k;
}
void main(){
  vec2 w = view.xy + gl_FragCoord.xy*view.z;            // lab coordinates (m), origin = container centre
  vec2 d = w - vec2(X, 0.0);
  float c = cos(th), s = sin(th);
  vec2 b = vec2(c*d.x + s*d.y, -s*d.x + c*d.y) + pivot; // container coordinates
  vec3 bg = mix(vec3(0.04,0.025,0.03), vec3(0.07,0.045,0.05), gl_FragCoord.y/res.y);
  float outside = max(max(-b.x, b.x-L), max(-b.y, b.y-Hs));
  if (outside > 0.0) {
    vec3 col = bg;
    if (outside < wall) {
      col = vec3(0.62,0.62,0.66) * (0.8 + 0.2*smoothstep(0.0, wall, outside));   // glass wall
      // the heated zone in red and the cooled one in blue, on the glass beside them
      if (b.y >= 0.0 && b.y < zones.x) col = mix(col, vec3(0.95,0.25,0.15), 0.55);
      if (b.y <= Hs && b.y > zones.y) col = mix(col, vec3(0.2,0.55,1.0), 0.55);
    }
    o = vec4(col,1); return;
  }
  float f = Fbilinear(b);
  float fw = max(fwidth(f), 1e-4);
  float a = clamp((f-0.5)/fw + 0.5, 0.0, 1.0);
  float edge = 1.0 - smoothstep(0.5, 1.6, abs(f-0.5)/fw);
  // lit from below: orange wax in violet-dyed liquid, both brightest near the lamp
  float yb = b.y/Hs;
  vec3 liquid = mix(vec3(0.46,0.17,0.52), vec3(0.24,0.08,0.30), yb);
  vec3 wax = mix(vec3(1.0,0.52,0.16), vec3(0.90,0.30,0.10), yb);
  vec3 col = mix(liquid, wax, a);
  float rim = 1.0 - smoothstep(0.5, 3.5, abs(f-0.5)/fw);
  col = mix(col, vec3(1.0,0.72,0.38), 0.45*rim*a);       // lighter rim where the wax is thin
  col = mix(col, vec3(0.16,0.05,0.08), 0.6*edge);        // thin dark boundary
  vec4 cs = vec4(f,0,0,0);                               // the colours here
  float split = 0.0;                                     // where two blobs of different colours meet
  if (blobs == 1) {
    vec2 q = b/h - 0.5; ivec2 i0 = clamp(ivec2(floor(q)), ivec2(0), N-2); vec2 fq = clamp(q - vec2(i0), 0.0, 1.0);
    #define BIL(t) mix(mix(texelFetch(t,i0,0).r,texelFetch(t,i0+ivec2(1,0),0).r,fq.x), mix(texelFetch(t,i0+ivec2(0,1),0).r,texelFetch(t,i0+ivec2(1,1),0).r,fq.x), fq.y)
    cs = vec4(BIL(tC0), BIL(tC1), BIL(tC2), BIL(tC3));
    #undef BIL
    float m1 = max(max(cs.x,cs.y),max(cs.z,cs.w));
    float m2 = cs.x == m1 ? max(max(cs.y,cs.z),cs.w) : cs.y == m1 ? max(max(cs.x,cs.z),cs.w) : cs.z == m1 ? max(max(cs.x,cs.y),cs.w) : max(max(cs.x,cs.y),cs.z);
    float dd = m1 - m2;
    bool joined = texelFetch(tFilm, clamp(ivec2(floor(b/h)), ivec2(0), N-1), 0).r <= now;   // the film has opened here
    if (m2 > 0.1 && !joined) split = 1.0 - smoothstep(0.5, 1.6, dd/max(fwidth(dd), 1e-4));
    col = mix(col, vec3(0.16,0.05,0.08), 0.75*split);
  }
  if (mode == 3) {
    // temperature, with isotherms every 5 °C in the liquid and every 1 °C inside the wax (to show
    // its cooler skin), and the wax outline
    float T = Tbilinear(b), every = a > 0.5 ? 1.0 : 5.0;
    col = heatColour((T - tRange.x)/(tRange.y - tRange.x));
    float iso = abs(fract((T - tRange.x)/every + 0.5) - 0.5)*every/max(fwidth(T), 1e-6);
    col = mix(col, vec3(1.0), 0.25*(1.0 - smoothstep(0.5, 1.5, iso)));
    col = mix(col, vec3(0.75,0.95,1.0), 0.8*max(edge, split));
  } else if (mode == 4) {
    // each blob in the colour of its group, muted, and the film between two touching ones by how far it has drained
    int k1, k2; largestTwo(cs, k1, k2);
    col = mix(mix(vec3(0.05,0.05,0.07), liquid, 0.18), FILL*groupColour(k1), a);
    col = mix(col, groupColour(k1), edge);
    if (blobs == 1) {
      // the colours within R cells, by distance: where the largest two are equal is the middle of the
      // film, drawn as a line as wide as the outline in the heat view
      float R = clamp(3.0*float(N.x)/128.0, 1.5, 3.0);
      vec2 q = b/h - 0.5; ivec2 i0 = ivec2(floor(q)); vec4 s = vec4(0); float film = 0.0, total = 0.0;
      for (int dy=-2; dy<=3; dy++) for (int dx=-2; dx<=3; dx++) {
        ivec2 k = i0 + ivec2(dx,dy); vec2 r = q - vec2(k);
        if (all(greaterThanEqual(k, ivec2(0))) && all(lessThan(k, N))) {
          float near = max(1.0 - dot(r,r)/(R*R), 0.0); vec2 m = texelFetch(tFilm,k,0).rg;
          total += near; s += near*vec4(texelFetch(tC0,k,0).r, texelFetch(tC1,k,0).r, texelFetch(tC2,k,0).r, texelFetch(tC3,k,0).r);
          if (m.g >= 0.0) film += near;
        }
      }
      largestTwo(s, k1, k2);
      float mid = (s[min(k1,k2)] - s[max(k1,k2)])/max(s[k1]+s[k2], 1e-6), line = 1.0 - smoothstep(0.5, 1.6, abs(mid)/max(fwidth(mid), 1e-4));
      // the film here: of its cells straight across it, the most drained (that is where it breaks), and whether it has opened
      vec2 across = vec2(dFdx(mid), dFdy(mid)); across /= max(length(across), 1e-12);
      float drained = -1.0; bool opened = false;
      for (int dy=-2; dy<=3; dy++) for (int dx=-2; dx<=3; dx++) {
        ivec2 k = i0 + ivec2(dx,dy); vec2 r = q - vec2(k);
        if (any(lessThan(k, ivec2(0))) || any(greaterThanEqual(k, N)) || abs(r.x*across.y - r.y*across.x) > 0.6 || abs(dot(r,across)) > 2.0) continue;
        vec2 m = texelFetch(tFilm,k,0).rg;
        if (m.g >= 0.0) { drained = max(drained, m.g); opened = opened || m.r <= now; }
      }
      if (film > 0.3*total && f > 0.4 && s[k2] > 0.2*s[k1])
        col = mix(col, FILL*groupColour(k1), smoothstep(0.3, 0.45, film/total)*(1.0 - smoothstep(0.3, 0.6, abs(mid))));   // the blobs up to the line: the film's own width is the grid's, not real
      if (drained >= 0.0 && s[k2] > 0.2*s[k1] && s[k1]+s[k2] > 0.3*total) col = mix(col, opened ? OPEN : filmColour(min(drained, 1.0)), line);
    }
  } else if (mode > 0) {
    ivec2 k = ivec2(floor(b/h + 0.5));
    float vort = ((V(k) - V(k-ivec2(1,0))) - (U(k) - U(k-ivec2(0,1))))/h;
    ivec2 ic = ivec2(floor(b/h));
    float uc = 0.5*(U(ic)+U(ic+ivec2(1,0))), vc = 0.5*(V(ic)+V(ic+ivec2(0,1)));
    vec3 g = vec3(0.10,0.12,0.14);
    vec3 m;
    if (mode == 1) {
      float t = clamp(vort/2.0, -1.0, 1.0);
      m = t > 0.0 ? mix(g, vec3(1.0,0.35,0.2), sqrt(t)) : mix(g, vec3(0.2,0.75,1.0), sqrt(-t));
    } else {
      float t = clamp(length(vec2(uc,vc))/0.01, 0.0, 1.0);   // full scale 10 mm/s
      m = mix(vec3(0.05,0.05,0.12), vec3(0.95,0.9,0.4), sqrt(t));
    }
    col = mix(m, col, 0.18);
    col = mix(col, vec3(0.0), 0.6*edge);
  }
  o = vec4(pow(col, vec3(0.95)), 1);
}`;


export const FULLSCREEN_TRIANGLE = `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.0-1.0,0,1); }`;

// momentum with the summed tension of the colours (SHADERS.tension) in place of the single field's
const blobMomentum = (src: string, kf: string, tension: string, ch: string) => {
  if (!src.includes(kf) || !src.includes(tension)) throw new Error('blobMomentum: kernel changed');
  return src.replace('uniform sampler2D tU,', 'uniform sampler2D tTen, tU,').replace(kf, '')
    .replace(tension, `float tension = texelFetch(tTen,c,0).${ch}/rho;`);
};
SHADERS.momentumUBlobs = blobMomentum(SHADERS.momentumU,
  'float kf = faceCurvature(texelFetch(tK,ivec2(i-1,j),0), texelFetch(tK,ivec2(i,j),0));',
  'float tension = sigmaAt(0.5*(Tl+Tr))*kf*(Fr-Fl)/(h*rho);', 'r');
SHADERS.momentumVBlobs = blobMomentum(SHADERS.momentumV,
  'float kf = faceCurvature(texelFetch(tK,ivec2(i,j-1),0), texelFetch(tK,ivec2(i,j),0));',
  'float tension = sigmaAt(0.5*(Tb+Tt))*kf*(Ft-Fb)/(h*rho);', 'g');
