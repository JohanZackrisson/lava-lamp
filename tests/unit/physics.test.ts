// Engine-independent helpers in src/sim/physics.ts.
import { describe, expect, it } from 'vitest';
import {
  DEFAULTS, DIRECT_SOLVE_CELLS, advanceBy, bodyForcing, cutVolume, gridLayout, initialVolumeFraction,
  interfacialOmega, multigridLevels, reductionChain, sorOmega, stableTimeStep, timeStepLimits, type SimParams,
} from '../../src/sim/physics';
import { WATER_OIL } from '../shared/reference';

const params = (over: Partial<SimParams> = {}): SimParams => ({ ...DEFAULTS, ...WATER_OIL, ...over });
const sum = (a: Float32Array) => a.reduce((s, v) => s + v, 0);

describe('cutVolume (area of the unit square below a line)', () => {
  const normals = [[0.5, 0.5], [0.2, 0.8], [0.9, 0.1], [1, 0], [0.37, 0.63]];

  it('is 0 below the square and 1 above it', () => {
    for (const [m1, m2] of normals) {
      expect(cutVolume(m1, m2, -0.1)).toBe(0);
      expect(cutVolume(m1, m2, 1.1)).toBe(1);
    }
  });

  it('is point-symmetric: V(a) + V(1 - a) = 1', () => {
    for (const [m1, m2] of normals) for (let a = 0; a <= 1; a += 0.05) {
      expect(cutVolume(m1, m2, a) + cutVolume(m1, m2, 1 - a)).toBeCloseTo(1, 12);
    }
  });

  it('does not depend on which component is which', () => {
    for (const [m1, m2] of normals) for (let a = 0; a <= 1; a += 0.1) {
      expect(cutVolume(m1, m2, a)).toBeCloseTo(cutVolume(m2, m1, a), 12);
    }
  });

  it('increases with the line constant', () => {
    for (const [m1, m2] of normals) {
      let prev = -1;
      for (let a = 0; a <= 1; a += 0.01) { const v = cutVolume(m1, m2, a); expect(v).toBeGreaterThanOrEqual(prev); prev = v; }
    }
  });

  it('matches the exact triangle area for a 45° line', () => {
    // x/2 + y/2 = a  cuts off a right triangle with legs 2a when a < 1/2
    expect(cutVolume(0.5, 0.5, 0.2)).toBeCloseTo((2 * 0.2) ** 2 / 2, 12);
  });
});

describe('initialVolumeFraction', () => {
  const setup = (over: Partial<SimParams>) => {
    const p = params({ nx: 64, L: 0.5, H: 0.125, ...over });
    const g = gridLayout(p);
    return { g, F: initialVolumeFraction(p, g.nx, g.ny, g.h, g.Hs) };
  };

  it('fills the lower half for a flat interface', () => {
    const { g, F } = setup({});
    expect(sum(F)).toBeCloseTo(g.nx * g.ny / 2, 3);
    expect(F[0]).toBe(1);                               // bottom-left cell: water
    expect(F[F.length - 1]).toBe(0);                    // top-right cell: oil
  });

  it('keeps half the tank full of water when tilted (the line passes through the centre)', () => {
    for (const initTilt of [-8, 3, 8]) {
      const { g, F } = setup({ initTilt });
      expect(sum(F) / (g.nx * g.ny)).toBeCloseTo(0.5, 5);
    }
  });

  it('keeps half the tank full of water for a cosine wave', () => {
    const { g, F } = setup({ initWaveAmp: 0.01, initWaveMode: 1 });
    expect(sum(F) / (g.nx * g.ny)).toBeCloseTo(0.5, 4);
  });

  it('gives a drop of area πR²', () => {
    const R = 0.02;
    const { g, F } = setup({ init: 'drop', dropR: R, L: 0.1, H: 0.1 });
    expect(sum(F) * g.h * g.h / (Math.PI * R * R)).toBeCloseTo(1, 3);
  });

  it('adds a wax layer under the cap for two layers', () => {
    const flat = setup({ initLevel: 0.15 }), { g, F } = setup({ init: 'layers', initLevel: 0.15, initTop: 0.05 });
    expect(sum(F) / (g.nx * g.ny)).toBeCloseTo(0.2, 5);                        // 15% at the bottom, 5% at the top
    expect(sum(F) - sum(flat.F)).toBeCloseTo(0.05 * g.nx * g.ny, 3);
    expect(F[F.length - 1]).toBeCloseTo(Math.min(1, 0.05 * g.ny), 5);           // top-right cell: wax
    expect(F[Math.floor(g.ny / 2) * g.nx]).toBe(0);                             // halfway up: liquid
    for (const v of F) { expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThanOrEqual(1); }
  });

  it('stays within [0, 1]', () => {
    const { F } = setup({ initTilt: 5 });
    for (const v of F) { expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThanOrEqual(1); }
  });
});

describe('grid and multigrid layout', () => {
  it('rounds the grid so it halves cleanly', () => {
    for (const nx of [100, 256, 500, 1024]) {
      const g = gridLayout(params({ nx }));
      expect(g.nx % 16).toBe(0);
      expect(g.ny % 8).toBe(0);
      expect(g.h).toBeCloseTo(DEFAULTS.L / g.nx, 15);
      expect(g.Hs).toBeCloseTo(g.ny * g.h, 15);
    }
  });

  it('coarsens down to a level small enough for the direct solve', () => {
    for (const nx of [256, 512, 768, 1024]) {
      const g = gridLayout(params({ nx }));
      const levels = multigridLevels(g.nx, g.ny, g.h);
      const last = levels[levels.length - 1];
      expect(last.w * last.h).toBeLessThanOrEqual(DIRECT_SOLVE_CELLS);
      levels.slice(1).forEach((L, i) => {
        expect(L.w * 2).toBe(levels[i].w);
        expect(L.hl).toBeCloseTo(levels[i].hl * 2, 15);
      });
    }
  });

  it('reduces the statistics down to one value', () => {
    const chain = reductionChain(512, 128);
    expect(chain[0]).toEqual({ w: 512, h: 128 });
    expect(chain[chain.length - 1]).toEqual({ w: 1, h: 1 });
  });

  it('uses an over-relaxation factor between 1 and 2', () => {
    expect(sorOmega(8, 8)).toBeGreaterThan(1);
    expect(sorOmega(8, 8)).toBeLessThan(2);
  });
});

describe('bodyForcing', () => {
  it('is plain gravity: the container stands still', () => {
    const f = bodyForcing(params(), 0.25);
    expect(f.G).toEqual([0, -DEFAULTS.g]);
    expect(f.thd).toBe(0);
    expect(f.thdd).toBe(0);
  });
});

describe('stableTimeStep', () => {
  it('is the smallest of the capillary, viscous and advective limits', () => {
    const p = params(), h = 1 / 512;
    const slow = stableTimeStep(p, h, 0);
    const fast = stableTimeStep(p, h, 10);
    expect(fast).toBeCloseTo(p.cfl * h / 10, 15);      // advection limits at 10 m/s
    expect(slow).toBeGreaterThan(fast);
    expect(stableTimeStep(params({ sigma: 0.2 }), h, 0)).toBeLessThan(slow);   // stiffer capillary waves
  });
});

describe('advanceBy', () => {
  it('covers the interval with equal steps no larger than the stable step', () => {
    const dts: number[] = [];
    const sim = { maxStableDt: () => 0.003, step: (dt: number) => { dts.push(dt); } };
    expect(advanceBy(sim, 0.01, 100)).toBe(4);
    expect(dts.reduce((a, b) => a + b, 0)).toBeCloseTo(0.01, 15);
    for (const dt of dts) expect(dt).toBeCloseTo(0.0025, 15);
  });

  it('stops at maxSteps', () => {
    const sim = { maxStableDt: () => 0.001, step: () => {} };
    expect(advanceBy(sim, 1, 7)).toBe(7);
  });
});

describe('interfacialOmega (linear two-layer theory)', () => {
  const water = { rho1: 998, rho2: 850, h1: 0.1, h2: 0.1, sigma: 0, g: 9.81 };

  it('is zero for equal densities without surface tension', () => {
    expect(interfacialOmega(10, { ...water, rho2: 998 })).toBe(0);
  });

  it('matches the deep-layer limit ω² = (ρ1 - ρ2) g k / (ρ1 + ρ2)', () => {
    const k = 200;   // kh = 20: both layers effectively infinitely deep
    expect(interfacialOmega(k, water) ** 2).toBeCloseTo((998 - 850) * 9.81 * k / (998 + 850), 6);
  });

  it('gives the 6.6 s resonance of the default tank', () => {
    const T = 2 * Math.PI / interfacialOmega(Math.PI / 1.0, { ...water, h1: 0.125, h2: 0.125, sigma: 0.05 });
    expect(T * 1.012).toBeCloseTo(6.6, 1);
  });
});

describe('lava lamp defaults', () => {
  it('start with cold wax slightly denser than the liquid', () => {
    expect(DEFAULTS.rho1).toBeGreaterThan(DEFAULTS.rho2);
    expect((DEFAULTS.rho1 - DEFAULTS.rho2) / DEFAULTS.rho2).toBeLessThan(0.1);   // under 10%
  });

  it('fill the bottom initLevel of the container with wax', () => {
    const g = gridLayout(DEFAULTS);
    const F = initialVolumeFraction(DEFAULTS, g.nx, g.ny, g.h, g.Hs);
    expect(sum(F) / (g.nx * g.ny)).toBeCloseTo(DEFAULTS.initLevel, 6);
    expect(F[0]).toBe(1);                         // bottom row: wax
    expect(F[F.length - 1]).toBe(0);              // top row: liquid
  });
});

describe('heat', () => {
  it('puts exactly the bulb power times its efficiency, per metre of depth, into the whole heated zone', async () => {
    const { lampPeakFlux, heatInput } = await import('../../src/sim/physics');
    for (const heatZone of [0, 0.1, 0.5, 0.7]) {
      const p = { ...DEFAULTS, lampWidth: 0.15, heatZone, coolZone: 0.25 }, g = gridLayout(p), q0 = lampPeakFlux(p, g.nx, g.ny, g.h), s = p.lampWidth * p.L;
      let total = 0, rows = 0;
      for (let j = 0; j < g.ny; j++) if (j === 0 || (j + 0.5) * g.h < Math.min(heatZone, 0.7) * g.Hs) {
        rows++;
        for (let i = 0; i < g.nx; i++) total += q0 * Math.exp(-(((i + 0.5) * g.h - p.L / 2) ** 2) / (2 * s * s)) * g.h * g.h;
      }
      expect(rows).toBe(heatZone ? Math.round(Math.min(heatZone, 0.7) * g.ny) : 1);   // 0.7 = 0.95 - coolZone
      expect(total).toBeCloseTo(heatInput(p), 9);
    }
    expect(heatInput(DEFAULTS)).toBeCloseTo(DEFAULTS.lampPower * 0.5 / 0.1, 9);
  });

  it('limits the time step for explicit conduction', () => {
    const p = { ...DEFAULTS }, h = 1e-3;
    const l = timeStepLimits(p, h, 0);
    const alpha = Math.max(p.k1 / (p.rho1 * p.cp1), p.k2 / (p.rho2 * p.cp2));
    expect(l.thermal).toBeCloseTo(0.8 * h * h / (4 * alpha), 9);
    expect(stableTimeStep(p, h, 0)).toBeLessThanOrEqual(l.thermal);
  });
});

describe('wax behaviour', () => {
  it('melts linearly across the melt range, and stores the latent heat there', async () => {
    const { moltenFraction, enthalpy } = await import('../../src/sim/physics');
    const p = { ...DEFAULTS, thermalSpeedup: 1, realConduction: false };   // real heat capacities
    expect(moltenFraction(p, p.Tsolid - 1)).toBe(0);
    expect(moltenFraction(p, (p.Tsolid + p.Tliquid) / 2)).toBeCloseTo(0.5, 12);
    expect(moltenFraction(p, p.Tliquid + 1)).toBe(1);
    // from just below to just above the melt range: sensible heat plus all the latent heat
    const dH = enthalpy(p, 1, p.Tliquid + 1) - enthalpy(p, 1, p.Tsolid - 1);
    expect(dH).toBeCloseTo(p.rho1 * (p.cp1 * (p.Tliquid - p.Tsolid + 2) + p.latent), 3);
    expect(enthalpy(p, 0, p.Troom)).toBe(0);
  });

  it('cools the whole top zone as much as the walls and cap would at a uniform temperature', async () => {
    const { coolZoneLoss, inCoolZone } = await import('../../src/sim/physics');
    for (const coolZone of [1 / 3, 0.05, 0.5]) {
      const p = { ...DEFAULTS, coolZone, hFan: 30, hCap: 20 }, g = gridLayout(p);
      let rows = 0;
      for (let j = 0; j < g.ny; j++) if (inCoolZone(p, j, g.ny, g.h)) rows++;
      const Z = rows * g.h, { hv, y0 } = coolZoneLoss(p, g.ny, g.h);
      const zoneTotal = hv * g.nx * g.h * Z;                          // W/m per K over every zone cell
      expect(zoneTotal).toBeCloseTo(2 * Z * p.hFan + p.L * (p.hCap + p.hFan), 9);
      expect(y0).toBeCloseTo((1 - coolZone) * g.Hs, 12);
      expect(coolZoneLoss({ ...p, coolWhole: false }, g.ny, g.h).hv).toBe(0);
    }
  });

  it('slows conduction with the time-lapse only when realConduction is set', async () => {
    const { thermalProperties } = await import('../../src/sim/physics');
    const fast = { ...DEFAULTS, thermalSpeedup: 30, realConduction: false }, real = { ...fast, realConduction: true };
    expect(thermalProperties(fast).k1).toBe(DEFAULTS.k1);
    expect(thermalProperties(real).k1).toBeCloseTo(DEFAULTS.k1 / 30, 12);
    expect(thermalProperties(real).k2).toBeCloseTo(DEFAULTS.k2 / 30, 12);
    // real diffusivity: k/ρc as without the time-lapse
    const a = (p: typeof DEFAULTS) => { const t = thermalProperties(p); return [t.k1 / t.rc1, t.k2 / t.rc2]; };
    a(real).forEach((v, i) => expect(v).toBeCloseTo(a(DEFAULTS)[i], 15));
    // and the thermal time-step limit is back to the real one
    expect(timeStepLimits(real, 1e-3, 0.01).thermal).toBeCloseTo(timeStepLimits(DEFAULTS, 1e-3, 0.01).thermal, 9);
    expect(timeStepLimits({ ...DEFAULTS, k2: 0.05 }, 1e-3, 0.01).thermal).toBeGreaterThan(timeStepLimits(DEFAULTS, 1e-3, 0.01).thermal);
  });

  it('solves the wax density that puts the crossover at a chosen temperature', async () => {
    const { crossoverTemperature, waxDensityForCrossover, buoyancySensitivity } = await import('../../src/sim/physics');
    for (const [beta1, beta2, Tc] of [[6.8e-4, 5.7e-4, 50], [1.5e-3, 5.7e-4, 45], [4e-3, 2e-3, 35], [2e-4, 1e-3, 60]]) {
      const p = { ...DEFAULTS, beta1, beta2 };
      const rho1 = waxDensityForCrossover(p, Tc);
      expect(crossoverTemperature({ ...p, rho1 })).toBeCloseTo(Tc, 9);
    }
    // the defaults round-trip to the default wax density
    expect(waxDensityForCrossover(DEFAULTS, crossoverTemperature(DEFAULTS))).toBeCloseTo(DEFAULTS.rho1, 9);
    expect(buoyancySensitivity(DEFAULTS)).toBeCloseTo(DEFAULTS.rho1 * DEFAULTS.beta1 - DEFAULTS.rho2 * DEFAULTS.beta2, 12);
  });

  it('speeds heat up by the thermal time-lapse factor', async () => {
    const { enthalpy, heatCapacity } = await import('../../src/sim/physics');
    const p = { ...DEFAULTS, thermalSpeedup: 1, realConduction: false }, q = { ...p, thermalSpeedup: 30 };
    for (const [F, T] of [[1, 45], [1, 60], [0, 60], [0.3, 44]]) expect(enthalpy(q, F, T)).toBeCloseTo(enthalpy(p, F, T) / 30, 6);
    expect(heatCapacity(q, 0.5)).toBeCloseTo(heatCapacity(p, 0.5) / 30, 6);
    const h = 1e-3;
    expect(timeStepLimits(q, h, 0.01).thermal).toBeCloseTo(timeStepLimits(p, h, 0.01).thermal / 30, 12);
    expect(timeStepLimits(q, h, 0.01).viscous).toBe(timeStepLimits(p, h, 0.01).viscous);   // the flow is unchanged
  });

  it('thins both liquids and lowers the tension as they warm', async () => {
    const { viscosityAt, sigmaAt } = await import('../../src/sim/physics');
    const p = { ...DEFAULTS };
    expect(viscosityAt(p, 1, p.Tmu)).toBeCloseTo(p.mu1, 12);
    expect(viscosityAt(p, 1, 70)).toBeLessThan(p.mu1);
    expect(viscosityAt(p, 1, 20)).toBe(viscosityAt(p, 1, p.Tliquid));   // below the melt range the drag takes over
    expect(viscosityAt(p, 2, 20) / viscosityAt(p, 2, 50)).toBeGreaterThan(1.8);
    expect(sigmaAt(p, 60)).toBeLessThan(sigmaAt(p, 40));
  });

  it('reads out the surface tension at the coldest and hottest temperatures', async () => {
    const { tensionRange, timeStepLimits } = await import('../../src/sim/physics');
    const p = { ...DEFAULTS, sigma: 0.01, sigmaSlope: 0.01, Tmu: 50 };
    const r = tensionRange(p, 60, 30);                  // either order
    expect(r.cold).toBeCloseTo(0.012, 12);              // 20 °C below 50: +20 %
    expect(r.hot).toBeCloseTo(0.009, 12);               // 10 °C above: −10 %
    expect(tensionRange({ ...p, sigmaSlope: 0 }, 30, 60)).toEqual({ cold: 0.01, hot: 0.01 });
    expect(tensionRange({ ...p, sigmaSlope: 0.03 }, 20, 90).hot).toBeCloseTo(0.001, 12);  // floor: a tenth
    // the capillary step limit follows the tension live, using its value at the coldest the lamp can get
    const h = 0.1 / 128, dt = (q: typeof p) => timeStepLimits(q, h, 0).capillary;
    expect(dt({ ...p, sigma: 0.04 }) / dt(p)).toBeCloseTo(0.5, 6);
    const steep = { ...p, sigmaSlope: 0.03 }, Tcold = Math.min(p.Troom, p.Tinit) - 5;
    expect(dt(steep)).toBeCloseTo(Math.sqrt((p.rho1 + p.rho2) / 2 * h ** 3 / (2 * Math.PI * tensionRange(steep, Tcold, 80).cold)) * p.capf, 12);
  });
});

describe('snapshots and a warm start', () => {
  it('serialises a state and reads it back exactly', async () => {
    const { serializeState, parseState } = await import('../../src/sim/state');
    const p = { ...DEFAULTS, nx: 16, H: 0.05, L: 0.02 }, g = gridLayout(p);
    const rnd = (n: number) => Float32Array.from({ length: n }, (_, i) => Math.sin(i * 1.3) * 1e-3 + i);
    const s = { params: p, time: 12.5, steps: 300, fields: {
      F: rnd(g.nx * g.ny), T: rnd(g.nx * g.ny), U: rnd((g.nx + 1) * g.ny), V: rnd(g.nx * (g.ny + 1)), P: rnd(g.nx * g.ny), W: rnd(g.nx * g.ny) } };
    const back = parseState(serializeState(s));
    expect(back.time).toBe(12.5); expect(back.params.nx).toBe(16);
    for (const k of ['F', 'T', 'U', 'V', 'P', 'W'] as const) expect(Array.from(back.fields[k]!)).toEqual(Array.from(s.fields[k]));
    expect(() => parseState('{"format":"other"}')).toThrow();
  });

  it('estimates the warm lamp where the bulb balances the losses', async () => {
    const { warmEquilibrium, heatInput } = await import('../../src/sim/physics');
    const p = { ...DEFAULTS }, Hs = 0.3, T = warmEquilibrium(p, Hs);
    const loss = (2 * 0.9 * Hs * p.hWall + 2 * p.coolZone * Hs * p.hFan + p.L * (p.hCap + p.hFan)) * (T - p.Troom);
    expect(loss).toBeCloseTo(heatInput(p), 6);
    expect(T).toBeGreaterThan(40); expect(T).toBeLessThan(65);   // where real lamps run
  });
});
