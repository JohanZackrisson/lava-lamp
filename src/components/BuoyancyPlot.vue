<script setup lang="ts">
// Buoyancy of the wax against temperature: how much lighter (above zero, it rises) or heavier
// (below zero, it sinks) than the liquid at the same temperature, in kg/m³, from the current
// settings, over 40–60 °C, the range a running lamp works in. The band shows the temperatures in the lamp now. Set wax is far heavier than molten
// wax, so the axis has two scales: the upper part covers molten wax, and below a break a
// compressed scale covers the set wax down to its heaviest.
import { computed, ref } from 'vue';
import { hud, settings } from '../controller';
import { DEFAULTS, densityAt, moltenFraction, type SimParams } from '../sim';

const W = 640, H = 240, M = { l: 52, r: 14, t: 14, b: 32 };
const T0 = 40, T1 = 60;
const SPLIT = 0.62;   // share of the plot's height for the upper (molten wax) scale
const x = (T: number) => M.l + (T - T0) / (T1 - T0) * (W - M.l - M.r);

const params = computed(() => ({ ...DEFAULTS, ...settings }) as SimParams);
/** liquid density minus wax density at T (kg/m³): positive, the wax rises */
const lift = (p: SimParams, T: number) =>
  densityAt(p, 2, T) - densityAt(p, 1, T) * (1 + (p.meltShrink ?? 0) * (1 - moltenFraction(p, T)));

const scale = computed(() => {
  const p = params.value;
  // upper scale: molten wax over the whole range; lower scale: down to the heaviest set wax
  const a = Math.abs(densityAt(p, 2, T0) - densityAt(p, 1, T0)), b = Math.abs(densityAt(p, 2, T1) - densityAt(p, 1, T1));
  const m = Math.max(a, b, 0.5) * 1.1;
  let low = 0;
  for (let T = T0; T <= T1; T += 0.25) low = Math.min(low, lift(p, T));
  const broken = low < -m * 1.05;
  return { min: -m, max: m, low: broken ? low * 1.05 : -m, broken };
});
const plotH = H - M.t - M.b;
const yBreak = computed(() => M.t + (scale.value.broken ? SPLIT : 1) * plotH);
const y = (v: number) => {
  const { min, max, low, broken } = scale.value;
  if (!broken || v >= min) return M.t + (max - Math.min(max, Math.max(min, v))) / (max - min) * (yBreak.value - M.t);
  return yBreak.value + (min - Math.max(low, v)) / (min - low) * (H - M.b - yBreak.value);
};

const line = computed(() => {
  const p = params.value, pts: string[] = [];
  for (let T = T1; T >= T0 - 1e-9; T -= 0.25) pts.push(`${x(T).toFixed(1)},${y(lift(p, T)).toFixed(1)}`);
  return pts.join(' ');
});
const crossover = computed(() => settings.crossover);
const ticksY = computed(() => {
  const { max, low, broken } = scale.value, step = niceStep(max / 2);
  const out: number[] = [];
  for (let v = -Math.floor(max / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(6));
  if (broken) {   // the compressed scale: a few round values between the break and the bottom
    const s2 = niceStep(-low / 3);
    for (let v = -s2; v >= low; v -= s2) if (y(v) - yBreak.value > 14) out.push(+v.toFixed(6));
  }
  return out;
});
function niceStep(v: number) {
  const e = 10 ** Math.floor(Math.log10(v)), f = v / e;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * e;
}
const ticksX = [40, 45, 50, 55, 60];
const band = computed(() => hud.Tmax > hud.Tmin
  ? { x: x(Math.max(T0, hud.Tmin)), w: Math.max(1, x(Math.min(T1, hud.Tmax)) - x(Math.max(T0, hud.Tmin))) } : null);
const melt = computed(() => ({ x: x(Math.max(T0, params.value.Tsolid)), w: x(Math.min(T1, params.value.Tliquid)) - x(Math.max(T0, params.value.Tsolid)) }));

// hover: crosshair and read-out at the pointer's temperature
const hoverT = ref<number | null>(null);
function move(e: PointerEvent) {
  const svg = e.currentTarget as SVGSVGElement, r = svg.getBoundingClientRect();
  const px = (e.clientX - r.left) / r.width * W;
  const T = T0 + (px - M.l) / (W - M.l - M.r) * (T1 - T0);
  hoverT.value = T >= T0 && T <= T1 ? Math.round(T * 2) / 2 : null;
}
const hover = computed(() => {
  if (hoverT.value === null) return null;
  const v = lift(params.value, hoverT.value);
  return { T: hoverT.value, v, x: x(hoverT.value), y: y(v),
    text: `${hoverT.value.toFixed(1)} °C: wax ${Math.abs(v).toFixed(2)} kg/m³ ${v >= 0 ? 'lighter (rises)' : 'heavier (sinks)'}` };
});
const fmt = (v: number) => v === 0 ? '0' : (v > 0 ? '+' : '') + (Math.abs(v) < 1 ? v.toFixed(1) : v.toFixed(0));
</script>

<template>
  <figure class="plot">
    <figcaption>Buoyancy of the wax against temperature <span>(liquid minus wax density, kg/m³; above zero the wax rises)</span></figcaption>
    <svg :viewBox="`0 0 ${W} ${H}`" role="img" aria-label="Buoyancy of the wax against temperature"
         @pointermove="move" @pointerleave="hoverT = null">
      <rect :x="melt.x" :y="M.t" :width="Math.max(0, melt.w)" :height="H - M.t - M.b" class="melt" />
      <text :x="melt.x + 4" :y="M.t + 12" class="note">melting</text>
      <rect v-if="band" :x="band.x" :y="M.t" :width="band.w" :height="H - M.t - M.b" class="band" />
      <g class="grid">
        <line v-for="v in ticksY" :key="'y' + v" :x1="M.l" :x2="W - M.r" :y1="y(v)" :y2="y(v)" :class="{ zero: v === 0 }" />
      </g>
      <g class="axis">
        <text v-for="v in ticksY" :key="'ty' + v" :x="M.l - 6" :y="y(v) + 4" text-anchor="end">{{ fmt(v) }}</text>
        <text v-for="T in ticksX" :key="'tx' + T" :x="x(T)" :y="H - M.b + 18" text-anchor="middle">{{ T }} °C</text>
      </g>
      <line v-if="crossover > T0 && crossover < T1" :x1="x(crossover)" :x2="x(crossover)" :y1="M.t" :y2="H - M.b" class="cross" />
      <text v-if="crossover > T0 && crossover < T1" :x="x(crossover) + 5" :y="M.t + 12" class="note">crossover {{ crossover.toFixed(1) }} °C</text>
      <g v-if="scale.broken">
        <line :x1="M.l" :x2="W - M.r" :y1="yBreak" :y2="yBreak" class="brk" />
        <text :x="W - M.r - 4" :y="yBreak + 13" text-anchor="end" class="note">scale compressed below</text>
      </g>
      <polyline :points="line" class="curve" />
      <text v-if="band" :x="band.x - 5" :y="M.t + 12" text-anchor="end" class="note">in the lamp now</text>
      <g v-if="hover">
        <line :x1="hover.x" :x2="hover.x" :y1="M.t" :y2="H - M.b" class="hair" />
        <circle :cx="hover.x" :cy="hover.y" r="4" class="dot" />
      </g>
    </svg>
    <p class="readout">{{ hover ? hover.text : 'Point at the plot to read a temperature.' }}</p>
  </figure>
</template>

<style scoped>
.plot{margin:12px 0 0;background:#0a0608;border:1px solid var(--line);border-radius:10px;padding:10px 14px}
figcaption{font-size:14px;color:var(--ink);margin-bottom:4px}
figcaption span{color:var(--mute)}
svg{display:block;width:100%;height:auto;touch-action:none}
.grid line{stroke:var(--line);stroke-width:1}
.grid line.zero{stroke:var(--mute);stroke-width:1}
.axis text,.note{fill:var(--mute);font-size:11px}
.curve{fill:none;stroke:var(--oil);stroke-width:2;stroke-linejoin:round}
.cross{stroke:var(--mute);stroke-dasharray:3 3}
.band{fill:#ff7a3d14}
.melt{fill:#ffffff08}
.brk{stroke:var(--mute);stroke-dasharray:6 4;stroke-width:1}
.hair{stroke:var(--mute);stroke-width:1}
.dot{fill:var(--oil);stroke:#0a0608;stroke-width:2}
.readout{margin:4px 0 0;font-size:13px;color:var(--mute);min-height:1.4em}
</style>
