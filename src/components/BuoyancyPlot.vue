<script setup lang="ts">
// Buoyancy of the wax against temperature: how much lighter (above zero, it rises) or heavier
// (below zero, it sinks) than the liquid at the same temperature, in kg/m³, from the current
// settings. The band shows the temperatures in the lamp now. Below the melt range set wax is
// meltShrink heavier, far off this scale, so the line is cut there and labelled.
import { computed, ref } from 'vue';
import { hud, settings } from '../controller';
import { DEFAULTS, densityAt, moltenFraction, type SimParams } from '../sim';

const W = 640, H = 200, M = { l: 52, r: 14, t: 14, b: 32 };
const T0 = 20, T1 = 70;
const x = (T: number) => M.l + (T - T0) / (T1 - T0) * (W - M.l - M.r);

const params = computed(() => ({ ...DEFAULTS, ...settings }) as SimParams);
/** liquid density minus wax density at T (kg/m³): positive, the wax rises */
const lift = (p: SimParams, T: number) =>
  densityAt(p, 2, T) - densityAt(p, 1, T) * (1 + (p.meltShrink ?? 0) * (1 - moltenFraction(p, T)));

const scale = computed(() => {
  const p = params.value;
  // the scale covers molten wax over the whole range; set wax drops off the bottom
  const a = Math.abs(densityAt(p, 2, T0) - densityAt(p, 1, T0)), b = Math.abs(densityAt(p, 2, T1) - densityAt(p, 1, T1));
  const m = Math.max(a, b, 0.5) * 1.1;
  return { min: -m, max: m };
});
const y = (v: number) => {
  const { min, max } = scale.value;
  return M.t + (max - Math.min(max, Math.max(min, v))) / (max - min) * (H - M.t - M.b);
};

// the line, cut where it leaves the scale (set wax), and where it leaves it (°C)
const line = computed(() => {
  const p = params.value, { min, max } = scale.value, pts: string[] = [];
  let off: number | null = null;
  for (let T = T1; T >= T0 - 1e-9; T -= 0.25) {
    const v = lift(p, T);
    if (v < min || v > max) { off = T; break; }
    pts.push(`${x(T).toFixed(1)},${y(v).toFixed(1)}`);
  }
  return { points: pts.join(' '), off };
});
const crossover = computed(() => settings.crossover);
const ticksY = computed(() => {
  const { max } = scale.value, step = niceStep(max / 2);
  const out: number[] = [];
  for (let v = -Math.floor(max / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
});
function niceStep(v: number) {
  const e = 10 ** Math.floor(Math.log10(v)), f = v / e;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * e;
}
const ticksX = [20, 30, 40, 50, 60, 70];
const band = computed(() => hud.Tmax > hud.Tmin
  ? { x: x(Math.max(T0, hud.Tmin)), w: Math.max(1, x(Math.min(T1, hud.Tmax)) - x(Math.max(T0, hud.Tmin))) } : null);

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
      <polyline :points="line.points" class="curve" />
      <text v-if="line.off !== null" :x="x(line.off) - 6" :y="H - M.b - 6" text-anchor="end" class="note">set wax {{ ((params.meltShrink ?? 0) * 100).toFixed(0) }}% heavier, off scale</text>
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
.hair{stroke:var(--mute);stroke-width:1}
.dot{fill:var(--oil);stroke:#0a0608;stroke-width:2}
.readout{margin:4px 0 0;font-size:13px;color:var(--mute);min-height:1.4em}
</style>
