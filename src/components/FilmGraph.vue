<script setup lang="ts">
// The film between two touching blobs, greatly magnified across: one blob above, one below, and the
// gap between them the liquid still to drain at each spot along the contact. The gap closes where
// the film breaks. Its colours are those of
// the film's line in the blob view.
import { computed } from 'vue';
import type { Film } from '../sim/blobs';

const props = defineProps<{ film: Film; label: number }>();
const W = 190, H = 46, GAP = 30;   // size, and the gap of a fresh film (px)

// the same as filmColour in the drawing shaders; no film: the liquid's dark
const STOPS = [[51, 115, 255], [26, 217, 140], [255, 230, 38]];
const filmColour = (d: number) => {
  if (d < 0) return '#0d0d12';
  if (d > 1) return '#ff1f1a';
  const k = d < 0.5 ? 0 : 1, t = 2 * d - k;
  return `rgb(${STOPS[k].map((c, i) => Math.round(c + (STOPS[k + 1][i] - c) * t)).join()})`;
};

const spots = computed(() => {
  const P = props.film.profile, w = W / P.length;
  return P.map((d, k) => {
    const gap = d < 0 ? GAP : d > 1 ? 3 : Math.max(1.5, GAP * (1 - d));
    return { x: k * w, y: (H - gap) / 2, w: w + 0.3, h: gap, fill: filmColour(d) };
  });
});
const state = computed(() => {
  const f = props.film;
  return f.opened ? `broken, ${Math.floor(100 * f.opened)}% open` : `thinnest spot ${Math.floor(100 * f.time / f.needs)}% drained`;
});
</script>

<template>
  <figure class="filmgraph">
    <svg :width="W" :height="H" :viewBox="`0 0 ${W} ${H}`" role="img" :aria-label="`Film along the contact: ${state}`">
      <rect :width="W" :height="H" fill="#5a5860" />
      <rect v-for="(s, k) in spots" :key="k" :x="s.x" :y="s.y" :width="s.w" :height="s.h" :fill="s.fill" />
    </svg>
    <figcaption><b v-if="label" class="filmlabel">{{ label }}</b>{{ state }} · {{ (1000 * film.length).toFixed(0) }} mm long, {{ film.T.toFixed(0) }} °C</figcaption>
  </figure>
</template>
