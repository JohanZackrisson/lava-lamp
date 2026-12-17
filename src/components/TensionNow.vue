<script setup lang="ts">
// The wax's surface tension at the coldest and hottest places in the lamp now. It is its own
// component because it changes every frame: in the control panel it would re-render the whole
// panel each frame, and in Firefox that cancels a choice being made in its dropdowns.
import { computed } from 'vue';
import { hud, settings } from '../controller';
import { DEFAULTS, tensionRange } from '../sim';

const now = computed(() => hud.Tmax > hud.Tmin ? tensionRange({ ...DEFAULTS, ...settings }, hud.Tmin, hud.Tmax) : null);
const mN = (v: number) => (v * 1000).toFixed(v < 0.001 ? 2 : 1) + ' mN/m';
</script>

<template>
  <template v-if="now">Now <b>{{ mN(now.cold) }}</b> at the coldest ({{ hud.Tmin.toFixed(1) }} °C)
    to <b>{{ mN(now.hot) }}</b> at the hottest ({{ hud.Tmax.toFixed(1) }} °C). </template>
</template>
