<script setup lang="ts">
// The simulation canvas, the full-screen button and the read-outs underneath.
import { computed, onMounted, ref } from 'vue';
import { HEAT_SCALE, hud, settings, start } from '../controller';
import FilmGraph from './FilmGraph.vue';
import { useFullScreen } from '../composables/useFullScreen';

const stage = ref<HTMLElement | null>(null);
const canvas = ref<HTMLCanvasElement | null>(null);
const { toggle, fillingWindow, isFull } = useFullScreen(stage);
const fullLabel = computed(() => isFull.value ? 'Exit full screen' : 'Full screen');

onMounted(() => { start(() => canvas.value!).catch(e => console.error(e)); });

const exp = (x: number) => x.toExponential(1);
</script>

<template>
  <div id="stage" ref="stage" :class="{ pfs: fillingWindow }">
    <canvas :key="hud.canvasKey" ref="canvas" aria-label="Simulation of wax in a liquid inside a lava lamp"></canvas>
    <div v-if="hud.error" class="error">{{ hud.error }}</div>
    <div v-if="settings.view === 3" class="legend" aria-label="Heat colour scale">
      <span>{{ HEAT_SCALE[0] }} °C</span><i></i><span>{{ HEAT_SCALE[1] }} °C</span>
    </div>
    <div v-if="settings.view === 4" class="legend blobs" aria-label="Film drainage between blobs">
      <template v-if="hud.blobsOn">
        <div>film: new <i class="film"></i> about to break, <b class="open"></b> open</div>
        <div v-if="hud.films.length">magnified: it breaks where the gap closes</div>
        <div v-for="(f, i) in hud.films" :key="i">
          <FilmGraph :film="f" :label="hud.films.length > 1 ? i + 1 : 0" />
        </div>
        <div v-if="!hud.films.length">no blobs touching</div>
        <div>{{ hud.merges }} merged, {{ hud.bounces }} bounced</div>
      </template>
      <div v-else>Film drainage time is off: all the wax is one body</div>
    </div>
    <template v-if="settings.view === 4 && hud.films.length > 1">
      <b v-for="(at, i) in hud.filmsAt" :key="i" class="filmlabel" :style="{ left: at[0] + 'px', top: at[1] + 'px' }">{{ i + 1 }}</b>
    </template>
    <div id="stagebtns">
      <button id="fs" title="Full screen (F)" @click="toggle">{{ fullLabel }}</button>
    </div>
    <div id="hud">
      <span>time <b>{{ hud.time.toFixed(1) }} s</b></span>
      <span>wax volume drift <b>{{ exp(hud.waxDrift) }}</b></span>
      <span>liquid volume drift <b>{{ exp(hud.liquidDrift) }}</b></span>
      <span>max speed <b>{{ (hud.maxSpeed * 1000).toFixed(1) }} mm/s</b></span>
      <span>temperature <b>{{ hud.Tmin.toFixed(1) }}–{{ hud.Tmax.toFixed(1) }} °C</b></span>
      <span>heat in / out <b>{{ hud.heatIn.toFixed(0) }} / {{ hud.heatOut.toFixed(1) }} W/m</b></span>
      <span v-if="hud.bubbles || hud.specks">small bubbles filled <b>{{ hud.bubbles }}</b> · specks removed <b>{{ hud.specks }}</b></span>
      <span>heat stored <b>{{ hud.heatStored.toFixed(1) }} kJ/m</b></span>
      <span>speed vs real time <b>{{ settings.running ? hud.speedRatio.toFixed(2) + '×' : 'paused' }}</b></span>
      <span>fps <b>{{ hud.fps.toFixed(0) }}</b></span>
      <span>steps/frame <b>{{ hud.stepsPerFrame.toFixed(1) }}</b></span>
      <span>step <b>{{ (hud.dt * 1000).toFixed(2) }} ms</b> ({{ hud.dtLimit }})</span>
      <span>grid <b>{{ hud.grid }}</b></span>
      <span>engine <b>{{ hud.engine }}</b></span>
    </div>
  </div>
</template>
