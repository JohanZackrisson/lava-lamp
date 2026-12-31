<script setup lang="ts">
// The simulation canvas, the full-screen button and the read-outs underneath.
import { computed, onMounted, ref } from 'vue';
import { HEAT_SCALE, hud, settings, start } from '../controller';
import { useFullScreen } from '../composables/useFullScreen';

const stage = ref<HTMLElement | null>(null);
const canvas = ref<HTMLCanvasElement | null>(null);
const { toggle, fillingWindow, isFull } = useFullScreen(stage);
const fullLabel = computed(() => isFull.value ? 'Exit full screen' : 'Full screen');

onMounted(() => { start(() => canvas.value!).catch(e => console.error(e)); });

// the colours of the blob view, as blobColour in the drawing shaders draws them
const BLOB_SWATCHES = ['#bb8300', '#4a95bd', '#008361', '#a76589'];
const exp = (x: number) => x.toExponential(1);
</script>

<template>
  <div id="stage" ref="stage" :class="{ pfs: fillingWindow }">
    <canvas :key="hud.canvasKey" ref="canvas" aria-label="Simulation of wax in a liquid inside a lava lamp"></canvas>
    <div v-if="hud.error" class="error">{{ hud.error }}</div>
    <div v-if="settings.view === 3" class="legend" aria-label="Heat colour scale">
      <span>{{ HEAT_SCALE[0] }} °C</span><i></i><span>{{ HEAT_SCALE[1] }} °C</span>
    </div>
    <div v-if="settings.view === 4" class="legend blobs" aria-label="Blob colours and film drainage">
      <template v-if="hud.blobsOn">
        <div><template v-for="(n, k) in hud.perColour" :key="k"><span v-if="n"><b :style="{ background: BLOB_SWATCHES[k] }"></b>{{ n }} {{ n > 1 ? 'blobs' : 'blob' }}</span></template></div>
        <div>film: new <i class="film"></i> drained, <b class="open"></b> open</div>
        <div v-for="(f, i) in hud.films" :key="i">
          <b :style="{ background: BLOB_SWATCHES[f.colours[0]] }"></b><b :style="{ background: BLOB_SWATCHES[f.colours[1]] }"></b>
          <template v-if="f.opened">broken, {{ Math.floor(100 * f.opened) }}% open</template>
          <template v-else>{{ Math.floor(100 * f.least) }}–{{ Math.floor(100 * f.time / f.needs) }}% drained, {{ f.time.toFixed(1) }} of {{ f.needs.toFixed(1) }} s at {{ f.T.toFixed(1) }} °C</template>
        </div>
        <div v-if="!hud.films.length">no blobs touching</div>
        <div>{{ hud.merges }} merged, {{ hud.bounces }} bounced</div>
      </template>
      <div v-else>Film drainage time is off: all the wax is one body</div>
    </div>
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
