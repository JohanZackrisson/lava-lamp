<script setup lang="ts">
// All controls in the side panel. They edit `settings`; the controller applies the changes.
import { computed, ref } from 'vue';
import {
  PRESETS, applyPreset, hud, loadSettingsFile, loadSnapshotFile, rememberSnapshot, restart, restoreSnapshot, runProfile, saveSettingsFile, saveSnapshotFile,
  settings, toggleEngine, usingWebGLOnly, type PresetName,
} from '../controller';
import { DEFAULTS, buoyancySensitivity, gridLayout, warmEquilibrium, type ViewMode } from '../sim';
import RangeControl from './RangeControl.vue';
import SegmentedControl from './SegmentedControl.vue';
import TensionNow from './TensionNow.vue';

const presets = Object.entries(PRESETS) as [PresetName, (typeof PRESETS)[PresetName]][];
const views: { value: ViewMode; label: string }[] = [
  { value: 0, label: 'Liquids' }, { value: 3, label: 'Heat' }, { value: 1, label: 'Vorticity' }, { value: 2, label: 'Speed' },
  { value: 4, label: 'Blobs' },
];
const resolutions = [
  { value: 64, label: 'Fast (64 cells across)' },
  { value: 128, label: 'Detailed (128)' },
  { value: 192, label: 'Fine (192)' },
  { value: 256, label: 'Very fine (256, needs a strong GPU)' },
];

// viscosities are shown and set in mPa·s
const waxViscosity = computed({ get: () => settings.mu1 * 1000, set: v => { settings.mu1 = v / 1000; } });
const liquidViscosity = computed({ get: () => settings.mu2 * 1000, set: v => { settings.mu2 = v / 1000; } });
const densityGap = computed(() => settings.rho1 - settings.rho2);
// how much lighter than the liquid the wax gets per 10 °C of warming (kg/m³)
const per10K = computed(() => 10 * buoyancySensitivity(settings));
const percentPerK = (v: number) => (v * 100).toFixed(3) + ' %/°C';
// where a well-stirred lamp settles with the current bulb and cooling
const settlesAt = computed(() => {
  const p = { ...DEFAULTS, ...settings };
  return warmEquilibrium(p, gridLayout(p).Hs);
});

const mN = (v: number) => (v * 1000).toFixed(v < 0.001 ? 2 : 1) + ' mN/m';

const fileInput = ref<HTMLInputElement | null>(null);
const settingsInput = ref<HTMLInputElement | null>(null);
function onSettingsFile(e: Event) {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) loadSettingsFile(f);
  (e.target as HTMLInputElement).value = '';
}
function onFile(e: Event) {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) loadSnapshotFile(f);
  (e.target as HTMLInputElement).value = '';
}

const copied = ref(false);
function copyProfile() {
  navigator.clipboard.writeText(hud.profile).then(() => { copied.value = true; }, () => {});
}
</script>

<template>
  <aside>
    <div class="row">
      <button id="play" :aria-pressed="settings.running" @click="settings.running = !settings.running">
        {{ settings.running ? 'Pause' : 'Play' }}
      </button>
      <button @click="restart">Reset</button>
    </div>
    <label>Start
      <select :value="settings.preset" style="grid-column:1/-1" @change="applyPreset(($event.target as HTMLSelectElement).value as PresetName)">
        <template v-for="[name, p] in presets" :key="name">
          <option v-if="name !== 'loaded' || hud.loadedSettings" :value="name">{{ name === 'loaded' ? hud.loadedSettings : p.label }}</option>
        </template>
      </select>
    </label>

    <fieldset>
      <legend>View</legend>
      <SegmentedControl v-model="settings.view" :options="views" label="View" />
      <RangeControl v-model="settings.speed" label="Playback speed" :min="0.25" :max="8" :step="0.25" :format="v => v + '×'" />
    </fieldset>

    <details class="sect">
      <summary>Snapshots</summary>
      <div class="sect-body">
        <div class="row">
          <button title="Keep the current state in this browser" @click="rememberSnapshot">Remember</button>
          <button title="Go back to the remembered state" @click="restoreSnapshot">Go back</button>
        </div>
        <div class="row">
          <button title="Download the current state" @click="saveSnapshotFile">Save file</button>
          <button title="Carry on from a saved file" @click="fileInput?.click()">Load file</button>
        </div>
        <input ref="fileInput" type="file" accept=".json,application/json" hidden @change="onFile" />
        <div class="row">
          <button title="Download the current settings, without the state" @click="saveSettingsFile">Save settings</button>
          <button title="Start a fresh lamp from a settings file" @click="settingsInput?.click()">Load settings</button>
        </div>
        <input ref="settingsInput" type="file" accept=".json,application/json" hidden @change="onSettingsFile" />
        <p v-if="hud.snapshot" class="note">{{ hud.snapshot }}</p>
        <p class="note">Warming a lamp up takes hours of simulated time. Remember or save it once it is warm, and carry on from there.</p>
      </div>
    </details>

    <details class="sect">
      <summary>Heat</summary>
      <div class="sect-body">
        <RangeControl v-model="settings.thermalSpeedup" label="Thermal time-lapse" :min="1" :max="50" :step="1" :format="v => v.toFixed(0) + '×'" />
        <p class="note">
          Heat moves this many times faster; the flow does not. Real lamps take hours to warm up
          and minutes per blob; 30× brings a blob up and down in about a minute.
        </p>
        <label class="check"><input v-model="settings.realConduction" type="checkbox"> Time-lapse keeps conduction real</label>
        <p class="note">
          On: heat spreads inside the wax and the liquid at its real rate, so blobs keep large
          temperature differences inside, while the bulb and the glass still act faster.
        </p>
        <RangeControl v-model="settings.lampPower" label="Bulb power" :min="0" :max="150" :step="1" :format="v => v.toFixed(0) + ' W'" />
        <RangeControl v-model="settings.Troom" label="Room temperature" :min="10" :max="35" :step="0.5" :format="v => v.toFixed(1) + ' °C'" />
        <RangeControl v-model="settings.hWall" label="Cooling of the sides" :min="0" :max="60" :step="0.2" :format="v => v.toFixed(1) + ' W/m²K'" />
        <RangeControl v-model="settings.hCap" label="Cooling of the top" :min="0" :max="100" :step="1" :format="v => v.toFixed(0) + ' W/m²K'" />
        <RangeControl v-model="settings.hFan" label="Extra cooling at the top (fan)" :min="0" :max="100" :step="1" :format="v => v.toFixed(0) + ' W/m²K'" />
        <RangeControl v-model="settings.heatZone" label="Heated zone height" :min="0" :max="0.7" :step="0.01" :format="v => (v * 100).toFixed(0) + '% of height'" />
        <RangeControl v-model="settings.coolZone" label="Cooled zone height" :min="0.05" :max="0.5" :step="0.01" :format="v => (v * 100).toFixed(0) + '% of height'" />
        <label class="check"><input v-model="settings.coolWhole" type="checkbox"> Cool the whole top (like the base)</label>
        <p class="note">
          Half of the bulb's power heats the liquid, spread through the heated zone (red on the
          glass); the bottom tenth sits inside the metal base and loses nothing. Above the base the
          glass loses heat to the room. The fan and the cap cool the cooled zone (blue):
          with "Cool the whole top" on, through its whole volume, like the bulb heats; off, only
          through the glass and the cap. Moving either zone keeps the totals.
        </p>
        <p class="note">Lamp settles at about <b>{{ settlesAt.toFixed(0) }} °C</b> (well stirred; the bottom runs warmer and the top cooler).</p>
        <RangeControl v-model="settings.k1" label="Wax heat conduction" :min="0.005" :max="0.5" :step="0.01" log :format="v => v.toFixed(3) + ' W/m·K'" />
        <RangeControl v-model="settings.k2" label="Liquid heat conduction" :min="0.02" :max="1" :step="0.01" log :format="v => v.toFixed(3) + ' W/m·K'" />
      </div>
    </details>

    <details class="sect">
      <summary>Wax</summary>
      <div class="sect-body">
        <RangeControl v-model="waxViscosity" label="Viscosity" :min="5" :max="500" :step="5" :format="v => v.toFixed(0) + ' mPa·s'" />
        <RangeControl v-model="settings.initLevel" label="Amount (resets)" :min="0.05" :max="0.4" :step="0.01" :format="v => (v * 100).toFixed(0) + '% of height'" lazy />
        <RangeControl v-model="settings.bottomWetting" label="Wax wets the bottom" :min="0" :max="1" :step="0.05" :format="v => v ? (v * 100).toFixed(0) + '%' : 'no (like the glass)'" />
      </div>
    </details>
    <details class="sect">
      <summary>Wax surface tension</summary>
      <div class="sect-body">
        <RangeControl v-model="settings.sigma" :label="`Wax surface tension (at ${DEFAULTS.Tmu} °C)`" log :min="0.0005" :max="0.05" :step="0.01" :format="mN" />
        <RangeControl v-model="settings.sigmaSlope" label="Change with temperature" :min="0" :max="0.03" :step="0.0005" :format="v => '−' + (v * 100).toFixed(2) + ' %/°C'" />
        <p class="note">
          <TensionNow />
          The default is 10 mN/m; oil and water is about 30–50, and soaps (surfactants) lower it.
          Higher tension keeps blobs rounder and helps them bounce off each other; lower tension
          lets them stretch and break up. It never falls below a tenth of the set value.
        </p>
        <RangeControl v-model="settings.filmDrainage" label="Film drainage time" :min="0" :max="5" :step="0.1" :format="v => v ? v.toFixed(1) + ' s' : 'off (merge at once)'" />
        <RangeControl v-model="settings.surfactant" label="Surfactant" :min="0" :max="1" :step="0.01" :format="v => { const x = (1 + 9 * v) ** 2; return v.toFixed(2) + ` (×${x < 10 ? x.toFixed(1) : x.toFixed(0)} slower film drainage)`; }" />
        <p class="note">
          Blobs that touch join only once the liquid film between them has drained: about the
          drainage time for a 1 cm contact pressed gently, sooner for small blobs and hard bumps, at most
          twice as long for blobs that only rest against each other, and longer
          when the film is cool and thick or the wax skin has set. Surfactant
          stiffens the surfaces so the film drains slower: 0 = clean (blobs merge quickly), 1 =
          strongly stabilised (they mostly bounce). At 0 s the wax is one field and joins on contact.
        </p>
        <label class="check"><input v-model="settings.filmSpreads" type="checkbox"> Film opens from its thinnest spot</label>
        <p class="note">
          Each spot of the film drains by itself. Where it first drains through it breaks, and the
          opening spreads along it from there. Off, the whole film opens at once. The Blobs view shows both.
        </p>
        <RangeControl v-model="settings.minBubble" label="Smallest bubble kept" :min="0" :max="36" :step="1" :format="v => v ? v + ' cells' : 'off (keep all)'" />
        <p class="note">
          Pockets of liquid trapped inside the wax, and specks of wax in the liquid, smaller than this
          (in cells of volume; 9 is a 3 × 3 square) are too small for the grid: their surface tension
          comes out wrong, so they jitter and stir the flow. They are filled in or taken out every
          0.1 s, and the wax moved goes to or comes from the surface of the body around or nearest them.
        </p>
      </div>
    </details>

    <details class="sect">
      <summary>Water</summary>
      <div class="sect-body">
        <p class="note">The liquid around the wax: water with about 30% glycol, which raises its density to match the wax and keeps it from freezing.</p>
        <RangeControl v-model="settings.rho2" label="Density at 20 °C" :min="1000" :max="1050" :step="0.5" :format="v => v.toFixed(1) + ' kg/m³'" />
        <RangeControl v-model="liquidViscosity" label="Viscosity" :min="0.5" :max="10" :step="0.1" :format="v => v.toFixed(1) + ' mPa·s'" />
        <RangeControl v-model="settings.wetting" label="Liquid wets the glass" :min="0" :max="1" :step="0.05" :format="v => (v * 100).toFixed(0) + '%'" />
        <RangeControl v-model="settings.wallFilm" label="Liquid film on the glass" :min="0" :max="0.5" :step="0.01" :format="v => v.toFixed(2) + ' σ/h'" />
        <p class="note">
          The liquid's film on the glass pushes wax touching a side wall off it, so a thin layer of
          liquid stays between them, as in a real lamp; at 0 wax resting against the glass stays
          there. "Wets the glass" sets the contact angle the surface tension sees at the walls.
        </p>
      </div>
    </details>

    <details class="sect">
      <summary>Buoyancy</summary>
      <div class="sect-body">
        <RangeControl v-model="settings.beta1" label="Wax expansion" :min="0.0002" :max="0.004" :step="0.00001" :format="percentPerK" />
        <RangeControl v-model="settings.beta2" label="Liquid expansion" :min="0.0002" :max="0.002" :step="0.00001" :format="percentPerK" />
        <RangeControl v-model="settings.crossover" label="Crossover temperature" :min="35" :max="60" :step="0.1" :format="v => v.toFixed(1) + ' °C'" />
        <p class="note">
          Wax is <b>{{ Math.abs(per10K).toFixed(2) }} kg/m³ {{ per10K >= 0 ? 'lighter' : 'heavier' }}</b> than the
          liquid per 10 °C above the crossover (and as much heavier below it). A bigger gap between
          the two expansions makes the wax more sensitive to temperature, so blobs rise and fall faster.
          The wax's density at 20 °C, <b>{{ settings.rho1.toFixed(1) }} kg/m³</b>
          ({{ Math.abs(densityGap).toFixed(1) }} {{ densityGap >= 0 ? 'heavier' : 'lighter' }} than the liquid),
          follows from these.
        </p>
      </div>
    </details>


    <details class="sect">
      <summary>Container size</summary>
      <div class="sect-body">
        <p class="note">Changing the width, height or resolution starts the lamp over.</p>
        <RangeControl v-model="settings.L" label="Width" :min="0.05" :max="0.2" :step="0.005" :format="v => (v * 100).toFixed(1) + ' cm'" lazy />
        <RangeControl v-model="settings.H" label="Height" :min="0.1" :max="0.5" :step="0.01" :format="v => (v * 100).toFixed(0) + ' cm'" lazy />
        <label>Resolution
          <select v-model.number="settings.nx" style="grid-column:1/-1">
            <option v-for="r in resolutions" :key="r.value" :value="r.value">{{ r.label }}</option>
          </select>
        </label>
      </div>
    </details>

    <details class="sect">
      <summary>Time step</summary>
      <div class="sect-body">
        <RangeControl v-model="settings.cfl" label="CFL number" :min="0.1" :max="0.8" :step="0.05" :format="v => v.toFixed(2)" />
        <RangeControl v-model="settings.capf" label="Capillary limit" :min="0.5" :max="2" :step="0.05" :format="v => v.toFixed(2) + '×'" />
        <p class="note">
          Larger values take longer steps. The interface scheme is designed for CFL up to 0.5;
          1.41× on the capillary limit matches Basilisk.
        </p>
        <button @click="settings.cfl = 0.5; settings.capf = 1.41">Default (0.5, 1.41×)</button>
      </div>
    </details>

    <details class="sect">
      <summary>Performance</summary>
      <div class="sect-body">
        <button @click="runProfile">{{ hud.profiling ? 'Profiling…' : 'Profile GPU' }}</button>
        <button @click="toggleEngine">{{ usingWebGLOnly() ? 'Use WebGPU engine' : 'Use WebGL2 engine' }}</button>
        <template v-if="hud.profile">
          <pre class="note profile">{{ hud.profile }}</pre>
          <button @click="copyProfile">{{ copied ? 'Copied' : 'Copy profile' }}</button>
        </template>
      </div>
    </details>
  </aside>
</template>
