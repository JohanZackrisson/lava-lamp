<script setup lang="ts">
// A labelled slider with its value shown on the right.
// With `lazy`, the model only changes when the slider is released (for settings that reset the
// simulation); the label still follows the slider while dragging. With `log`, the slider moves
// evenly in the logarithm of the value (min > 0), in `step` decades per notch.
import { ref, watch } from 'vue';

const props = defineProps<{
  label: string;
  min: number; max: number; step: number;
  format: (value: number) => string;
  lazy?: boolean;
  log?: boolean;
}>();
const model = defineModel<number>({ required: true });
const shown = ref(model.value);
watch(model, v => { shown.value = v; });

const toSlider = (v: number) => props.log ? Math.log10(v) : v;
const fromSlider = (s: number) => props.log ? 10 ** s : s;
function onInput(e: Event) {
  shown.value = fromSlider(+(e.target as HTMLInputElement).value);
  if (!props.lazy) model.value = shown.value;
}
function onChange() { model.value = shown.value; }
</script>

<template>
  <label>
    {{ label }} <output>{{ format(shown) }}</output>
    <input type="range" :min="toSlider(min)" :max="toSlider(max)" :step="step" :value="toSlider(shown)" @input="onInput" @change="onChange">
  </label>
</template>
