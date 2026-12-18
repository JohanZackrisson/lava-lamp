<script setup lang="ts">
import SimulationStage from './components/SimulationStage.vue';
import ControlPanel from './components/ControlPanel.vue';
import InfoCards from './components/InfoCards.vue';
import BuoyancyPlot from './components/BuoyancyPlot.vue';
import HeatBalance from './components/HeatBalance.vue';
</script>

<template>
  <header>
    <h1>Lava lamp</h1>
    <p>
      Wax in water with glycol, in two dimensions. This is the first step: the two-liquid solver
      in a plain rectangular container, with no heat yet. Make the wax lighter than the liquid and
      it rises in plumes and blobs, as warm wax does in a real lamp.
    </p>
  </header>
  <main>
    <div><SimulationStage /><BuoyancyPlot /><HeatBalance /></div>
    <ControlPanel />
  </main>
  <InfoCards />
</template>
