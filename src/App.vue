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
      A lava lamp in two dimensions: wax in water with glycol, heated by a bulb at the bottom and
      cooled at the top. Warm wax expands, gets lighter than the water and rises; it cools at the
      top, gets heavier and sinks. Pick a start and a view in the panel, and open its sections to
      change the physics.
    </p>
  </header>
  <main>
    <div><SimulationStage /><BuoyancyPlot /><HeatBalance /></div>
    <ControlPanel />
  </main>
  <InfoCards />
</template>
