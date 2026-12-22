<template>
  <!-- what the simulation solves, what is still missing, and how it was checked -->
  <section class="info">
    <div class="card">
      <h2>What is solved</h2>
      <ul>
        <li>Full incompressible Navier–Stokes for two immiscible liquids, wax and water with glycol, with their own densities and viscosities, under gravity.</li>
        <li>Boundary tracked with geometric volume-of-fluid (PLIC, mixed Youngs-centred normals, Weymouth–Yue conservative split), so each liquid's volume is conserved to round-off.</li>
        <li>Surface tension from height-function curvature with balanced-force CSF; variable-density pressure projection by GPU multigrid; 3rd-order upwind momentum transport, SSP-RK2 time stepping; no-slip walls.</li>
        <li>Temperature carried by the flow (limited, conservative) and conducted, with the bulb's heat absorbed through the whole base region and losses through the glass and the cap to the room.</li>
        <li>The wax is solid below 40 °C and melts up to 48 °C, taking 200 J/g of latent heat; solid wax stays where it is, and set wax is 10% denser than molten. Both liquids thin as they warm, and the interfacial tension falls.</li>
        <li>Each liquid's density falls as it warms, the wax's faster (0.20% against 0.02% per °C), so the wax turns lighter than the liquid above about 50 °C.</li>
      </ul>
    </div>
    <div class="card">
      <h2>Not yet</h2>
      <p>The steps still to come are in docs/PLAN.md: the lamp-shaped bottle, the coil, and blobs that can touch without merging.</p>
    </div>
    <div class="card">
      <h2>Starting values</h2>
      <p>At 20 °C: wax 1085 kg/m³, water with about 30% propylene glycol 1025 kg/m³; viscosities 40 and 1 mPa·s; interfacial tension 0.01 N/m. Heat capacities 2.5 and 3.8 J/g·K, conductivities 0.2 and 0.5 W/m·K. A 40 W bulb, half of it reaching the liquid; 22 °C room. The density gaps are a few parts per thousand, so the flow is slow: millimetres per second.</p>
      <p>Starts: a warmed-up lamp (the liquid where the bulb's heat balances the losses, about 48 °C, and the wax at the crossover, so it lifts off at once; heat at its real speed, set a time-lapse with the slider); wax at top and bottom, warm at the bottom and cool at the top, so the pool rises while the layer under the cap sinks; a fast, time-lapse lamp (heat moves 30× faster with conduction kept real, a thinner pool, a 70 W bulb, more cooling at the top and wax that melts at 35–42 °C), where wax goes up and comes back down about once a minute; two blobs that collide; or a test of the small-drop surface tension: two drops 1.25 mm in radius side by side, with gravity and heat off, which should stay where they are.</p>
    </div>
  </section>
</template>
