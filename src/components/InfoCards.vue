<template>
  <!-- what the simulation solves, what is still missing, and how it was checked -->
  <section class="info">
    <div class="card">
      <h2>What is solved</h2>
      <ul>
        <li>Full incompressible Navier–Stokes for two immiscible liquids, wax and water with glycol, with their own densities and viscosities, under gravity.</li>
        <li>Boundary tracked with geometric volume-of-fluid (PLIC, mixed Youngs-centred normals, Weymouth–Yue conservative split), so each liquid's volume is conserved to round-off.</li>
        <li>Surface tension from height-function curvature with balanced-force CSF; variable-density pressure projection by GPU multigrid; 3rd-order upwind momentum transport, SSP-RK2 time stepping; no-slip walls.</li>
      </ul>
    </div>
    <div class="card">
      <h2>Not yet</h2>
      <p>The steps still to come are in docs/PLAN.md: the lamp-shaped bottle, temperature with a bulb below and cooling above, wax that thins and melts with heat, and blobs that can touch without merging. Until then the wax density is fixed, so it either rests or rises; it cannot cycle.</p>
    </div>
    <div class="card">
      <h2>Starting values</h2>
      <p>Wax 1028.5 kg/m³ and 50 mPa·s when cold; water with about 30% propylene glycol 1025 kg/m³ and 1 mPa·s; interfacial tension 0.01 N/m. The "lighter" start uses wax at 1022 kg/m³, about what it reaches when warm. The density gaps are a few parts per thousand, so the flow is slow: millimetres per second.</p>
    </div>
  </section>
</template>
