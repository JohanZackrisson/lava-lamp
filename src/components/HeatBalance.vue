<script setup lang="ts">
// The heat balance behind "Lamp settles at" (warmEquilibrium): the bulb's heat in, each surface's
// loss per kelvin, and the temperature where they balance, all from the current settings.
import { computed } from 'vue';
import { settings } from '../controller';
import { DEFAULTS, gridLayout, heatInput, type SimParams } from '../sim';

const b = computed(() => {
  const p = { ...DEFAULTS, ...settings } as SimParams, Hs = gridLayout(p).Hs;
  const side = 2 * (1 - p.baseCover) * Hs, fanSide = 2 * p.coolZone * Hs;
  const rows = [
    { what: 'Side glass', how: `${p.hWall} W/m²K × 2 sides × ${(100 * (1 - p.baseCover) * Hs).toFixed(0)} cm above the base`, v: side * p.hWall },
    { what: 'Fan on the side glass', how: `${p.hFan} W/m²K × 2 sides × ${(100 * p.coolZone * Hs).toFixed(0)} cm (the cooled zone)`, v: fanSide * p.hFan },
    { what: 'Cap and fan across the top', how: `(${p.hCap} + ${p.hFan}) W/m²K × ${(100 * p.L).toFixed(0)} cm`, v: p.L * (p.hCap + p.hFan) },
  ];
  const loss = rows.reduce((s, r) => s + r.v, 0), q = heatInput(p);
  return { p, rows, loss, q, T: p.Troom + q / Math.max(loss, 1e-9) };
});
</script>

<template>
  <section class="balance" aria-label="Heat balance">
    <h3>Where the lamp settles <span>(well stirred, one temperature throughout; per metre of depth)</span></h3>
    <table>
      <tbody>
        <tr><th>Heat in</th><td>{{ b.p.lampPower }} W bulb × {{ (b.p.lampEff * 100).toFixed(0) }}% into the liquid ÷ {{ (100 * b.p.L).toFixed(0) }} cm slice</td><td class="n">{{ b.q.toFixed(0) }} W/m</td></tr>
        <tr v-for="r in b.rows" :key="r.what"><th>{{ r.what }}</th><td>{{ r.how }}</td><td class="n">{{ r.v.toFixed(2) }} W/m·K</td></tr>
        <tr class="sum"><th>Heat out per °C</th><td>the losses above added up</td><td class="n">{{ b.loss.toFixed(2) }} W/m·K</td></tr>
        <tr class="sum"><th>Settles at</th><td>{{ b.p.Troom }} °C room + {{ b.q.toFixed(0) }} ÷ {{ b.loss.toFixed(2) }}</td><td class="n"><b>{{ b.T.toFixed(1) }} °C</b></td></tr>
      </tbody>
    </table>
  </section>
</template>

<style scoped>
.balance{margin:12px 0 0;background:#0a0608;border:1px solid var(--line);border-radius:10px;padding:10px 14px}
h3{margin:0 0 6px;font-size:14px;font-weight:500;color:var(--ink)}
h3 span{color:var(--mute);font-weight:400}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-weight:500;color:var(--ink);padding:3px 12px 3px 0;white-space:nowrap}
td{color:var(--mute);padding:3px 12px 3px 0}
td.n{text-align:right;color:var(--ink);font-variant-numeric:tabular-nums;white-space:nowrap;padding-right:0}
tr.sum th,tr.sum td{border-top:1px solid var(--line)}
</style>
