# Lava lamp

A realistic 2D simulation of a lava lamp: wax in a glycol-water liquid inside the classic
tapered bottle, heated by a bulb at the bottom and cooled by room air at the top. It runs in the
browser on the GPU (WebGPU, with WebGL2 as a fallback), and builds on the two-liquid solver from
[liquid-sim](https://github.com/JohanZackrisson/liquid-sim).

Status: planning. No code yet.

- [docs/PLAN.md](docs/PLAN.md): the plan. It covers the physics, the real fluids and additives,
  the 2D model, the container shape, heating and cooling, material properties, milestones and tests.

Priorities: physical realism first. Rendering stays plain flat colours with a temperature overlay
until the simulation behaves like a real lamp.
# lava-lamp
