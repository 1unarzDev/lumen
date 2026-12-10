# lumen

Active perception planning for robots whose sensors are limited by their surroundings: light, murk, fog and range.

lumen describes each sensor only by what it can tell the robot here and now (detection, localisation and identity
as functions of range, medium, light and geometry), maps where undetected targets may hide, and chooses where to go,
where to look and where to shine a light so the robot's picture of an unmapped, changing scene is accurate early.
"Light as attention, lidar as memory" falls out of that objective rather than being scripted.

![Surface-vessel scenario](results/atlas_asv.png)

In simulated night harbours lumen ends a surface mission with more correctly identified targets than a
detect-far, identify-near script and a published planner, using less energy than the script. Underwater it reaches
the script's final picture far sooner. Each sensor model is checked against public real data in `results/real/`.

## Layout

| Path | Contents |
|---|---|
| `lumen/` | world and sensor physics (`world`, `phys`, `photometry`, `sensors`), belief, planner (`plan`), baselines, metrics, runners |
| `lumen/domains/` | domain configs (water, drone, swarm) |
| `tests/` | tests |
| `tools/` | job and analysis helpers |
| `results/` | final runs, real-data sensor checks |
| `papers/lumen_v1/` | paper source, figure scripts and PDF |

## Setup

```sh
python3 -m venv .venv && .venv/bin/pip install -e . jax matplotlib
make test
bash papers/lumen_v1/build.sh     # results macros, figures, PDF (tectonic)
```

## Paper

*lumen: Active Perception Planning for Heterogeneous, Environment-Limited Robot Sensors* — Liam Kenji Bray.
PDF: [`papers/lumen_v1/main.pdf`](papers/lumen_v1/main.pdf).
