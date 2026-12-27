# Wan 2.2 Speed vs. Motion Quality (`LightX2V`)

Reference: [`ModelTC/LightX2V`](https://github.com/ModelTC/LightX2V) (`Apache-2.0`).

## 1. The 4-Step Stiffness Trap

Distilled 4-step `LightX2V` / Lightning LoRAs (`2 high-noise + 2 low-noise`, `CFG=1.0`) dramatically cut render time, **but** community evidence consistently reports:
- **Motion stiffness:** actions slow down, feel rubbery, or hesitate midway through the shot.
- **Prompt drift:** long cinematic instructions get ignored halfway through the 5s rollout.
- **Flatter lighting / micro-texture loss:** high-frequency grain, reflections, and subtle facial shifts wash out.

## 2. Recommended Quality Tiers

| Tier | Steps / LoRA | When to use |
| --- | --- | --- |
| **Gold (Final / Benchmark)** | Base `A14B`, **`40` steps**, no LoRA, `shift=12/5`, `cfg=4.0/3.0` (`t2v`) or `3.5/3.5` (`i2v`) | All hero shots, Gate 1 benchmarks, final published videos |
| **Balanced (Iteration)** | Base `A14B` + `LightX2V`, **`8–12` steps**, lower high-noise LoRA strength to **`0.3–0.5`** while keeping low-noise active | Faster creative blocking & seed exploration without killing motion |
| **Avoid** | `4` steps @ `CFG=1.0` with both LoRAs at `1.0` | Only for rough framing/timing sanity checks |

Never judge Wan 2.2-A14B quality from a 4-step distilled run.
