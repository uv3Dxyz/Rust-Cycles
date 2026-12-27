# Renderer performance and verification

These earlier measurements cover Rust builds through `dde9774`. See the [Blender Cycles comparison](cycles-comparison.md) for measurements against Blender on the CPU and two GPUs.

## Timings

These are end-to-end wall times on Windows x86-64 with a Ryzen 9 7950X3D (32 logical processors) and a GeForce RTX 4090. Each row gives the median of five runs of each release executable, alternating the pre-audit and updated builds. The binaries ran as fresh processes with warm caches. Times include process startup, scene import, acceleration structures, GPU setup when applicable, rendering, postprocessing and file output. The renderer used automatic CPU thread selection and the default progress interval of 16 samples.

| Device | Workload | Pixels | Samples per pixel | Before (ms) | After (ms) | Elapsed time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CPU | Chess | 416 × 256 | 12 | 261 | 289 | 10.7% more |
| CPU | Room | 320 × 200 | 12 | 133 | 86 | 35.3% less |
| CPU | Orbit with displacement and volumes | 240 × 150 | 8 | 819 | 471 | 42.5% less |
| CPU | Blender startup with denoising | 1152 × 648 | 1 | 867 | 116 | 86.6% less |
| CPU | Blender startup with all EXR passes | 832 × 468 | 1 | 88 | 54 | 38.6% less |
| CPU | Blender float math | 192 × 192 | 6 | 34 | 31 | 8.8% less |
| GPU | Chess | 768 × 512 | 48 | 507 | 428 | 15.6% less |
| GPU | Room | 640 × 400 | 64 | 443 | 388 | 12.4% less |
| GPU | Orbit with displacement and volumes | 480 × 300 | 32 | 1215 | 849 | 30.1% less |
| GPU | Blender startup with adaptive sampling | 960 × 540 | 256 max | 749 | 532 | 29.0% less |

CPU Chess was sensitive to the timing run. The five pairs above showed a slowdown. For a follow-up, I ran 16 additional pairs, reversing the execution order on alternate pairs. Their medians were 225 ms before and 182 ms after, a 19.1% reduction. Across all 21 pairs the medians were 239 ms before and 184 ms after. The cause of the variation is unclear.

Camera settings, seeds, sample budgets and output formats were held fixed within each pair. The rows use different workloads on each device. Driver compilation, filesystem caches, thread scheduling and power management can change the timings, particularly for short runs. All results are local measurements.

## Repeating a comparison

Build with `cargo build --release --locked` and use the same command line with each build. The following commands show a CPU and a GPU workload from the table.

```powershell
.\target\release\cycles.exe scenes\chess.xml --device CPU --width 416 --height 256 -s 12 --no-denoise -o chess.png
.\target\release\cycles.exe scenes\orbit.xml --device GPU:0 --width 480 --height 300 -s 32 --no-denoise -o orbit.png
```

The three XML inputs are in [scenes](../scenes). The other inputs were the Blender 5.1 factory startup file and the float_math.blend fixture from the [Blender comparison set](blend-verification.md). These external files are not required to run the renderer. The denoising workload adds `--denoise`. The multilayer workload uses `--pass all` with an EXR output path. The adaptive workload adds `--adaptive 0.1`. All remaining runs use `--no-denoise` and write PNG.

## Output checks

Nine of the ten workloads produced byte-identical files across versions, including the multilayer EXR. GPU Orbit changed because the GPU now applies Russian roulette after volume scattering. Setting `min_bounce="100"` on Orbit's integrator moves this stochastic termination past its 12-bounce limit. The two versions then produced identical GPU PNGs at the benchmark settings.

The [regression tests](../tests/regressions.rs) use known absorption distances, slopes and arithmetic results to test both backends. They also cover invalid camera data, the scattering depth limit and adaptive termination. The [Blender import checks](blend-verification.md) compare CPU and GPU output for a larger range of materials. Agreement between these backends does not establish parity with Blender Cycles.

### Device and tile checks

The standalone executable ran with an empty process `PATH`. The Blender 5.1 startup file produced matching 256 × 144 denoised PNGs on both GPUs with ray queries and on the RTX 4090 in compute-only mode. Both GPUs also rendered a multilayer EXR together.

- A 1023 × 513 frame exceeded the single-device residency limit by 511 pixels. Rendering it at 17 samples per pixel on the RTX 4090 produced identical denoised PNGs with progress intervals of 3 and 17 samples. This exercises the short final tile and multiple readback and upload cycles.
- A 301 × 120 ambient occlusion bake of the startup cube at 35 samples per texel produced the same PNG on the CPU, each individual GPU and both GPUs together.

## What changed

- CPU workers take chunks of pixels or displacement vertices as they finish. Denoising reuses variance estimates and processes independent pixels concurrently.
- Geometry traversal delays UV, normal and tangent calculations until the nearest hit is known. Opaque visibility rays stop after the first blocker. The shader compiler evaluates constant inputs once.
- GPU command buffers group dependent dispatches with memory barriers. Medium frames stay resident across preview batches, adaptive rendering skips completed tiles, and transfers cover only the requested data. See [GPU memory and scheduling](gpu.md).
- Blender imports reuse material graphs unless connected nodes need per-instance information. PNG writing streams the DEFLATE blocks and computes the checksum incrementally. EXR writing batches channel data and reading skips unrelated passes.
