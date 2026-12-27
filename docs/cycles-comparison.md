# Earlier fixed-sample comparison

These are historical results from before the shader, sampling, subdivision and Vulkan cache changes. The [quality and performance measurements](quality-performance.md) cover the updated renderer. The original measurements and [raw timings](cycles-timings.csv) are retained for comparison.

On this workstation, the portable Rust build had lower median render times in **59 of 60** device, workload and reuse combinations. The processor-specific CPU build won the remaining comparison by a small margin. Both Vulkan devices had lower medians than their Cycles counterparts on all ten workloads in both modes.

**First calls were different.** Rust won 5 of 20 first calls on the RTX 4090 and 12 of 20 on the Radeon. The first call includes device and pipeline setup. In the retained factory scene, the RTX 4090 took 379 ms on the first Rust call and 9.3 ms on a typical repeat. Blender took 997 ms and 19.0 ms respectively. The [individual measurements](cycles-timings.csv) include these setup costs.

**Image quality limits the comparison.** Equal sample counts produced different images. The relative RGB difference reached 26.04% on noise and 24.31% on the glossy normal map. These measurements do not establish equal quality or a universal speed advantage. Alpha mean absolute error rounded to zero for all comparisons.

Times below are **Blender / Rust** in milliseconds. The host column gives the Rust time on its own for comparison with the same Blender CPU reference. Bold times mark slower Rust medians. A speedup above 1× favors Rust.

## New renderer for each image

| Scene | CPU | RTX 4090 | Radeon | Host CPU build | RGB difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| factory | 190.2 / 74.1 | 310.5 / 123.7 | 1254.0 / 97.0 | 66.7 | 2.45% |
| checker | 43.7 / 23.0 | 297.3 / 115.1 | 368.3 / 64.2 | 20.2 | 0.61% |
| emission | 221.6 / 132.8 | 356.8 / 118.6 | 1327.1 / 198.3 | 124.0 | 7.44% |
| diffuse_normal_map | 118.6 / 59.3 | 312.1 / 135.5 | 790.6 / 98.9 | 55.7 | 5.20% |
| glossy_normal_map | 209.4 / 180.4 | 315.8 / 135.4 | 1467.0 / 212.8 | 164.9 | 24.31% |
| float_math | 63.7 / 39.4 | 310.1 / 158.1 | 634.2 / 137.2 | 38.5 | 15.20% |
| brick | 44.1 / 27.1 | 296.6 / 119.3 | 421.2 / 77.3 | 25.7 | 5.00% |
| noise | 60.8 / 32.1 | 285.0 / 119.7 | 393.7 / 93.5 | 28.4 | 26.04% |
| gallery | 642.6 / 494.9 | 320.6 / 124.3 | 4121.6 / 413.5 | 449.1 | 9.72% |
| factory-hd | 650.5 / 266.8 | 329.9 / 148.1 | 4379.0 / 232.4 | 255.8 | 2.44% |
| **Rust wins** | 10/10 | 10/10 | 10/10 | 10/10 | |
| **Geometric mean speedup** | 1.77× | 2.42× | 7.48× | 1.91× | |

## Reused scene and device data

| Scene | CPU | RTX 4090 | Radeon | Host CPU build | RGB difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| factory | 166.6 / 71.9 | 19.0 / 9.3 | 1125.4 / 49.9 | 66.3 | 2.45% |
| checker | 36.0 / 21.0 | 7.5 / 4.9 | 261.6 / 16.5 | 19.1 | 0.61% |
| emission | 152.8 / 132.9 | 17.9 / 4.9 | 1064.2 / 144.3 | 121.1 | 7.44% |
| diffuse_normal_map | 94.6 / 58.2 | 11.8 / 4.6 | 648.8 / 33.1 | 54.6 | 5.20% |
| glossy_normal_map | 165.7 / **182.0** | 19.1 / 5.1 | 1296.6 / 153.5 | 163.8 | 24.31% |
| float_math | 47.8 / 38.4 | 9.3 / 4.6 | 326.6 / 25.3 | 36.7 | 15.20% |
| brick | 38.1 / 24.7 | 8.6 / 5.0 | 294.3 / 18.5 | 25.1 | 5.00% |
| noise | 51.9 / 30.9 | 8.2 / 5.3 | 269.1 / 37.5 | 27.7 | 26.04% |
| gallery | 626.3 / 484.8 | 40.8 / 10.0 | 3998.1 / 360.4 | 444.5 | 9.72% |
| factory-hd | 666.0 / 265.3 | 56.9 / 32.3 | 4454.9 / 185.2 | 255.6 | 2.44% |
| **Rust wins** | 9/10 | 10/10 | 10/10 | 10/10 | |
| **Geometric mean speedup** | 1.53× | 2.31× | 13.28× | 1.64× | |

### Follow-up on the closest CPU result

A second run on `glossy_normal_map` used the retained configuration with one initial call and twelve additional renders per engine. The repeat medians were **167.2 ms for Blender**, **178.5 ms for portable Rust** and **163.5 ms for the host build**. The host build's 2.2% advantage is small and individual timings overlap. This follow-up is separate from the tables.

<details>
<summary>Follow-up run times in milliseconds</summary>

| Call | Blender | Portable Rust | Host Rust |
| --- | ---: | ---: | ---: |
| Initial | 226.086 | 181.968 | 163.574 |
| 1 | 168.378 | 177.411 | 163.878 |
| 2 | 166.198 | 179.743 | 162.710 |
| 3 | 167.209 | 178.242 | 163.920 |
| 4 | 167.232 | 178.691 | 163.140 |
| 5 | 166.573 | 177.841 | 162.918 |
| 6 | 169.477 | 178.586 | 163.065 |
| 7 | 167.120 | 177.794 | 163.818 |
| 8 | 169.094 | 179.878 | 163.470 |
| 9 | 168.345 | 177.857 | 162.718 |
| 10 | 166.489 | 179.097 | 163.526 |
| 11 | 165.731 | 178.327 | 170.181 |
| 12 | 169.089 | 185.065 | 165.849 |

</details>

## What the timer includes

Measurements used Windows x86-64, a Ryzen 9 7950X3D with 32 logical processors, a GeForce RTX 4090 and integrated AMD Radeon Graphics. The reference was Blender 5.3.1, build `6dba84d904e6`, running Cycles in background mode. Cycles used CPU, OptiX on NVIDIA and HIP on AMD. GPU jobs enabled only the selected GPU. Rust Cycles used CPU or the corresponding Vulkan device with automatic hardware ray query selection. The host CPU column uses a separate build compiled for this processor. The other Rust columns use the standard portable release build.

- Each measurement starts with a loaded scene and ends when the renderer has written the combined scene-linear RGBA float32 uncompressed EXR. Rust uses one batch for the whole sample budget. Blender timing wraps the entire render operation with still image output enabled. Both include host work and image output. These numbers measure application render latency. Timing isolated kernels would require separate instrumentation.
- The fresh configuration prepares a new Rust renderer on every call and disables Blender's Persistent Data option. The retained configuration keeps the Rust renderer and enables Persistent Data. Each call computes a new image from sample zero. The [CSV](cycles-timings.csv) includes the first call followed by all three timed repetitions. Reported medians use the last three. The speedup is the Cycles median divided by the Rust median, with equal weight per case in the geometric mean.
- Program startup, file loading and the image comparison are outside the timer. Rust builds its CPU geometry trees during import. Blender can perform scene synchronization and geometry processing during a render. Blender reused a process for multiple scenes on each device. The Rust benchmark started a process per scene and device. A first call can already benefit from cached driver code or a warm filesystem. The two engines ran in separate sequences. After correcting signed emission on Vulkan, the four affected GPU workloads (checker, brick, float math and noise) were measured again. The tables use the new results for those cases. Small differences can fall within normal run-to-run variation.
- The RGB column shows the largest relative RGB difference across the three portable-build comparisons. It is the sum of per-pixel Euclidean differences divided by the sum of the reference RGB vector lengths, measured from the final saved files for each device. The same saved reference for a device and case was used in both modes. Actual noise, different sampling sequences, approximations and missing Blender features all affect this metric. It is not a perceptual quality score.

## Inputs and settings

| Input | Resolution | Samples per pixel |
| --- | ---: | ---: |
| Factory startup scene from Blender 5.1 | 640 × 360 | 64 |
| Same startup scene at higher resolution | 1280 × 720 | 64 |
| Seven [Blender regression fixtures](blend-verification.md) | 320 × 320 | 32 |
| Gallery of 441 pillars on a plane | 640 × 360 | 32 |

The original Gallery test used four shared unit cube meshes, four matte materials and two point lights. It exercises instancing, visibility and indirect lighting. This local fixture and the external Blender files are not included in the repository. Input SHA-256 digests are recorded below to identify the exact files.

Both renderers used seed 0, automatic CPU thread selection, six bounces, up to 32 transparent bounces and a minimum light bounce setting of four. The reference also sets the diffuse, glossy, transmission and volume limits to six, with a box filter, full resolution, no time limit, no compositing, sequencer, motion blur, border, denoising, clamping or adaptive sampling. Rust uses fixed sampling with its own subpixel sequence. The benchmark checks the sample count for the entire film. The CPU resolves empty regions analytically when a pixel footprint is guaranteed to see a uniform background. Matching sample budgets therefore does not imply matching ray counts.

## Repeating a test

Prepare a separate reference EXR with the settings above using the same input and device. The [Rust comparison program](../examples/compare.rs) requires only the scene and that saved image. Blender was used independently to measure the reference. The Rust renderer never launches it.

```powershell
cargo build --release --locked --example compare
.\target\release\examples\compare.exe factory.blend cycles-optix.exr rust.exr GPU:0 640 360 64 4
.\target\release\examples\compare.exe factory.blend cycles-optix.exr rust.exr GPU:0 640 360 64 4 --reuse
```

Choose the device index reported by `cycles --list-devices` or use `CPU` with a CPU reference. The program reports load time, rendering time and total time through the EXR write in milliseconds. Use a unique output path. For the extra host-only measurement on this Windows machine, the benchmark used a separate target directory with `RUSTFLAGS="-C target-cpu=native -C target-feature=+crt-static"`. A processor-specific executable may require CPU features missing on other machines.

<details>
<summary>Input SHA-256 digests</summary>

```text
1335899143c7e77bcb0f6e3680fd99078c0af481a1238e4ed7d4eb1ddd7dd353  factory.blend
4dd47e1deccb6fda8ce6c325e897b705bd95c930a48a229cd0713bb2b3d7570a  checker.blend
9bb7dde1fdca9436bc63068791278b6845d7d69a345a97a63983858638840037  emission.blend
a4f4885ab479104bfa836aea4f6aaa6028d503ce3e5e7d02a4a02adcd8a69371  diffuse_normal_map.blend
e0798e71b7b7a61fe424f84b8d4f6997c28a4a0f77b6f57a37cf035fe1814cdf  glossy_normal_map.blend
01aa885b75a565dfbfc7c5c93a2b33cc43623f82c38a4e21773e28507c033636  float_math.blend
e015b440d07c0dae29a3e0df7c16268ee77b4988e0a647d4b12ee1d5f9f37e34  brick.blend
03fe830712cade1a5987ee535eb1909fd38d41a95a5ba89dff134998ee8d1e76  noise.blend
dbde9e9bdf09ca1d9c454a574547ace7d699f21bca956d6c5af09518a4e38796  gallery.blend
1335899143c7e77bcb0f6e3680fd99078c0af481a1238e4ed7d4eb1ddd7dd353  factory-hd.blend
```

</details>

## Effect of the changes in Rust Cycles

The first eight cases also ran on the earlier Rust renderer using the full film API. This table compares it with the updated portable release using combined-only output, with a new renderer per image. The requested output and sample budgets match. The changes include shader corrections, so the two versions can produce different images. These times use the same three-repeat median as the Blender comparison.

| Scene | Earlier CPU (ms) | Updated CPU (ms) | Earlier RTX (ms) | Updated RTX (ms) |
| --- | ---: | ---: | ---: | ---: |
| factory | 154.5 | 74.1 | 169.8 | 123.7 |
| checker | 67.4 | 23.0 | 155.0 | 115.1 |
| emission | 245.9 | 132.8 | 156.8 | 118.6 |
| diffuse_normal_map | 113.1 | 59.3 | 172.6 | 135.5 |
| glossy_normal_map | 370.7 | 180.4 | 160.0 | 135.4 |
| float_math | 72.1 | 39.4 | 221.8 | 158.1 |
| brick | 84.6 | 27.1 | 172.7 | 119.3 |
| noise | 73.0 | 32.1 | 165.6 | 119.7 |

## Changes behind the results

The [reusable renderer](../src/film.rs) keeps the CPU visibility index or Vulkan session alive. The CPU conservatively bins primary triangles, uses exact intersections within each bin and falls back to the full tree for complex regions. Secondary rays can skip their source mesh only after a bounding plane test. Single-lobe sampling avoids repeated material evaluation. Combined-only [GPU rendering](gpu.md) reduces film transfer from 120 to 24 bytes per pixel and keeps statistics local within a dispatch.

The comparison also exposed reversed Blender checker colors, a different brick tint function, incorrect treatment of shared Blender mesh attributes and normal maps that let reflection rays cross the surface. The timing tables use the corrected paths. Other differences remain, especially in procedural noise, float math and glossy shading.
