# Render time at matched reference error

On the ten workloads below, **Rust Cycles had lower repeat medians on both GPUs in all 40 GPU comparisons**. Each result passed the same image-error checks as its Cycles baseline. With scene data retained, the geometric mean speedup was **2.22× on the RTX 4090** and **8.56× on the integrated Radeon**.

The CPU was faster on five of ten workloads in each mode. Blender Cycles was faster on emission, glossy normal mapping, float math, noise and the instance gallery. First calls also varied. With scene reuse enabled, Rust won only four of ten first calls on the RTX and seven of ten on the Radeon. These results describe this workstation, these samples and these files.

| Mode | Device | Quality met | Faster median | Faster first call | Geometric mean speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| reused | Ryzen CPU | 10/10 | 5/10 | 5/10 | 0.96× |
| reused | RTX 4090 | 10/10 | 10/10 | 4/10 | 2.22× |
| reused | Radeon | 10/10 | 10/10 | 7/10 | 8.56× |
| fresh | Ryzen CPU | 10/10 | 5/10 | 5/10 | 1.14× |
| fresh | RTX 4090 | 10/10 | 10/10 | 10/10 | 13.24× |
| fresh | Radeon | 10/10 | 10/10 | 9/10 | 9.16× |

## Timing conditions

The tests used Windows x86-64 on a Ryzen 9 7950X3D with 32 logical processors, an NVIDIA GeForce RTX 4090 and integrated AMD Radeon Graphics. The comparison uses the [recorded Blender 5.3.1 Cycles baseline](cycles-comparison.md#what-the-timer-includes) with CPU, OptiX and HIP respectively, and the portable Rust release with CPU and Vulkan. Both GPU renders use only the selected adapter. The Rust renderer does not use Blender or any of its shader tools.

- Each run began with a loaded scene and ended after writing a scene-linear float32 uncompressed RGBA EXR. Import, program launch, compiling the Rust executable and comparing the saved output are outside the timer. Rust prepares CPU geometry during import. Some scene synchronization and geometry work occurs inside Blender's timer.
- Each sequence contains an initial render and three repeats. Every call starts at sample zero. The tables use the median of those three repeats. Each speedup divides the Cycles median by the Rust median. All scenes have equal weight in the geometric mean.
- Reused mode keeps a Rust renderer or enables Blender Persistent Data. Fresh mode rebuilds the Rust renderer or disables Persistent Data. Fresh mode can still reuse the Vulkan instance, idle device and disk cache. Rust starts a process per scene and device. Blender reused a process across scenes. First calls can benefit from previous filesystem or driver caching.
- Both engines used fixed sampling, a box filter, six bounces, up to 32 transparent bounces and no denoising or adaptive termination. See [settings and file digests](cycles-comparison.md#inputs-and-settings). The startup scene was rendered at 640 × 360 and 1280 × 720, the gallery at 640 × 360 and all others at 320 × 320.

Times are **Cycles / Rust in ms (speedup)**. Where two Rust sample counts appear, the CPU count comes first and the GPU count second. The time for all extra Rust samples is included.

### Retained scene and device

| Scene | Cycles spp | Rust spp | Ryzen CPU | RTX 4090 | Radeon |
| --- | ---: | ---: | ---: | ---: | ---: |
| factory | 64 | 64 | 166.6 / 63.2 (2.64×) | 19.0 / 9.0 (2.11×) | 1125.4 / 41.2 (27.31×) |
| checker | 32 | 32 | 36.0 / 21.7 (1.66×) | 7.5 / 4.5 (1.67×) | 261.6 / 24.8 (10.56×) |
| emission | 32 | 64 | 152.8 / 264.6 (0.58×) | 17.9 / 5.9 (3.04×) | 1064.2 / 290.4 (3.66×) |
| diffuse_normal_map | 32 | 32 | 94.6 / 63.1 (1.50×) | 11.8 / 4.6 (2.60×) | 648.8 / 38.1 (17.03×) |
| glossy_normal_map | 32 | 64 | 165.7 / 374.7 (0.44×) | 19.1 / 6.2 (3.07×) | 1296.6 / 313.6 (4.13×) |
| float_math | 32 | 128 / 64 | 47.8 / 215.7 (0.22×) | 9.3 / 4.9 (1.88×) | 326.6 / 44.3 (7.37×) |
| brick | 32 | 32 | 38.1 / 24.0 (1.58×) | 8.6 / 4.3 (2.00×) | 294.3 / 31.5 (9.33×) |
| noise | 32 | 32 | 51.9 / 80.7 (0.64×) | 8.2 / 5.8 (1.41×) | 269.1 / 107.2 (2.51×) |
| gallery | 32 | 64 | 626.3 / 985.6 (0.64×) | 40.8 / 11.5 (3.54×) | 3998.1 / 712.5 (5.61×) |
| factory-hd | 64 | 64 | 666.0 / 240.5 (2.77×) | 56.9 / 32.1 (1.77×) | 4454.9 / 151.1 (29.49×) |

### New renderer per image

| Scene | Cycles spp | Rust spp | Ryzen CPU | RTX 4090 | Radeon |
| --- | ---: | ---: | ---: | ---: | ---: |
| factory | 64 | 64 | 190.2 / 62.0 (3.07×) | 310.5 / 16.9 (18.39×) | 1254.0 / 46.1 (27.17×) |
| checker | 32 | 32 | 43.7 / 21.6 (2.02×) | 297.3 / 12.3 (24.16×) | 368.3 / 26.7 (13.80×) |
| emission | 32 | 64 | 221.6 / 267.4 (0.83×) | 356.8 / 17.6 (20.24×) | 1327.1 / 304.7 (4.36×) |
| diffuse_normal_map | 32 | 32 | 118.6 / 63.7 (1.86×) | 312.1 / 31.8 (9.81×) | 790.6 / 52.2 (15.15×) |
| glossy_normal_map | 32 | 64 | 209.4 / 374.1 (0.56×) | 315.8 / 30.1 (10.48×) | 1467.0 / 331.3 (4.43×) |
| float_math | 32 | 128 / 64 | 63.7 / 210.2 (0.30×) | 310.1 / 57.6 (5.38×) | 634.2 / 115.4 (5.49×) |
| brick | 32 | 32 | 44.1 / 25.1 (1.76×) | 296.6 / 17.1 (17.34×) | 421.2 / 34.4 (12.25×) |
| noise | 32 | 32 | 60.8 / 81.1 (0.75×) | 285.0 / 17.6 (16.19×) | 393.7 / 110.5 (3.56×) |
| gallery | 32 | 64 | 642.6 / 971.7 (0.66×) | 320.6 / 22.5 (14.26×) | 4121.6 / 724.0 (5.69×) |
| factory-hd | 64 | 64 | 650.5 / 239.8 (2.71×) | 329.9 / 39.8 (8.29×) | 4379.0 / 157.3 (27.83×) |

## How image quality was checked

For each of the [ten input files and resolutions](cycles-comparison.md#inputs-and-settings), I rendered an independent 2,048-sample Cycles OptiX reference with seed 937. I compared the saved scene-linear, 32-bit RGBA EXRs from **both** engines to that same reference. The timed Cycles baseline uses 32 samples for the regression fixtures and gallery and 64 for the two startup renders. Both timed engines use seed 0. Rust's sample budget was increased for scenes where the first comparison showed higher error. This measures a tested configuration. Other sample counts may reach the threshold sooner.

The [quality example](../examples/quality.rs) rejects nonfinite images, zero-energy references and dimension mismatches. A pass requires all three errors to be at most the corresponding Cycles measurement on the same device.

- **Relative RMS** is 100 times the square root of the total squared RGB difference divided by the total squared reference RGB, with the ratio taken inside the square root.
- **Relative absolute error** is 100 times the sum of per-pixel Euclidean RGB differences divided by the sum of reference RGB vector lengths.
- **Alpha error** is the mean absolute alpha difference. It was zero at the reported precision throughout.

The table reports **relative RMS / relative absolute error**, both in percent. The Cycles column shows the CPU values for orientation. The [CSV](quality-timings.csv) contains each device's own reference errors, all samples and timings. These aggregate metrics include both noise and bias. They cannot establish pixel identity, statistical equivalence across seeds or complete shader parity.

| Scene | Cycles | Rust CPU | Rust RTX 4090 | Rust Radeon |
| --- | ---: | ---: | ---: | ---: |
| factory | 0.2751 / 0.1030 | 0.1954 / 0.0375 | 0.1953 / 0.0375 | 0.1953 / 0.0375 |
| checker | 1.1299 / 0.3178 | 1.1085 / 0.3150 | 1.1074 / 0.3144 | 1.1085 / 0.3146 |
| emission | 1.2206 / 0.6645 | 0.8764 / 0.5092 | 0.8314 / 0.4607 | 0.8314 / 0.4607 |
| diffuse_normal_map | 0.3833 / 0.1891 | 0.3379 / 0.1863 | 0.3379 / 0.1863 | 0.3379 / 0.1863 |
| glossy_normal_map | 5.6652 / 4.1394 | 5.5444 / 3.9510 | 5.5155 / 3.9703 | 5.5153 / 3.9703 |
| float_math | 0.5974 / 0.1947 | 0.2801 / 0.1470 | 0.3999 / 0.1802 | 0.3999 / 0.1802 |
| brick | 1.0598 / 0.3246 | 0.7663 / 0.2479 | 0.7661 / 0.2478 | 0.7670 / 0.2480 |
| noise | 0.4306 / 0.1606 | 0.3998 / 0.1525 | 0.3994 / 0.1524 | 0.3999 / 0.1526 |
| gallery | 3.2387 / 2.8419 | 3.2057 / 2.8285 | 3.2187 / 2.8311 | 3.2188 / 2.8312 |
| factory-hd | 0.2244 / 0.0954 | 0.1484 / 0.0314 | 0.1476 / 0.0314 | 0.1481 / 0.0314 |

## Vulkan initialization

I profiled the 640 × 360 startup scene at 64 samples in two new Rust processes per adapter, each creating a renderer twice. The first process started with an empty application cache. The second reused the generated cache. These are individual observations, with driver and filesystem caches left in place. Times include the EXR write except in the two pipeline columns.

| Adapter | Prior first image | New empty cache | New populated cache | New renderer in second process | Pipeline empty | Pipeline populated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 398.45 ms | 423.04 ms | 208.09 ms | 16.52 ms | 203.23 ms | 9.75 ms |
| Integrated Radeon | 1871.89 ms | 333.61 ms | 177.24 ms | 45.95 ms | 156.74 ms | 1.69 ms |

The earlier build had different shaders. The two new columns show the effect of caching with the same code. A new shader still has to compile. On the RTX 4090 the empty-cache first image took longer than the old build, and the loader and logical device still accounted for 176 ms in the second process. On the Radeon, selecting compute traversal for small scenes removed an earlier 1,334 ms acceleration build. Large scenes can still pay that cost. See [startup and reuse](gpu.md#startup-and-reuse) for profiling and cache controls.

## Renderer changes and limits

- The Blender reader shares generated texture bounds across material slots and reads point-light radius, Principled GGX distribution, and fully sharp subdivision edges. Smooth UV islands, limit-surface positions and vertex tangents affect the checkerboard and highlights in the shaded tests. Fractional creases and the full set of Blender subdivision controls remain approximate.
- CPU and GPU shaders use 1D to 4D gradient noise with fractional detail, lacunarity, distortion and multiple color channels. The implementation covers fractional Brownian motion. Other noise modes and all of Blender's node options have not been verified.
- A Rust build step numerically integrates dielectric GGX into a shared lookup table. The renderer can integrate a constant sky on flat, opaque dielectric faces when their plane bounds the whole scene on one side. Reverse sides and obstructed faces continue tracing. This numerical integration and the other sampling changes affect variance, so equal sample counts need not produce equal error.
- The [35-scene import checks](blend-verification.md) compare Rust CPU and Vulkan internally. Unsupported modifiers, node options and differences in shading or ray sampling can still change individual pixels. See [remaining compatibility gaps](../README.md#compatibility-and-remaining-work).

## Repeat a comparison

Use the same scene and independently prepared Cycles reference files. The first example measures an RTX render of the 640 × 360 startup scene. The second reads three linear images and prints relative RMS, relative absolute error and alpha MAE. Choose a separate output path for the Rust render.

```powershell
cargo build --locked --release --example compare --example quality
.\target\release\examples\compare.exe factory.blend cycles-optix.exr rust.exr GPU:0 640 360 64 4 --reuse
.\target\release\examples\quality.exe high.exr cycles-optix.exr rust.exr
```

Omit `--reuse` to recreate the renderer on every call. Use `CPU` or the Vulkan adapter index from `cycles --list-devices` and the matching Cycles baseline. The scene files and EXRs are external benchmark inputs. They are unnecessary for building or running the renderer.
