# Render time at matched reference error

The [Rust optimization results](#rust-optimization-results) compare the updated renderer with the build used for the Blender comparison below.

On this workstation Rust Cycles at `7909cf9` beat the recorded Blender Cycles repeat median in **60 of 60 comparisons** and its first render time in **60 of 60**. All 60 final images met the same three reference-error limits. The ten scenes ran on three devices with two renderer lifetimes. See [measurements and settings](quality-timings.csv).

Two choices affect how to use these numbers. The CPU results include adaptive sampling or denoising on four scenes. Both programs kept a process open across scenes, so later jobs could reuse initialized devices. The [fixed-sample CPU control](#fixed-sample-cpu-control) and [independent cold GPU launches](#independent-cold-gpu-launches) show what changes when those conditions differ.

Some margins are narrow. The retained glossy first call on the RTX was 267.7 ms against 273.2 ms. The retained emission first call on the Radeon was 1,273.7 ms against 1,290.7 ms. Run-to-run variation could reverse these results.

| Mode | Device | Quality met | Faster median | Faster first call | Geometric mean speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| reused | Ryzen CPU | 10/10 | 10/10 | 10/10 | 1.63× |
| reused | RTX 4090 | 10/10 | 10/10 | 10/10 | 2.09× |
| reused | Radeon | 10/10 | 10/10 | 10/10 | 7.87× |
| fresh | Ryzen CPU | 10/10 | 10/10 | 10/10 | 1.88× |
| fresh | RTX 4090 | 10/10 | 10/10 | 10/10 | 11.54× |
| fresh | Radeon | 10/10 | 10/10 | 10/10 | 9.02× |

## Benchmark conditions

The tests used Windows x86-64 on a Ryzen 9 7950X3D with 32 logical processors, an NVIDIA GeForce RTX 4090 and integrated AMD Radeon Graphics. Rust used a standard portable release build with CPU or Vulkan. The [recorded Blender 5.3.1 Cycles baseline](cycles-comparison.md#what-the-timer-includes) used CPU, OptiX and HIP respectively. Only the selected adapter participated in each GPU job. The Cycles times come from the earlier run on this machine. All 30 saved baseline images were measured again and their errors agreed with the recorded values. All ten input files matched the [published digests](cycles-comparison.md#inputs-and-settings).

- Each timing starts with a loaded scene and includes rendering, any requested filtering and writing a scene-linear float32 uncompressed RGBA EXR. Import, launch and error measurement are outside the timer. Rust prepares CPU geometry during import. Some synchronization and geometry work occurs inside Blender's timer.
- Each device and mode runs the scenes in table order in one process. Rust starts with a separate application cache directory for each mode. Filesystem and driver caches stay in place. The first call includes any device, acceleration and shader setup required at that point. Each case then runs three more times. Every call starts at sample zero. Speedups divide the Cycles median of those three repeats by the Rust median, with equal weight per scene in the geometric mean.
- Reused mode keeps the Rust renderer or enables Blender Persistent Data. Fresh mode rebuilds the Rust renderer or disables Persistent Data. The Vulkan instance, device pool and pipeline cache can still be reused in fresh mode. The comparison program releases idle devices after the last job.
- Both engines use a box filter, seed 0, six bounces and up to 32 transparent bounces. The two factory scenes are 640 × 360 and 1280 × 720, the gallery is 640 × 360 and all others are 320 × 320. Cycles uses fixed sampling without denoising. All timed Rust GPU renders also use fixed sampling without denoising.

### CPU settings

The CPU runs use the following exceptions to fixed sampling without filtering. Adaptive runs begin checking convergence at 16 samples. The average includes analytically resolved empty pixels. The controls below keep the same scenes and reference images. Filtering can reduce noise and also smooth fine detail. The indirect filter leaves emission, direct highlights and shadows unchanged.

| Scene | Maximum spp | Average spp | Adaptive threshold | Filter |
| --- | ---: | ---: | ---: | --- |
| emission | 16 | 16.00 | 0 | Combined |
| glossy_normal_map | 28 | 23.29 | 0.034 | Indirect only |
| noise | 64 | 18.34 | 0.007 | None |
| gallery | 32 | 32.00 | 0 | Indirect only |

Times below are **Cycles / Rust in ms (speedup)**. Rust sample caps in a split cell are listed in CPU, RTX and Radeon order. All sample and filtering costs are included.

### Retained scene and device

| Scene | Cycles spp | Rust spp | Ryzen CPU | RTX 4090 | Radeon |
| --- | ---: | ---: | ---: | ---: | ---: |
| factory | 64 | 64 | 166.6 / 65.9 (2.53×) | 19.0 / 8.1 (2.36×) | 1125.4 / 39.5 (28.52×) |
| checker | 32 | 32 | 36.0 / 21.9 (1.64×) | 7.5 / 4.9 (1.54×) | 261.6 / 25.2 (10.36×) |
| emission | 32 | 16 / 64 / 44 | 152.8 / 78.5 (1.95×) | 17.9 / 7.4 (2.44×) | 1064.2 / 938.8 (1.13×) |
| diffuse_normal_map | 32 | 32 | 94.6 / 63.1 (1.50×) | 11.8 / 4.1 (2.86×) | 648.8 / 37.8 (17.17×) |
| glossy_normal_map | 32 | 28 / 64 / 64 | 165.7 / 150.9 (1.10×) | 19.1 / 8.8 (2.18×) | 1296.6 / 661.0 (1.96×) |
| float_math | 32 | 32 | 47.8 / 29.8 (1.60×) | 9.3 / 3.7 (2.53×) | 326.6 / 18.0 (18.16×) |
| brick | 32 | 32 | 38.1 / 25.5 (1.49×) | 8.6 / 4.8 (1.82×) | 294.3 / 30.6 (9.63×) |
| noise | 32 | 64 / 32 / 32 | 51.9 / 36.2 (1.43×) | 8.2 / 6.2 (1.33×) | 269.1 / 102.1 (2.63×) |
| gallery | 32 | 32 / 64 / 64 | 626.3 / 540.2 (1.16×) | 40.8 / 12.6 (3.25×) | 3998.1 / 710.7 (5.63×) |
| factory-hd | 64 | 64 | 666.0 / 266.3 (2.50×) | 56.9 / 38.8 (1.47×) | 4454.9 / 142.5 (31.26×) |

### Fresh renderer

| Scene | Cycles spp | Rust spp | Ryzen CPU | RTX 4090 | Radeon |
| --- | ---: | ---: | ---: | ---: | ---: |
| factory | 64 | 64 | 190.2 / 63.9 (2.98×) | 310.5 / 19.1 (16.27×) | 1254.0 / 44.3 (28.33×) |
| checker | 32 | 32 | 43.7 / 23.3 (1.88×) | 297.3 / 13.5 (22.06×) | 368.3 / 27.6 (13.35×) |
| emission | 32 | 16 / 64 / 44 | 221.6 / 81.0 (2.73×) | 356.8 / 19.6 (18.18×) | 1327.1 / 944.9 (1.40×) |
| diffuse_normal_map | 32 | 32 | 118.6 / 63.6 (1.87×) | 312.1 / 36.4 (8.58×) | 790.6 / 52.7 (15.00×) |
| glossy_normal_map | 32 | 28 / 64 / 64 | 209.4 / 153.9 (1.36×) | 315.8 / 31.2 (10.11×) | 1467.0 / 676.4 (2.17×) |
| float_math | 32 | 32 | 63.7 / 30.2 (2.11×) | 310.1 / 65.0 (4.77×) | 634.2 / 21.8 (29.13×) |
| brick | 32 | 32 | 44.1 / 26.5 (1.67×) | 296.6 / 19.2 (15.44×) | 421.2 / 37.7 (11.16×) |
| noise | 32 | 64 / 32 / 32 | 60.8 / 40.0 (1.52×) | 285.0 / 20.0 (14.26×) | 393.7 / 104.9 (3.75×) |
| gallery | 32 | 32 / 64 / 64 | 642.6 / 565.0 (1.14×) | 320.6 / 32.1 (10.00×) | 4121.6 / 724.9 (5.69×) |
| factory-hd | 64 | 64 | 650.5 / 270.5 (2.40×) | 329.9 / 46.7 (7.07×) | 4379.0 / 146.6 (29.86×) |

## Fixed-sample CPU control

With adaptive sampling and filtering disabled, the CPU beat Cycles in **6/10** reused and **7/10** fresh cases. This [control run](fixed-cpu.csv) used the previous quality-matched Rust sample counts except for float math, which meets both RGB thresholds at 32 spp after removing zero-strength lights. The five earlier CPU losses are shown below as retained medians in milliseconds. The previous column is from commit `aa16ec8`.

| Scene | Cycles | Previous Rust | Fixed, unfiltered Rust | Tuned Rust |
| --- | ---: | ---: | ---: | ---: |
| emission | 152.8 | 264.6 | 261.1 | 78.5 |
| glossy_normal_map | 165.7 | 374.7 | 356.9 | 150.9 |
| float_math | 47.8 | 215.7 | 30.9 | 29.8 |
| noise | 51.9 | 80.7 | 52.5 | 36.2 |
| gallery | 626.3 | 985.6 | 1022.8 | 540.2 |

## How image quality was checked

The final saved output of each sequence was compared with the same independent 2,048-sample Cycles OptiX reference for that scene, rendered with seed 937. The [Rust quality tool](../examples/quality.rs) rejects nonfinite images, zero-energy references and dimension mismatches. To pass, each of three errors must be no greater than the corresponding Cycles error for the same scene and device.

- Relative RMS is 100 times the square root of the total squared RGB difference divided by the total squared reference RGB, taking the ratio inside the square root.
- Relative absolute error is 100 times the sum of per-pixel Euclidean RGB differences divided by the sum of reference RGB vector lengths.
- Alpha error is the mean absolute alpha difference. It was zero at the reported precision throughout.

The table reports **relative RMS / relative absolute error**, both in percent. The Cycles column shows the CPU values for orientation. The [CSV](quality-timings.csv) contains each device's own limits. These are aggregate error measures on one seed. Settings were tuned on these inputs. The results cannot establish pixel identity, performance on other scenes or complete shader parity.

| Scene | Cycles CPU | Rust CPU | Rust RTX | Rust Radeon |
| --- | ---: | ---: | ---: | ---: |
| factory | 0.2751 / 0.1030 | 0.2019 / 0.0378 | 0.2022 / 0.0378 | 0.2024 / 0.0379 |
| checker | 1.1299 / 0.3178 | 1.0935 / 0.3119 | 1.0926 / 0.3115 | 1.0935 / 0.3120 |
| emission | 1.2206 / 0.6645 | 0.7988 / 0.3088 | 0.8315 / 0.4608 | 1.1097 / 0.6087 |
| diffuse_normal_map | 0.3833 / 0.1891 | 0.3350 / 0.1853 | 0.3350 / 0.1853 | 0.3350 / 0.1853 |
| glossy_normal_map | 5.6652 / 4.1394 | 5.5693 / 4.0360 | 5.5389 / 3.9719 | 5.5389 / 3.9719 |
| float_math | 0.5974 / 0.1947 | 0.2844 / 0.0620 | 0.2848 / 0.0621 | 0.2849 / 0.0621 |
| brick | 1.0598 / 0.3246 | 0.7358 / 0.2170 | 0.7351 / 0.2167 | 0.7357 / 0.2170 |
| noise | 0.4306 / 0.1606 | 0.3195 / 0.1519 | 0.4161 / 0.1347 | 0.4160 / 0.1349 |
| gallery | 3.2387 / 2.8419 | 3.1513 / 2.5191 | 3.2146 / 2.8304 | 3.2145 / 2.8303 |
| factory-hd | 0.2244 / 0.0954 | 0.1466 / 0.0313 | 0.1464 / 0.0313 | 0.1461 / 0.0313 |

## Independent cold GPU launches

For each device and scene, the [startup profile](gpu-startup.csv) measures two new Rust processes. The first has a unique, empty application cache. The second can load the first process's pipeline data. Driver and OS caches were left intact. The timers include EXR writing. Initialization includes loader, instance, enumeration and logical device creation. Pipeline time is separate. All stage times and total times below are milliseconds for the 640 × 360 factory image.

| GPU | Prior empty | Empty | Populated | Init, empty | Pipeline, empty | Pipeline, populated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 423.04 | 376.22 | 212.90 | 227.15 | 127.25 | 1.31 |
| Radeon | 333.61 | 394.34 | 173.79 | 180.31 | 169.47 | 1.33 |

The Radeon single launch was slower than the previous observation. To check the variation, I ran [six additional pairs per GPU](startup-pairs.csv) with the saved previous Rust executable and the current build, alternating which ran first and giving each process its own empty application cache. In the first pair, the RTX pipeline took 242.1 ms before and 98.4 ms after, with total times of 519.2 and 324.7 ms. The Radeon pipeline took 218.1 and 165.0 ms, with total times of 451.0 and 386.6 ms. Later pipeline times fell below 11 ms even with zero application cache bytes, consistent with driver caching. Across all six pairs median total time changed from 250.6 to 238.5 ms on the RTX and from 203.6 to 204.5 ms on the Radeon. The measurements do not show a consistent standalone startup gain on both devices.

### From device selection through image output

I also ran Blender 5.3.1 separately for each scene and GPU. With device selection timed for both engines, Rust was faster on **20/20 standalone medians** and **20/20 first attempts**. All 60 Rust images met all three error limits against the corresponding Cycles runs. The [individual timings and error measurements](standalone-gpu.csv) include three independent processes per engine, scene and GPU. The table shows median milliseconds.

| Scene | RTX Cycles | RTX Rust | Radeon Cycles | Radeon Rust |
| --- | ---: | ---: | ---: | ---: |
| factory | 1816.8 | 376.2 | 1663.5 | 301.6 |
| checker | 1653.9 | 323.8 | 806.7 | 215.3 |
| emission | 1553.8 | 424.7 | 1749.8 | 1311.8 |
| diffuse_normal_map | 1570.3 | 466.7 | 1302.0 | 291.8 |
| glossy_normal_map | 1582.5 | 482.7 | 1956.2 | 951.5 |
| float_math | 1543.9 | 367.9 | 1045.1 | 223.0 |
| brick | 1574.1 | 296.8 | 866.1 | 224.1 |
| noise | 1603.5 | 341.9 | 810.9 | 366.0 |
| gallery | 1570.4 | 335.2 | 4527.9 | 2466.6 |
| factory-hd | 1548.7 | 335.6 | 5009.8 | 388.1 |

The timer starts with a loaded scene and no selected GPU. In background Blender with factory preferences, it covers choosing the backend, calling `get_devices_for_type` for that backend alone, enabling only the target GPU, rendering with Persistent Data on and writing the EXR. In Rust it covers Vulkan loading and enumeration, logical device and pipeline creation, acceleration setup, rendering and EXR output. The Rust executable was byte-identical across trials and ran from two different paths. Each Rust process started with an empty application cache. Trial one uses the empty-cache runs from the startup profile. The engines ran in separate sequences. Driver caches were left intact, so a new process does not guarantee a shader recompile.

Device selection alone took 1158.8–1551.6 ms for OptiX and 14.4–31.0 ms for HIP. This matters when comparing to a running application. Subtracting the measured Vulkan loader, instance and enumeration stages from each Rust trial and comparing with Blender's render call after selection gives an estimated **10/10 RTX** and **10/10 Radeon** faster medians. Logical device creation and compilation remain in the Rust time.

An earlier standalone control timed Blender only after `refresh_devices` and device selection, while Rust still paid all startup costs. The same Rust launches won **5/10 RTX** and **10/10 Radeon** medians against that control. Emission, both normal maps, float math and noise were slower on the RTX. The CSV preserves that separate Blender run under `after_refresh_`. The timing boundary and caches can change the outcome substantially. See [startup and reuse](gpu.md#startup-and-reuse) for profiling controls.

## Rust optimization results

The table compares `7909cf9` with the updated renderer on the same workstation. Times are median milliseconds for a reused renderer, including filtering where enabled and writing the EXR. The [fixed CPU settings](fixed-cpu.csv) disable adaptive sampling and filtering. The other columns use the [matched-error settings](quality-timings.csv). Both Rust builds used identical settings and sample counts in each comparison.

Each process ran the ten scenes in order. Each scene had one warm-up excluded from the median and four measured repeats. For each column, the original build ran first, followed by two runs of the updated build, then the original build again. One CPU baseline run was unusually slow, so both CPU columns include a second set in reverse order. The medians include every measured repeat, 16 per CPU entry and eight per GPU entry. Small differences can change between runs.

| Scene | CPU, fixed | CPU, matched | RTX 4090 | Radeon |
| --- | ---: | ---: | ---: | ---: |
| `factory` | 63.86 → 48.16 | 64.02 → 47.23 | 8.74 → 6.92 | 39.31 → 34.84 |
| `checker` | 21.55 → 16.75 | 21.42 → 16.49 | 4.60 → 4.30 | 25.17 → 24.39 |
| `emission` | 256.00 → 202.62 | 76.61 → 61.68 | 6.05 → 4.89 | 946.54 → 920.94 |
| `diffuse_normal_map` | 63.06 → 59.25 | 63.90 → 58.44 | 4.85 → 4.07 | 39.70 → 36.20 |
| `glossy_normal_map` | 354.48 → 296.10 | 147.62 → 120.98 | 6.37 → 5.47 | 662.35 → 668.02 |
| `float_math` | 28.67 → 20.29 | 28.92 → 20.36 | 4.52 → 4.06 | 18.69 → 18.27 |
| `brick` | 24.53 → 20.89 | 25.60 → 21.19 | 4.34 → 4.16 | 32.51 → 30.81 |
| `noise` | 52.78 → 48.36 | 35.32 → 31.40 | 5.81 → 4.97 | 102.56 → 101.21 |
| `gallery` | 997.03 → 754.25 | 515.82 → 391.67 | 11.55 → 9.74 | 712.97 → 705.87 |
| `factory-hd` | 253.53 → 187.21 | 250.27 → 181.85 | 30.29 → 24.90 | 145.41 → 127.95 |
| Geometric mean speedup | 1.24× | 1.26× | 1.16× | 1.05× |

All 40 final EXRs met the recorded Cycles limits for normalized RGB error, relative RGB distance and alpha error. The CPU and RTX outputs were byte-identical to the original build. Four Radeon outputs changed slightly after the ray bounds fix. The largest change in normalized RGB error was under 0.00011 percentage points. The [35-scene import checks](blend-verification.md) reproduced the reported error values on both GPUs.

The updated build was faster than the original in 39 of 40 medians. Radeon glossy normal mapping took 0.9% longer. Against the previously recorded Blender Cycles medians, the matched settings were faster in 30 of 30 comparisons. With the fixed sample counts and no filtering, seven CPU scenes were faster than Blender Cycles. Emission, glossy normal mapping and gallery were still slower. Blender was not retimed for this update.

### Two GPUs in one process

With `--device GPU:ALL --batch 64 -s 64 --width 320 --height 320 --bounces 6 --no-denoise --adaptive 0`, each invocation started a new process and wrote an EXR. The first launch for each build used a new application cache directory. Each subsequent scene also needed its own pipeline. Driver and OS caches remained intact. Each first-launch time is a single measurement and can vary substantially. The last column shows the median of the next three launches. Times are the CLI's reported seconds to save, rounded to hundredths.

| Scene | First launch | Subsequent launches |
| --- | ---: | ---: |
| `emission` | 0.77 → 0.42 | 0.40 → 0.22 |
| `glossy_normal_map` | 0.60 → 0.36 | 0.28 → 0.22 |
| `factory` | 0.38 → 0.29 | 0.20 → 0.19 |
| `gallery` | 2.00 → 1.79 | 0.26 → 0.21 |

## Repeat the measurements

Build the examples with Cargo and provide the input scenes and independent reference files. The following PowerShell commands time two jobs in one process and then check the second output. Choose a new private cache directory for a cold test.

```powershell
cargo build --locked --release --example compare --example quality
$env:RUST_CYCLES_CACHE_DIR = "$PWD\target\my-benchmark-cache"
.\target\release\examples\compare.exe factory.blend factory-CPU.exr image.exr CPU 640 360 64 4 --reuse --next glossy_normal_map.blend glossy_normal_map-CPU.exr glossy.exr CPU 320 320 28 4 --adaptive=0.034 --denoise-indirect --reuse
.\target\release\examples\quality.exe glossy_normal_map-high.exr glossy_normal_map-CPU.exr glossy.exr
```

Omit `--reuse` on each job for fresh renderers. Use `--denoise` for combined filtering or `--denoise-indirect` for indirect filtering. The renderer CLI takes `--adaptive 0.034` with a space. For GPU tests choose the appropriate `GPU:N` from `cycles --list-devices` and supply the matching Cycles EXR. For standalone launches use a single job per process. The [35-scene import checks](blend-verification.md) compare the Rust backends independently. See [remaining compatibility gaps](../README.md#compatibility-and-remaining-work) for unsupported scene features.
