# Blender import and GPU checks

The Windows release rendered all 35 selected [Blender regression scenes](https://projects.blender.org/blender/blender/src/branch/main/tests/files/render) on the CPU, NVIDIA GeForce RTX 4090 and integrated AMD Radeon Graphics. Relative error against the Rust CPU backend was below 1% in 23 scenes on the RTX 4090 and 24 on the Radeon.

These measurements compare **three executions of Rust Cycles**. The [Blender Cycles comparison](quality-performance.md) measures time and image differences against Blender itself. In particular, a missing modifier or an approximate node can affect all three renders in the same way. The generated, UV and window coordinate tests each logged skipped Geometry Nodes and Bevel modifiers. The generated coordinate scene also skipped armature deformation.

The [comparison example](../examples/verify_blend.rs) renders each saved scene at 80 × 80 pixels and four samples per pixel with the same seed. It compares linear RGB before denoising and display transforms. Relative error is the sum of Euclidean RGB differences divided by the sum of CPU RGB lengths. A displayed zero is rounded to four decimal places. White Noise hashes floating-point coordinates, so small changes in the input can change the output color completely. Mix Color contains divisions by values near zero, which can give a few pixels disproportionate weight.

| Scene | RTX 4090 | Radeon |
| --- | ---: | ---: |
| `blackbody` | 1.2804% | 1.2804% |
| `brick` | 0.0016% | 0.0011% |
| `camera_data_distance` | 0.0000% | 0.0000% |
| `camera_data_vector` | 0.0257% | 0.0257% |
| `checker` | 0.0000% | 0.0063% |
| `constant_fold` | 0.9921% | 0.9921% |
| `diffuse_normal_map` | 0.0000% | 0.0000% |
| `emission` | 1.0186% | 1.0186% |
| `float_math` | 1.6774% | 1.6774% |
| `fresnel_layer_weight` | 0.0075% | 0.0000% |
| `glossy_normal_map` | 5.3592% | 5.3591% |
| `gradient` | 0.0004% | 0.0004% |
| `holdout` | 3.5481% | 3.5481% |
| `hsv` | 0.0012% | 0.0001% |
| `image` | 0.0057% | 0.0063% |
| `invert` | 0.0040% | 0.0000% |
| `magic` | 0.0006% | 0.0004% |
| `material_output_selection` | 0.0000% | 0.0000% |
| `mix_color` | 1.7088% | 0.4133% |
| `node_group_color` | 2.6623% | 2.6622% |
| `node_group_float` | 3.9915% | 3.9915% |
| `node_group_vector` | 2.6212% | 2.6212% |
| `noise` | 0.0175% | 0.0155% |
| `normal` | 0.0021% | 0.0000% |
| `object_info` | 0.0010% | 0.0000% |
| `scene_time` | 0.0039% | 0.0000% |
| `texture_coordinate_generated` | 0.0000% | 0.0000% |
| `texture_coordinate_uv` | 0.0000% | 0.0000% |
| `texture_coordinate_window` | 5.1656% | 5.1656% |
| `vector_math` | 3.5213% | 3.5213% |
| `voronoi_f1` | 0.0011% | 0.0011% |
| `wave_bands_sine` | 0.0040% | 0.0040% |
| `wave_rings_sine` | 0.0037% | 0.0039% |
| `wavelength` | 0.0001% | 0.0000% |
| `white_noise_1spp` | 14.5466% | 14.0585% |

## Other checks

- The standalone executable rendered the Blender 5.1 startup scene on the CPU and each GPU with an empty process `PATH`. Both GPUs produced identical PNGs at 256 × 144 with eight samples and denoising. The 3.6 startup file produced the same GPU PNG. A 2.93 startup file also rendered.
- A separate `GPU:ALL` run wrote a multilayer OpenEXR file.
- The [in-tree import tests](../src/blend/tests.rs) construct files directly in Rust, including one with two meshes, reused block addresses, a camera and linked shader sockets. The [shader tests](../tests/shaders.rs) check known ray classifications, volume integration, holdout alpha and image filtering, plus CPU and GPU agreement for selected materials.
