# Blender import and GPU checks

The Windows release rendered all 35 selected [Blender regression scenes](https://projects.blender.org/blender/blender/src/branch/main/tests/files/render) on the CPU, NVIDIA GeForce RTX 4090 and integrated AMD Radeon Graphics. Each GPU produced a relative error below 1% in 22 scenes compared with this project's CPU backend.

These measurements compare **three executions of Rust Cycles**. They do not measure error against Blender. In particular, a missing modifier or an approximate node can affect all three renders in the same way. The generated, UV and window coordinate tests each logged skipped Geometry Nodes and Bevel modifiers. The generated coordinate scene also skipped armature deformation.

The [comparison example](../examples/verify_blend.rs) renders each saved scene at 80 × 80 pixels and four samples per pixel with the same seed. It compares linear RGB before denoising and display transforms. Relative error is the sum of Euclidean RGB differences divided by the sum of CPU RGB lengths. A displayed zero is rounded to four decimal places. White Noise hashes floating-point coordinates, so small changes in the input can change the output color completely. Mix Color contains divisions by values near zero, which can give a few pixels disproportionate weight.

| Scene | RTX 4090 | Radeon |
| --- | ---: | ---: |
| `blackbody` | 4.0383% | 4.0383% |
| `brick` | 0.0017% | 0.0016% |
| `camera_data_distance` | 0.0000% | 0.0000% |
| `camera_data_vector` | 0.0193% | 0.0193% |
| `checker` | 0.2341% | 0.2341% |
| `constant_fold` | 3.1462% | 3.1462% |
| `diffuse_normal_map` | 1.2878% | 1.2878% |
| `emission` | 3.1806% | 3.1806% |
| `float_math` | 4.1942% | 4.1942% |
| `fresnel_layer_weight` | 0.0075% | 0.0000% |
| `glossy_normal_map` | 4.0867% | 4.0838% |
| `gradient` | 0.0004% | 0.0004% |
| `holdout` | 3.8776% | 3.8776% |
| `hsv` | 0.0012% | 0.0001% |
| `image` | 0.0054% | 0.0060% |
| `invert` | 0.0040% | 0.0000% |
| `magic` | 0.0007% | 0.0008% |
| `material_output_selection` | 0.0000% | 0.0000% |
| `mix_color` | 4.7084% | 1.1469% |
| `node_group_color` | 0.7836% | 0.7836% |
| `node_group_float` | 2.3850% | 2.3850% |
| `node_group_vector` | 1.0969% | 1.0969% |
| `noise` | 0.0019% | 0.0020% |
| `normal` | 0.0021% | 0.0021% |
| `object_info` | 0.0010% | 0.0000% |
| `scene_time` | 0.0039% | 0.0000% |
| `texture_coordinate_generated` | 0.0000% | 0.0000% |
| `texture_coordinate_uv` | 0.0000% | 0.0000% |
| `texture_coordinate_window` | 5.4912% | 5.4911% |
| `vector_math` | 6.5625% | 6.5625% |
| `voronoi_f1` | 0.0013% | 0.0013% |
| `wave_bands_sine` | 0.0124% | 0.0126% |
| `wave_rings_sine` | 0.0044% | 0.0046% |
| `wavelength` | 0.0001% | 0.0000% |
| `white_noise_1spp` | 14.3738% | 14.6783% |

## Other checks

- The standalone executable rendered the Blender 5.1 startup scene on the CPU and each GPU with an empty process `PATH`. Both GPUs produced identical PNGs at 256 × 144 with eight samples and denoising. The 3.6 startup file produced the same GPU PNG. A 2.93 startup file also rendered.
- A separate `GPU:ALL` run wrote a multilayer OpenEXR file.
- The [in-tree import tests](../src/blend/tests.rs) construct files directly in Rust, including one with two meshes, reused block addresses, a camera and linked shader sockets. The [shader tests](../tests/shaders.rs) check known ray classifications, volume integration, holdout alpha and image filtering, plus CPU and GPU agreement for selected materials.
