# Rust Cycles

A standalone Rust path tracer for CPUs and Vulkan GPUs. This independent, partial reimplementation of Cycles includes a Rust library and a command-line renderer. It opens [Blender files directly](docs/blend.md) and reads a subset of the [standalone Cycles XML format](https://github.com/blender/cycles/blob/main/src/app/cycles_xml.cpp).

![Chess pieces on a polished checkerboard, rendered by Rust Cycles](previews/chess.png)

## Run

On Windows, run `target\release\cycles.exe` from the directory where you want the output. With no arguments the executable renders the embedded chess scene to `render.png`. The executable can be copied by itself. Custom scenes may reference additional data files.

```powershell
.\target\release\cycles.exe
.\target\release\cycles.exe --list-devices
.\target\release\cycles.exe project.blend --list-scenes
.\target\release\cycles.exe project.blend --device GPU:0 --width 960 --height 540 -s 32 --denoise -o preview.png
.\target\release\cycles.exe scenes\orbit.xml --device GPU:0 --denoise --view filmic -o orbit.png
.\target\release\cycles.exe scenes\orbit.xml --device GPU:ALL --bake ao --object 0 --width 512 --height 512 -o ao.png
.\target\release\cycles.exe scenes\room.xml -s 128 --denoise --view filmic -o room.png
.\target\release\cycles.exe scenes\chess.xml --pass all -o chess.exr
.\target\release\cycles.exe --help
```

The CLI defaults to `AUTO`. It prefers the first available discrete GPU, then an integrated GPU. It uses the CPU when Vulkan is unavailable or GPU startup fails. An explicit GPU request reports errors. See the [GPU guide](docs/gpu.md) for multi-device rendering, hardware ray queries and memory limits.

The renderer, codecs and shader compiler are Rust. The executable runs without Blender, a Cycles installation, a shader compiler, a GPU SDK or helper processes. The default build uses the Rust crates `ash` and `spirv` for Vulkan, `ruzstd` and `flate2` with its Rust backend for compressed Blender files, and `zune-jpeg` for JPEG images. GPU rendering requires a working system Vulkan loader and graphics driver. The CPU backend works without Vulkan. The Windows build uses static CRT linkage.

## Build and verify

Use a recent stable Rust toolchain with Cargo. The tested host was x86-64 Windows with Rust 1.100.1. On the MSVC target the project selects the linker bundled with Rust. Building from source still requires the target's standard SDK and runtime link libraries. Running the resulting executable requires neither the compiler nor the SDK.

The first default build needs access to the Rust crates in `Cargo.lock`. Once cached, add `--offline` to build without network access. For a CPU build with all input formats, run `cargo build --release --locked --no-default-features --features blend-compression,jpeg`. For a standard-library-only CPU build, use `--no-default-features` by itself. That build supports uncompressed Blender files and omits JPEG.

```sh
cargo build --release --locked
cargo test --locked --offline
cargo test --locked --offline --no-default-features
cargo test --locked --offline -- --ignored --nocapture
cargo clippy --all-targets --locked --offline -- -D warnings
cargo fmt --all -- --check
cargo tree --offline
```

The ignored tests require at least one real Vulkan GPU. The CLI accepts options before or after a scene path. The default output file is overwritten on subsequent runs. For a quick preview, use `--width 320 --height 200 -s 8`. For adaptive rendering, try `--adaptive 0.025 --samples 256`. Use `--threads 0` for automatic CPU parallelism. A fixed seed produces the same CPU samples across thread counts and progress intervals on a given build.

For noisy secondary lighting, `--denoise-indirect` filters indirect illumination on the CPU and keeps direct highlights, emission and shadows intact. It requires the full film, even for combined output. The library equivalent is `Film::denoise_indirect` after rendering with `Renderer::new`. The existing `--denoise` option filters the whole combined image. Neither filter changes the raw lighting passes.

The [quality and performance comparison](docs/quality-performance.md) reports matched-error timings, unfiltered CPU controls and independent cold GPU launches. See the [earlier timings](docs/cycles-comparison.md) for the previous fixed-sample comparison and the [Blender regression results](docs/blend-verification.md) for CPU and GPU consistency on 35 imported scenes. The [GPU guide](docs/gpu.md#startup-and-reuse) explains pipeline caching and startup profiling.

## Examples

[Orbit](scenes/orbit.xml) uses a scattering sphere, instanced Bézier strands and brushed brass. The renderer subdivides the rippled ground more finely near the camera. This image was rendered and denoised on an RTX 4090 at 256 samples per pixel.

![Green wax sphere inside two brass rings on a rippled surface](previews/orbit.png)

| [XML light transport scene](scenes/room.xml) | [Scene constructed in Rust](examples/glass.rs) |
| --- | --- |
| ![Area light and color bleeding](previews/room.png) | ![Glass absorption and caustics](previews/glass.png) |

Run `cargo run --offline --release --example glass` to write `glass.png`. The example builds geometry and materials directly through `SceneBuilder`. Alternatively, `load` reads a file and `parse_scene` accepts a string and a base directory. Both return a scene and editable render settings.

```rust
use rust_cycles::{load, render_progressive, Device, Pass, View};

fn main() -> Result<(), String> {
    let (scene, mut settings) = load("scenes/room.xml")?;
    settings.device = Device::Auto;
    settings.samples = 64;
    let film = render_progressive(&scene, &settings, 8, |preview, sample| {
        println!("{sample} samples, {} paths", preview.total_samples());
        true
    })?;
    film.save("room.exr", Pass::All, View::Linear, 0.0)
        .map_err(|error| error.to_string())
}
```

Library settings default to `Device::Cpu`. Return `false` from the callback to finish early with the current film. `Film::pixels()` gives top-to-bottom linear floating-point results. `Film::denoise_on(device)` filters the combined color while preserving the original lighting and guide passes.

For repeated renders of the same immutable scene, prepare `Renderer::new(&scene, &settings)?` once and call `renderer.render(seed)?` for each fresh film. Use `Renderer::combined` when you only need RGBA, sample counts and variance. This skips auxiliary passes and reduces GPU transfers. Use the full renderer for denoising and multilayer EXR.

## What works

- Direct import of saved Blender scenes, cameras, lights, mesh instances, subdivision, packed textures, shader groups and material assignments. See [Blender file support](docs/blend.md) for limitations.

- Multithreaded path tracing, next-event estimation, multiple importance sampling, environment sampling, Russian roulette, adaptive stopping, and optional point-light photon caustics.
- Vulkan compute, optional hardware ray queries, multi-GPU scheduling, progressive accumulation, and CPU or GPU denoising.
- Two-level bounding volume hierarchies with surface-area-based splits, shared instances, triangle meshes, analytic spheres, surfaces of revolution, OBJ geometry, and fixed-level linear or Catmull–Clark subdivision.
- Diffuse and translucent shading, glossy reflection, glass, refraction, transparent surfaces, emission, a subset of Principled BSDF, material mixing, procedural textures, image textures, normal mapping, and bump mapping.
- Homogeneous world volumes, textured bounded media, absorption, volume emission, anisotropic volume scattering, and transparent shadows.
- Tapered curves, anisotropic GGX and Beckmann reflection, approximate hair shading, subsurface random walks, adaptive displacement and UV baking.
- Perspective, orthographic, equirectangular and equidistant fisheye cameras, thin-lens depth of field, and linear translation blur.
- PNG, PPM, PFM and OpenEXR output, including multilayer EXR, plus Radiance HDR input. The image codecs and edge-aware denoiser are implemented in Rust.

See the [scene and output guide](docs/scene-format.md) for accepted elements, units, extensions, and limits.

## Compatibility and remaining work

Six of the [upstream example scenes](https://github.com/blender/cycles/tree/main/examples) were smoke-tested from their original XML and mesh includes. The surface cube, volume cube, monkey, sphere bump, world volume, and caustics scenes all produced images. No upstream files are needed to build, test, or use this project. These checks cover loading and rendering, not pixel parity.

The Blender reader works from saved data. Geometry Nodes, general modifier and animation evaluation, linked libraries, OSL, path guiding, light linking, OpenVDB, Cryptomatte and custom OCIO configurations remain unsupported. Node, socket, camera, bake and pass coverage is partial. Curves are tessellated, and the strand and subsurface materials approximate the corresponding Cycles models. Only Vulkan is implemented for GPUs. Sampling, materials, sky, caustics, filtering and denoising can produce visibly different results. Unsupported scene elements and connected node types generally report an error. Unrecognized attributes and some socket options may be ignored.

## Source layout

| Area | Modules |
| --- | --- |
| Blender files | `blend`, `blend/dna`, `blend/mesh`, `blend/nodes` |
| Scenes and assets | `xml`, `loader`, `loader/mesh`, `loader/curves`, `loader/displacement`, `texture` |
| Geometry and ray queries | `math`, `geometry`, `bvh`, `camera` |
| Shading | `shader`, `shader/graph`, `shader/ops`, `bsdf` |
| Light transport | `scene`, `integrator`, `media`, `sampling`, `caustics` |
| GPU | `gpu`, `gpu/ir`, `gpu/vulkan`, `gpu/kernel`, `gpu/tiles`, `shader/gpu` |
| Accumulation and files | `film`, `bake`, `output` |
| API and command line | `lib.rs`, `main.rs` |
