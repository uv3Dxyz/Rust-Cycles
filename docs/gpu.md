# GPU rendering

Use `cycles --list-devices` to see the adapters visible to the Vulkan loader. Run `cycles --device GPU:0 --samples 64 -o chess.png` to use the first adapter with the embedded scene.

| CLI selector | Rust device | Selection |
| --- | --- | --- |
| `AUTO` | `Device::Auto` | First GPU, falling back to CPU before the first successful preview if initialization or rendering fails |
| `CPU` | `Device::Cpu` | Multithreaded Rust CPU path tracer |
| `GPU` or `GPU:0` | `Device::Gpu(0)` | First GPU, with discrete devices sorted first |
| `GPU:1` | `Device::Gpu(1)` | Second GPU in the list |
| `GPU:ALL` | `Device::AllGpus` | All enumerated GPUs render disjoint tiles of the same image |

The CLI defaults to automatic selection. The library defaults to CPU. Explicit GPU selections propagate device errors. Adapter indices can change when drivers or hardware change. Multi-GPU rendering can take longer on small jobs or when devices have very different speeds. Each device builds its own pipeline and holds a copy of the scene. The first adapter handles denoising in multi-GPU mode.

## Requirements

The default build includes Vulkan support. The renderer dynamically loads the system Vulkan loader and requires a Vulkan 1.1 or later device with a compute queue and compatible coherent host-visible memory. Windows uses the system copy of `vulkan-1.dll`. The loader and driver are needed only for GPU operation. This project has been tested on x86-64 Windows with an NVIDIA GeForce RTX 4090 and integrated AMD Radeon Graphics. Other drivers and operating systems have not been verified.

The renderer uses [Vulkan ray queries](https://docs.vulkan.org/guide/latest/extensions/ray_tracing.html) for static triangle meshes when the device supports Vulkan 1.2, buffer device addresses and the required acceleration structure extensions. Each unique eligible mesh has a bottom-level acceleration structure, shared by its instances. The top-level structure contains transforms and camera visibility masks. The current hardware path takes up to 128 distinct meshes. Remaining meshes, moving instances and analytic spheres use the compute traversal on that same GPU. Some scenes contain only compute geometry.

Use `--compute-only` or set `settings.hardware_ray_tracing = false` to trace all geometry with the GPU compute BVH. This also helps isolate driver problems. To force a CPU run without loading Vulkan, use `--device CPU`.

## Startup and reuse

The CLI starts enumerating adapters while loading the scene for GPU and automatic device selection. Library callers can call `adapters()` during import to overlap the same work. The benchmark includes enumeration in the first render.

With `GPU:ALL`, devices initialize in pairs so that scene uploads, acceleration builds and pipeline compilation can overlap. Each adapter takes more tiles as it finishes work. When a discrete GPU is present, other adapters request smaller tiles to reduce the wait for the last tile. The adapter assigned to each pixel can vary between runs, so floating-point results can differ slightly.

Meshes totaling up to four triangles use compute traversal on all adapters. They fit in one BVH leaf and hardware ray queries missed isolated faces on some runs. Integrated GPUs also use compute for scenes with up to 128 objects and up to 32,768 triangles across instances. Above 8,388,608 requested camera samples, the integrated triangle limit falls to 1,024. The thresholds are heuristics. They trade the cost of building acceleration structures against slower traversal on subsequent images. Other eligible scenes use hardware ray queries unless disabled.

Hardware-only meshes skip the software BVH upload unless a volume boundary or another instance needs it. The generated kernel omits software scene traversal when hardware ray queries handle all objects.

The Rust shader compiler shares dielectric lighting across materials with matching surface parameters and shares fractal loops across compatible noise outputs. It can omit the general bounce code for closed, convex dielectric meshes when every potentially visible front face has a clear outward hemisphere under a uniform sky. An open mesh, a near plane that may clip a shell or a moving camera keeps the general fallback.

The Vulkan backend retains device enumeration and up to four idle logical devices per process. Each active renderer owns its queue and buffers. Reusing the same `Renderer` also retains its uploaded scene, acceleration structures and pipeline. Once renderers have been dropped, call `rust_cycles::clear_gpu_cache()` to release idle devices and refresh enumeration on the next use. The CLI does this before exit. Clearing the pool leaves active renderers and files on disk intact.

Compiled pipelines can be reused across launches. The disk cache is keyed by shader, device, pipeline cache UUID and driver version. It holds up to 128 entries with at most 4 MiB of driver data each. Missing, damaged or unwritable entries fall back to ordinary compilation. Windows uses `%LOCALAPPDATA%\RustCycles\vulkan-v1`. Other systems use `$XDG_CACHE_HOME/rust-cycles/vulkan-v1` or the corresponding directory under `~/.cache`.

- Set `RUST_CYCLES_CACHE_DIR` to an absolute, private directory to relocate the cache. An empty value disables disk caching. Use a directory writable only by trusted users because the driver consumes the cached binary data.
- Set `RUST_CYCLES_PROFILE=1` to log Vulkan initialization stages and pipeline cache input size to standard error.
- To benchmark first compilation, use a new empty cache directory. This leaves driver-managed caches untouched.

## Execution and memory

Rust code in [gpu/ir.rs](../src/gpu/ir.rs) generates SPIR-V compute kernels directly. It emits [ray query instructions](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_ray_query.html) when a hardware acceleration structure is available. The only driver-facing unsafe code is in [gpu/vulkan.rs](../src/gpu/vulkan.rs) and its ray tracing submodule. No external shader tools, shader source files or vendor SDKs are invoked.

- The CPU parses scenes, prepares geometry, displacement, sampling tables and optional point-light photons, rasterizes UV coverage for baking, and writes image files.
- The GPU generates paths, traces primary and shadow rays, evaluates materials, textures and volume boundaries, samples lights, gathers photons and accumulates the film. The GPU also supports baking and the edge-aware denoising filter.
- A single GPU keeps frames of up to 524,288 pixels resident across previews. Larger frames use tiles of 262,144 pixels. Multi-device tiles hold up to 32,768 pixels. A combined-only render stores RGBA, sample counts and variance in 24 bytes per pixel, up to 12 MiB for a resident frame. Full passes use 120 bytes per pixel, up to 60 MiB. The CPU keeps a full-sized film in either mode. For uncached GPU memory the renderer tries to allocate a second tile in CPU-cached memory for readback.
- The CLI selects combined-only storage for unfiltered combined output. Library callers can select it with `Renderer::combined`. Both this constructor and `Renderer::new` keep device buffers, pipelines and acceleration structures available for subsequent renders. Each render starts with a fresh film, including after an early stop. The seed can change between calls.
- Each render dispatch traces at most four additional samples per pixel. The renderer submits up to four dispatches together and inserts a memory barrier between them. When a tile needs a readback copy, the final submission includes that copy. Smaller `--batch` values produce more frequent previews and more transfers. Adaptive sampling can end a preview sequence early when all pixels have converged. The callback receives the sample budget for the batch, and each pixel records its actual sample count.
- Packed scene data must fit in the driver's storage buffer range and available memory. Geometry acceleration structures, textures, photon maps and UV coverage also consume memory. Each adapter needs enough space for its own allocations.
- CPU and GPU paths use different random draws and closure sampling strategies. The general GPU path chooses one weighted lobe for both light and BSDF sampling per surface event. For exposed, flat dielectrics under a constant sky, it can instead sum both lobes and use preintegrated sky lighting. Results may differ between adapters or runs with different tile assignments.

## Verification

Run the following on a GPU host after building the default configuration.

```sh
cargo test --locked --offline -- --ignored --nocapture
```

The tests check compute dispatch and readback, both tracing modes on compatible hardware, multi-adapter accumulation, adaptive stopping, baking, anisotropic shading, nested media and denoising across a tile boundary. For reproducible timing comparisons, use the same scene, resolution, sample count, batch size and denoising setting on each device. The CLI timer includes loading, pipeline setup and image output.
