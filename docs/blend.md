# Rendering Blender files

Open a trusted `.blend` directly. The renderer reads the stored scene in Rust and compiles supported materials for the selected CPU or Vulkan device. It runs without opening Blender, invoking a converter, running embedded Python, or invoking a separate shader compiler. GPU rendering requires a working Vulkan loader and driver.

```powershell
.\target\release\cycles.exe project.blend --list-scenes
.\target\release\cycles.exe project.blend --scene "Scene" --camera "Camera" --device GPU:0 --width 960 --height 540 -s 32 --denoise -o preview.png
.\target\release\cycles.exe project.blend --device GPU:ALL --pass all -s 128 -o layers.exr
```

Omit `--scene` to use the saved active scene, falling back to the first scene. Omit `--camera` to use its active camera. Camera selection uses the object name. The renderer looks for another camera if the scene has none and otherwise frames the available geometry. The CLI applies resolution overrides before computing camera framing. Preserve the saved aspect ratio for a matching composition.

![The Blender startup cube rendered from a compressed Blender 5.1 file on Vulkan](../previews/blend-cube.png)

## Rust API

```rust
use rust_cycles::{BlendOptions, Device, load_blend_with, render};

fn main() -> Result<(), String> {
    let options = BlendOptions {
        scene: Some("Scene"),
        width: Some(960),
        height: Some(540),
        ..Default::default()
    };
    let (scene, mut settings, report) = load_blend_with("project.blend", options)?;
    for warning in report.warnings {
        eprintln!("{warning}");
    }
    settings.device = Device::Gpu(0);
    settings.samples = 32;
    let film = render(&scene, &settings)?;
    println!("{} paths", film.total_samples());
    Ok(())
}
```

`blend_scenes(path)` returns stored scene names without compiling materials. `load_blend(path)` uses default options and returns the import report. `load(path)` detects the extension and writes Blender warnings to standard error. The report's version is numeric, for example 501 for Blender 5.1.

## What the importer reads

| Area | Support |
| --- | --- |
| File structure | Legacy 32-bit and 64-bit pointers, both byte orders, extended version 1 block headers, embedded SDNA, owner-local data pointers, raw data, gzip and multi-frame Zstandard |
| Objects | Collections and collection instances, saved transforms, mesh instances, parent transforms, render visibility and camera visibility |
| Meshes | Legacy vertex, loop and polygon records, CustomData and AttributeStorage mesh arrays, corner UVs, per-face materials, flat and smooth normals, concave polygons and fixed-level Simple or Catmull–Clark subdivision |
| Camera and lighting | Perspective, orthographic, equirectangular approximation, lens shift, thin-lens focus, point, sun, spot and rectangular area lights, world shaders |
| Settings | Resolution and percentage, exposure, film transparency, and selected Cycles properties such as samples, bounce limits and seed when stored |
| Shaders | Linked inputs, default socket values, reroutes, nested groups, material and world outputs, displacement, volume and surface closures, generated coordinates, object information, camera data and scene time |
| Textures | Packed and external images, approximate generated grids, active UVs, linear and sRGB decoding, nearest, bilinear and cubic sampling, repeat, extend, clip and mirror extension |

The parser uses each file's [structure DNA](https://developer.blender.org/docs/features/core/dna/). It treats stored addresses as lookup keys. The reader limits input and decompressed data to 2,000,000,000 bytes each. Additional memory is needed for unpacking, meshes, images, acceleration structures and the film. Use trusted assets. Image references may read external files, including absolute paths. Blender paths beginning with `//` resolve relative to the scene file.

## Shader behavior and limits

Both front ends share the [shader graph](../src/shader/graph.rs). Many scalar, color, vector and texture expressions use the [same Rust implementations](../src/shader/ops.rs) for CPU evaluation and GPU instruction generation. Other nodes have separate CPU and Vulkan implementations. See the [node list and parameters](scene-format.md) and [GPU guide](gpu.md). An explicitly selected GPU reports compilation or device errors. Automatic device selection can fall back to CPU.

- The reader uses saved values. Animation curves, drivers, constraints, linked libraries, Geometry Nodes, simulations and most modifiers need further evaluation support. The importer warns about skipped modifiers and uses the available mesh. Curves, text and volume data blocks in Blender files need additional geometry readers.
- The subdivision implementation interpolates corner UVs linearly. Creases, limit surfaces, custom split normals and exact UV smoothing rules are incomplete. Multiple material slots produce separate render objects. Generated coordinates use the local bounds of each rendered part.
- Light node trees, custom attributes, multiple UV sets, UDIM tiles, image sequences, shader scripts, OSL, some procedural modes and some node sockets remain unsupported. A connected unknown shader type normally causes an error with the node name. Some unhandled options retain defaults. Color curves use piecewise linear interpolation. Blackbody, wavelength, Toon, Sheen, Metallic, Principled, subsurface and hair shading are approximations.
- The renderer has its own sampling, color transforms and denoising. It does not evaluate Blender's compositor, view layers, OCIO configuration or full dependency graph. A successful import can differ visibly from Cycles.

## Verification

The tests generate original in-memory fixtures with embedded schemas, cross-endian records, mesh data, shared material links, compressed frames and malformed inputs. They require no Blender installation or downloaded test data.

```sh
cargo test --locked --offline
cargo test --locked --offline -- --include-ignored
cargo run --release --locked --offline --example verify_blend -- path/to/trusted/scenes 0
```

The second command includes hardware tests. The last command is a separate comparison utility for a directory of local Blender files. It renders 80 × 80 pixels at four samples per pixel on CPU and the specified Vulkan adapter. It reports the sum of per-pixel RGB difference lengths divided by the sum of CPU RGB lengths in linear space. A dark image, a small number of bright pixels, white noise and different stochastic sampling can all affect this metric. It is a backend comparison. Establishing Cycles parity requires separate reference images.

Manual checks used startup files with Blender 2.93, 3.6 and 5.1 headers and 35 [Blender render test scenes](https://projects.blender.org/blender/blender/src/branch/main/tests/files/render). The [verification report](blend-verification.md) lists errors and skipped modifiers. The original scenes are not bundled with the executable.
