//! A standalone Rust CPU and Vulkan path tracer for Blender and Cycles XML scenes.
//!
//! ```
//! use rust_cycles::{parse_scene, render, Settings};
//! let xml = r#"<cycles>
//!     <camera position="0 0 -4" target="0 0 0" width="32" height="24"/>
//!     <background color="0.35 0.5 0.75"/>
//!     <sphere/>
//! </cycles>"#;
//! let (scene, mut settings) = parse_scene(xml, ".")?;
//! settings.samples = 4;
//! let image = render(&scene, &settings)?;
//! assert_eq!(image.pixels().len(), 32 * 24);
//! # Ok::<(), String>(())
//! ```
//!
//! To build geometry directly, start with [SceneBuilder]. To render in
//! increments and optionally cancel, use [render_progressive].

mod bake;
mod blend;
pub use blend::{BlendOptions, BlendReport, blend_scenes, load_blend, load_blend_with};
mod bsdf;
pub use bake::{BakePass, bake};
mod bvh;
mod camera;
mod caustics;
mod film;
mod geometry;
mod gpu;
pub use gpu::{Adapter, Device, adapters, clear_gpu_cache};
mod integrator;
mod loader;
mod math;
mod media;
mod output;
mod primary;
mod sampling;
mod scene;
mod shader;
mod texture;
mod xml;

pub use camera::{Camera, Projection};
pub use film::{Film, Pixel, Renderer, Settings, render, render_progressive};
pub use geometry::{Geometry, Vertex};
pub use loader::{load, parse_scene};
pub use math::{ONE, Transform, Vec3, X, Y, Z, ZERO};
pub use output::{Pass, View};
pub use scene::{Light, Scene, SceneBuilder};
pub use shader::{Medium, Shader};
pub use texture::Image;
