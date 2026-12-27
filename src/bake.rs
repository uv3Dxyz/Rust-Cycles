//! UV-space texture baking. Rasterization is shared between both backends.
use crate::{
    geometry::{Instance, Surface},
    math::Ray,
    sampling::Sampler,
    *,
};
use std::f32::consts::{PI, TAU};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakePass {
    Albedo,
    Normal,
    Emission,
    AmbientOcclusion,
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Texel {
    /// One-based triangle index, or one for a sphere. Zero marks empty space.
    pub face: u32,
    pub u: f32,
    pub v: f32,
}
impl Texel {
    fn surface(self, obj: &Instance) -> Surface<'_> {
        let local = if let Some(mesh) = &obj.geometry.mesh {
            mesh.tris[self.face as usize - 1].surface(self.u, self.v)
        } else {
            let (s, c) = ((self.u - 0.5) * TAU).sin_cos();
            let (y, r) = ((self.v - 0.5) * PI).sin_cos();
            Geometry::sphere(Vec3(c * r, y, s * r))
        };
        obj.to_world(local, 0.5)
    }
}
fn rasterize(obj: &Instance, s: &Settings) -> Result<Vec<Texel>, String> {
    let (w, h) = (s.width, s.height);
    let mut map = vec![Texel::default(); (w * h) as usize];
    let Some(mesh) = &obj.geometry.mesh else {
        for (i, t) in map.iter_mut().enumerate() {
            let i = i as u32;
            *t = Texel {
                face: 1,
                u: ((i % w) as f32 + 0.5) / w as f32,
                v: 1. - ((i / w) as f32 + 0.5) / h as f32,
            };
        }
        return Ok(map);
    };
    for (index, tri) in mesh.tris.iter().enumerate() {
        let [a, b, c] = tri
            .v
            .map(|v| Vec3(v.uv.0 * w as f32, (1. - v.uv.1) * h as f32, 0.));
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        let (e, f) = (b - a, c - a);
        let det = e.cross(f).2;
        if det.abs() < 1e-12 {
            continue;
        }
        for y in lo.1 as u32..(hi.1.ceil() as u32).min(h) {
            for x in lo.0 as u32..(hi.0.ceil() as u32).min(w) {
                let t = &mut map[(x + y * w) as usize];
                if t.face != 0 {
                    continue;
                }
                let p = Vec3(x as f32 + 0.5, y as f32 + 0.5, 0.) - a;
                let (u, v) = (p.cross(f).2 / det, e.cross(p).2 / det);
                if u >= -1e-6 && v >= -1e-6 && u + v <= 1.000001 {
                    *t = Texel {
                        face: index as u32 + 1,
                        u,
                        v,
                    };
                }
            }
        }
    }
    if map.iter().all(|t| t.face == 0) {
        return Err("no covered texels, check the object's UVs and image size".into());
    }
    Ok(map)
}

/// Bake a zero-based object index at shutter midpoint. The combined pass
/// contains the requested texture, including coverage in alpha. World normals
/// are encoded from -1..1 to 0..1. Save normals and AO with View::Linear.
pub fn bake(scene: &Scene, s: &Settings, object: usize, pass: BakePass) -> Result<Film, String> {
    s.validate()?;
    let obj = scene
        .objects
        .get(object)
        .ok_or("bake object index out of range")?;
    let texels = rasterize(obj, s)?;
    let indices = s.devices()?;
    if !indices.is_empty() {
        #[cfg(feature = "vulkan")]
        match crate::gpu::bake::run(scene, s, object, pass, &texels, &indices) {
            Err(e) if s.device == Device::Auto => eprintln!("GPU baking failed ({e}), using CPU"),
            result => return result,
        }
        #[cfg(not(feature = "vulkan"))]
        return Err("GPU requested in a CPU-only build".into());
    }
    let mut pixels = vec![Pixel::default(); texels.len()];
    crate::film::parallel_chunks(&mut pixels, s.threads, 512, |offset, chunk| {
        for (j, pixel) in chunk.iter_mut().enumerate() {
            let i = offset + j;
            let t = texels[i];
            if t.face == 0 {
                continue;
            }
            let h = t.surface(obj);
            let mat = scene.shader(object).evaluate(h, h.normal, 0);
            let mut samples = 1;
            let color = match pass {
                BakePass::Normal => (mat.n + ONE) * 0.5,
                BakePass::Albedo => mat.albedo,
                BakePass::Emission => mat.emission,
                BakePass::AmbientOcclusion => {
                    samples = s.samples;
                    let mut visible = 0;
                    for sample in 0..samples {
                        let wi =
                            Sampler::new(s.seed, i as u32, sample).scatter_cosine(mat.n, false);
                        let ray = Ray::spawn(h.p, h.geometric, wi, 0.5);
                        if !scene.occluded(ray, f32::INFINITY) {
                            visible += 1;
                        }
                    }
                    ONE * (visible as f32 / samples as f32)
                }
            };
            *pixel = Pixel {
                color,
                alpha: 1.,
                samples,
                ..Default::default()
            }
        }
    });
    Ok(Film {
        pixels,
        width: s.width,
        height: s.height,
    })
}
