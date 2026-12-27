//! Optional photon density estimate for specular chains from point lights.
//! Such chains end on a delta light and cannot be found by a camera random walk.
use crate::{
    bsdf::Closure,
    math::*,
    media::Media,
    sampling::Sampler,
    scene::{Hit, Light, Scene},
};
use std::{collections::HashMap, f32::consts::PI};

#[derive(Clone, Copy)]
struct Photon {
    #[cfg(feature = "vulkan")]
    object: u32,
    p: Vec3,
    incoming: Vec3,
    power: Vec3,
}

type Cell = (usize, i32, i32, i32);
#[derive(Default)]
pub(crate) struct PhotonMap {
    radius: f32,
    cells: HashMap<Cell, Vec<usize>>,
    photons: Vec<Photon>,
}
impl PhotonMap {
    fn cell(&self, p: Vec3) -> [i32; 3] {
        let v = (p / (2. * self.radius)).map(f32::floor);
        [v.0 as i32, v.1 as i32, v.2 as i32]
    }
    fn store(&mut self, id: usize, photon: Photon) {
        let index = self.photons.len();
        self.photons.push(photon);
        // Insert into every overlapping grid cell, so gathering only needs one lookup.
        let lo = self.cell(photon.p - ONE * self.radius);
        let hi = self.cell(photon.p + ONE * self.radius);
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    self.cells.entry((id, x, y, z)).or_default().push(index);
                }
            }
        }
    }
    pub fn build(scene: &Scene, lights: &[Light], count: u32, radius: f32) -> Self {
        let mut map = Self {
            radius,
            ..Self::default()
        };
        if count == 0 || radius <= 0. {
            return map;
        }
        let restrict_casters = scene.objects.iter().any(|o| o.caustics_caster);
        let restrict_receivers = scene.objects.iter().any(|o| o.caustics_receiver);
        for (i, light) in lights.iter().enumerate() {
            let (Light::Point { position, power }
            | Light::Sphere {
                position, power, ..
            }) = *light
            else {
                continue;
            };
            for index in 0..count {
                let mut s = Sampler::new(503, i as u32, index);
                let mut ray = Ray {
                    o: position,
                    d: s.sphere(),
                    time: s.uniform(),
                    min: 1e-5,
                };
                let mut flux = power / count as f32;
                let mut specular = false;
                let mut media = Media::default();
                for depth in 0..12 {
                    let Some(hit) = scene.intersect(ray, f32::INFINITY, false) else {
                        break;
                    };
                    let obj = &scene.objects[hit.id];
                    flux *= media.march(scene, ray, hit.distance, 0.05, None).0;
                    let h = hit.surface;
                    let closure = scene.shader(hit.id).evaluate(h, -ray.d, depth);
                    if closure.continuous() {
                        if specular
                            && (!restrict_receivers || obj.caustics_receiver)
                            && closure.diffuse() != ZERO
                        {
                            map.store(
                                hit.id,
                                Photon {
                                    #[cfg(feature = "vulkan")]
                                    object: hit.id as u32,
                                    p: h.p,
                                    incoming: -ray.d,
                                    power: flux,
                                },
                            );
                        }
                        break;
                    }
                    let Some(b) = closure.sample(-ray.d, &mut s) else {
                        break;
                    };
                    if !b.transparent {
                        if restrict_casters && !obj.caustics_caster {
                            break;
                        }
                        specular = true;
                    }
                    flux *= b.weight;
                    if b.wi.dot(h.geometric) * ray.d.dot(h.geometric) > 0. {
                        media.cross(scene, hit.id, ray.d.dot(h.geometric) < 0.);
                    }
                    if !flux.finite() || flux.peak() <= 0. {
                        break;
                    }
                    ray = Ray::spawn(h.p, h.geometric, b.wi, ray.time);
                }
            }
        }
        map
    }
    #[cfg(feature = "vulkan")]
    pub(crate) fn pack(&self, data: &mut Vec<u32>) -> (u32, f32) {
        use crate::{
            bvh::{Bounds, Bvh},
            gpu::pack::vector,
        };
        if self.photons.is_empty() {
            return (0, 0.);
        }
        // Store each photon once. Its bounds cover every possible gather point.
        let r = ONE * self.radius;
        let mut boxes = Vec::with_capacity(self.photons.len());
        let mut records = Vec::with_capacity(self.photons.len());
        for photon in &self.photons {
            boxes.push(Bounds {
                lo: photon.p - r,
                hi: photon.p + r,
            });
            records.push(data.len() as u32);
            data.push(photon.object);
            for v in [photon.p, photon.incoming, photon.power] {
                vector(data, v);
            }
        }
        (Bvh::new(&boxes).pack(data, &records), self.radius)
    }
    pub fn gather(&self, hit: &Hit, mat: &Closure) -> Vec3 {
        if self.photons.is_empty() {
            return ZERO;
        }
        let p = hit.surface.p;
        let [x, y, z] = self.cell(p);
        let Some(cell) = self.cells.get(&(hit.id, x, y, z)) else {
            return ZERO;
        };
        let r2 = self.radius * self.radius;
        let mut sum = ZERO;
        for &idx in cell {
            let photon = self.photons[idx];
            let diff = p - photon.p;
            let d2 = diff.dot(diff);
            if d2 < r2 && photon.incoming.dot(mat.n) > 0. {
                sum += photon.power * (1. - d2 / r2);
            }
        }
        // Unit-integral quadratic disk filter followed by a Lambertian BRDF.
        mat.diffuse() * sum * (2. / (PI * PI * r2))
    }
}
