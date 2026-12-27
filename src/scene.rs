use crate::{bvh::Bvh, camera::Camera, geometry::*, math::*, sampling::*, shader::*};
use std::{
    f32::consts::{PI, TAU},
    sync::Arc,
};

#[derive(Clone, Copy, Debug)]
pub enum Light {
    Point {
        position: Vec3,
        power: Vec3,
    },
    Sun {
        direction: Vec3,
        irradiance: Vec3,
        angle: f32,
    },
    Spot {
        position: Vec3,
        direction: Vec3,
        power: Vec3,
        angle: f32,
        blend: f32,
    },
}

pub struct SceneBuilder {
    pub caustic_photons: u32,
    pub caustic_radius: f32,
    pub camera: Camera,
    pub world: Shader,
    pub lights: Vec<Light>,
    pub(crate) shaders: Vec<Shader>,
    pub(crate) objects: Vec<Instance>,
}
impl Default for SceneBuilder {
    fn default() -> Self {
        Self {
            caustic_photons: 0,
            caustic_radius: 0.065,
            camera: Camera::default(),
            world: Shader::emission(ZERO),
            lights: vec![],
            shaders: vec![Shader::diffuse(ONE * 0.8)],
            objects: vec![],
        }
    }
}
impl SceneBuilder {
    pub fn material(&mut self, shader: Shader) -> usize {
        let i = self.shaders.len();
        self.shaders.push(shader);
        i
    }
    pub fn instance(
        &mut self,
        geometry: Arc<Geometry>,
        transform: Transform,
        material: usize,
        motion: Vec3,
    ) -> Result<(), String> {
        if material >= self.shaders.len() {
            return Err("invalid material index".into());
        }
        if !motion.finite() {
            return Err("non-finite object motion".into());
        }
        let mut obj = Instance::new(geometry, transform, material)?;
        obj.motion = motion;
        self.objects.push(obj);
        Ok(())
    }
    pub fn build(self) -> Scene {
        let tree = Bvh::new(
            &self
                .objects
                .iter()
                .map(Instance::bounds)
                .collect::<Vec<_>>(),
        );
        let mut emitters = vec![];
        let mut weights = Distribution::default();
        let mut lookup = vec![None; self.objects.len()];
        let mut rng = Sampler::new(1, 0, 0);
        for (i, obj) in self.objects.iter().enumerate() {
            let mat = &self.shaders[obj.shader];
            if !mat.emissive() {
                continue;
            }
            let mut flux = 0.;
            for _ in 0..8 {
                let h = obj.sample(&mut rng, 0.);
                flux += mat.emitted(h, h.geometric, 0).luminance() / h.area_pdf;
            }
            lookup[i] = Some(emitters.len());
            weights.push((PI * flux / 8.).max(1e-6));
            emitters.push(Emitter::Shape(i));
        }
        let env = Environment::new(&self.world);
        let env_id = if env.cdf.total() > 0. {
            let id = emitters.len();
            emitters.push(Emitter::World);
            weights.push(env.cdf.total());
            Some(id)
        } else {
            None
        };
        for &light in &self.lights {
            let strength = match light {
                Light::Point { power, .. } | Light::Spot { power, .. } => power,
                Light::Sun { irradiance, .. } => irradiance * 4. * PI,
            };
            if strength.luminance() > 0. {
                emitters.push(Emitter::Analytic(light));
                weights.push(strength.luminance());
            }
        }
        let volumes = self
            .objects
            .iter()
            .enumerate()
            .filter_map(|(i, obj)| self.shaders[obj.shader].has_medium().then_some(i))
            .collect();
        let mut scene = Scene {
            transparent_shadows: self
                .objects
                .iter()
                .any(|o| self.shaders[o.shader].transparent_shadow()),
            photons: Default::default(),
            volumes,
            camera: self.camera,
            world: self.world,
            objects: self.objects,
            shaders: self.shaders,
            tree,
            emitters,
            lookup,
            weights,
            env,
            env_id,
        };
        scene.photons = crate::caustics::PhotonMap::build(
            &scene,
            &self.lights,
            self.caustic_photons,
            self.caustic_radius,
        );
        scene
    }
}

pub(crate) enum Emitter {
    Shape(usize),
    World,
    Analytic(Light),
}
pub struct Scene {
    pub(crate) transparent_shadows: bool,
    pub(crate) photons: crate::caustics::PhotonMap,
    pub(crate) volumes: Vec<usize>,
    pub camera: Camera,
    pub(crate) world: Shader,
    pub(crate) objects: Vec<Instance>,
    pub(crate) shaders: Vec<Shader>,
    pub(crate) tree: Bvh,
    pub(crate) emitters: Vec<Emitter>,
    pub(crate) lookup: Vec<Option<usize>>,
    pub(crate) weights: Distribution,
    env: Environment,
    env_id: Option<usize>,
}
pub(crate) struct LightSample {
    pub wi: Vec3,
    pub distance: f32,
    pub radiance: Vec3,
    pub pdf: f32,
    pub delta: bool,
}
pub(crate) struct Hit<'a> {
    pub id: usize,
    pub surface: Surface<'a>,
    pub distance: f32,
}
pub(crate) const W: usize = 128;
pub(crate) const H: usize = 64;
struct Environment {
    uniform: bool,
    cdf: Distribution,
}
impl Environment {
    // Equal solid-angle cells, uniform in azimuth and the cosine of inclination.
    fn direction(x: f32, y: f32) -> Vec3 {
        let v = polar(2. * y / H as f32 - 1., x * TAU / W as f32);
        Vec3(v.0, v.2, v.1)
    }
    fn new(world: &Shader) -> Self {
        let mut cdf = Distribution::default();
        let constant = world.constant_emission();
        if constant == Some(ZERO) {
            return Self { cdf, uniform: true };
        }
        for j in 0..H {
            for i in 0..W {
                let radiance = constant.unwrap_or_else(|| {
                    world.background(Self::direction(i as f32 + 0.5, j as f32 + 0.5), 1)
                });
                cdf.push(radiance.luminance() * 4. * PI / (W * H) as f32);
            }
        }
        Self {
            cdf,
            uniform: constant.is_some(),
        }
    }
    fn pdf(&self, d: Vec3) -> f32 {
        if self.uniform {
            return 1. / (4. * PI);
        }
        let x = ((d.2.atan2(d.0).rem_euclid(TAU) * W as f32 / TAU) as usize).min(W - 1);
        let y = (((d.1 + 1.) * 0.5 * H as f32) as usize).min(H - 1);
        self.cdf.probability(y * W + x) * (W * H) as f32 / (4. * PI)
    }
    fn sample(&self, s: &mut Sampler) -> Vec3 {
        let u = s.uniform();
        let i = if self.uniform {
            (u * (W * H) as f32) as usize
        } else {
            self.cdf.pick(u)
        };
        Self::direction((i % W) as f32 + s.uniform(), (i / W) as f32 + s.uniform())
    }
}
impl Scene {
    #[cfg(feature = "vulkan")]
    pub(crate) fn sky_probability(&self, i: usize) -> f32 {
        if self.env_id.is_some() {
            self.env.cdf.probability(i)
        } else {
            0.
        }
    }
    pub fn object_count(&self) -> usize {
        self.objects.len()
    }
    pub(crate) fn occluded(&self, ray: Ray, end: f32) -> bool {
        self.tree
            .any(ray, end, |i| self.objects[i].occludes(ray, end))
    }
    pub(crate) fn intersect(&self, ray: Ray, end: f32, camera: bool) -> Option<Hit<'_>> {
        let (distance, (id, surface)) = self.tree.closest(ray, end, |i, end| {
            let obj = &self.objects[i];
            if camera && !obj.camera_visible {
                return None;
            }
            obj.intersect(ray, end).map(|(t, h)| (t, (i, h)))
        })?;
        Some(Hit {
            id,
            surface: self.objects[id].surface(surface, ray.time),
            distance,
        })
    }
    pub(crate) fn shader(&self, id: usize) -> &Shader {
        &self.shaders[self.objects[id].shader]
    }
    pub(crate) fn world_pdf(&self, d: Vec3) -> f32 {
        self.env_id
            .map_or(0., |i| self.weights.probability(i) * self.env.pdf(d))
    }
    pub(crate) fn light_pdf(&self, h: &Hit, from: Vec3, d: Vec3) -> f32 {
        self.lookup[h.id].map_or(0., |i| {
            let v = h.surface.p - from;
            self.weights.probability(i) * h.surface.area_pdf * v.dot(v)
                / h.surface.geometric.dot(d).abs().max(1e-8)
        })
    }
    pub(crate) fn light(
        &self,
        p: Vec3,
        time: f32,
        depth: u32,
        s: &mut Sampler,
    ) -> Option<LightSample> {
        if self.emitters.is_empty() {
            return None;
        }
        let index = self.weights.pick(s.uniform());
        let prob = self.weights.probability(index);
        let (wi, distance, radiance, pdf, delta) = match self.emitters[index] {
            Emitter::World => {
                let d = self.env.sample(s);
                (
                    d,
                    f32::INFINITY,
                    self.world.background(d, depth + 1),
                    self.env.pdf(d),
                    false,
                )
            }
            Emitter::Shape(i) => {
                let obj = &self.objects[i];
                let h = obj.sample(s, time);
                let d = h.p - p;
                let wi = d.unit();
                let cosine = -wi.dot(h.geometric);
                if cosine == 0. || (obj.one_sided && cosine < 0.) {
                    return None;
                }
                let radiance = self.shader(i).emitted(h, -wi, depth + 1);
                (
                    wi,
                    d.length(),
                    radiance,
                    h.area_pdf * d.dot(d) / cosine.abs(),
                    false,
                )
            }
            Emitter::Analytic(Light::Sun {
                direction,
                irradiance,
                angle,
            }) => {
                let cos = 1. - s.uniform() * (1. - (angle * 0.5).cos());
                let d = polar(cos, TAU * s.uniform()).local_to_world(-direction.unit());
                (d, f32::INFINITY, irradiance, 1., true)
            }
            Emitter::Analytic(
                light @ (Light::Point { position, power }
                | Light::Spot {
                    position, power, ..
                }),
            ) => {
                let d = position - p;
                let wi = d.unit();
                let mut factor = 1.;
                if let Light::Spot {
                    angle,
                    blend,
                    direction,
                    ..
                } = light
                {
                    let outer = (angle * 0.5).cos();
                    let inner = (angle * 0.5 * (1. - blend)).cos();
                    let t = ((-wi.dot(direction.unit()) - outer) / (inner - outer).max(1e-6))
                        .clamp(0., 1.);
                    factor = t * t * (3. - 2. * t);
                }
                (
                    wi,
                    d.length(),
                    power * (factor / (4. * PI * d.dot(d))),
                    1.,
                    true,
                )
            }
        };
        (distance > 1e-5 && pdf > 0. && radiance.peak() > 0.).then_some(LightSample {
            wi,
            distance,
            radiance,
            pdf: prob * pdf,
            delta,
        })
    }
}
