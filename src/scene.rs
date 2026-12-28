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
    /// Isotropic point light with a finite emitting radius, in scene units.
    Sphere {
        position: Vec3,
        power: Vec3,
        radius: f32,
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
        // A constant sky is sampled efficiently by the BSDF continuation.
        // Keep explicit sampling for directional skies and volume scattering.
        let sample_sky = !env.uniform
            || self.world.has_medium()
            || self
                .objects
                .iter()
                .any(|o| self.shaders[o.shader].has_medium());
        let env_id = if sample_sky && env.cdf.total() > 0. {
            let id = emitters.len();
            emitters.push(Emitter::World);
            weights.push(env.cdf.total());
            Some(id)
        } else {
            None
        };
        for &light in &self.lights {
            let strength = match light {
                Light::Point { power, .. }
                | Light::Sphere { power, .. }
                | Light::Spot { power, .. } => power,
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
        let exposed_sky = self
            .world
            .constant_emission()
            .filter(|_| !self.world.has_medium())
            .and_then(|sky| exposed(&self.objects, &self.shaders, sky));
        let mut scene = Scene {
            exposed_sky,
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
    pub(crate) exposed_sky: Option<Exposure>,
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
pub(crate) struct Exposure {
    pub sky: Vec3,
    pub faces: Vec<Vec<bool>>,
}
#[cfg(feature = "vulkan")]
impl Exposure {
    // For a closed convex shell viewed from outside, the first intersection
    // must be a front face. Check that *all* such faces support the scene
    // before omitting the fallback path from the compute shader.
    pub fn covers_camera(&self, scene: &Scene) -> bool {
        let camera = &scene.camera;
        if camera.motion != ZERO
            || camera.aperture != 0.
            || !matches!(
                camera.projection,
                crate::Projection::Perspective | crate::Projection::Orthographic
            )
        {
            return false;
        }
        let eye = camera.transform.t;
        let axis = camera.transform.z.unit();
        let ortho = matches!(camera.projection, crate::Projection::Orthographic);
        if ortho && (axis.dot(camera.transform.x) != 0. || axis.dot(camera.transform.y) != 0.) {
            return false;
        }
        for (i, obj) in scene.objects.iter().enumerate() {
            if !obj.camera_visible {
                continue;
            }
            let Some(mesh) = &obj.geometry.mesh else {
                return false;
            };
            let mut edges = std::collections::HashSet::new();
            let mut outside = false;
            for (j, tri) in mesh.tris.iter().enumerate() {
                let p = tri.v.map(|v| v.position);
                let key = |v: Vec3| [v.0, v.1, v.2].map(f32::to_bits);
                for e in 0..3 {
                    if !edges.insert((key(p[e]), key(p[(e + 1) % 3]))) {
                        return false;
                    }
                }
                // Every local triangle is an outward supporting half-space.
                let plane = p[0].dot(tri.ng);
                if p.iter().any(|v| v.dot(tri.ng) != plane)
                    || mesh
                        .tris
                        .iter()
                        .any(|t| t.v.iter().any(|v| v.position.dot(tri.ng) > plane))
                {
                    return false;
                }
                let n = obj.inverse.transpose_vector(tri.ng).unit();
                let distance = (eye - obj.transform.point(p[0])).dot(n);
                let visible = if ortho { -axis.dot(n) } else { distance };
                if visible > 0. && !self.faces[i][j] {
                    return false;
                }
                outside |= distance > camera.near + 1e-4;
                if ortho
                    && p.iter()
                        .any(|&v| (obj.transform.point(v) - eye).dot(axis) <= camera.near + 1e-4)
                {
                    return false;
                }
            }
            if (!ortho && !outside) || edges.iter().any(|&(a, b)| !edges.contains(&(b, a))) {
                return false;
            }
        }
        true
    }
}
// A flat face whose plane supports the entire scene cannot be occluded in
// its outward hemisphere. Keep the general tracer for the reverse side,
// non-supporting faces, non-rigid scenes and larger triangle counts.
fn exposed(objects: &[Instance], shaders: &[Shader], sky: Vec3) -> Option<Exposure> {
    let mut faces = Vec::new();
    let mut ranges = Vec::new();
    for obj in objects {
        let mesh = obj.geometry.mesh.as_ref()?;
        if faces.len() + mesh.tris.len() > 1024
            || obj.motion != ZERO
            || !shaders[obj.shader].simple_dielectric()
        {
            return None;
        }
        let start = faces.len();
        for t in &mesh.tris {
            let p = t.v.map(|v| obj.transform.point(v.position));
            let n = obj.inverse.transpose_vector(t.ng);
            faces.push((p, n, t.v.iter().all(|v| v.normal == ZERO)));
        }
        ranges.push(start..faces.len());
    }
    let test = |(p, n, flat): &([Vec3; 3], Vec3, bool)| {
        let support = p[0].dot(*n);
        *flat
            && p.iter().all(|v| v.dot(*n) == support)
            && faces
                .iter()
                .all(|(points, _, _)| points.iter().all(|v| v.dot(*n) <= support))
    };
    let flags: Vec<Vec<bool>> = ranges
        .into_iter()
        .map(|r| faces[r].iter().map(test).collect())
        .collect();
    flags
        .iter()
        .flatten()
        .any(|&v| v)
        .then_some(Exposure { sky, faces: flags })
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
    pub face: usize,
    pub surface: Surface<'a>,
    pub distance: f32,
}
impl Hit<'_> {
    pub fn exclude(&self, scene: &Scene, ray: Ray) -> usize {
        if scene.objects[self.id].escapes(self.face, ray) {
            self.id
        } else {
            usize::MAX
        }
    }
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
        if let Some(color) = world.constant_emission() {
            // Both backends sample uniform directions directly. Keep just
            // their total selection weight, without building 8,192 equal bins.
            cdf.push(color.luminance() * 4. * PI);
            return Self { cdf, uniform: true };
        }
        for j in 0..H {
            for i in 0..W {
                let radiance = world.background(Self::direction(i as f32 + 0.5, j as f32 + 0.5), 1);
                cdf.push(radiance.luminance() * 4. * PI / (W * H) as f32);
            }
        }
        Self {
            cdf,
            uniform: false,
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
        if self.env_id.is_none() {
            0.
        } else if self.env.uniform {
            1. / (W * H) as f32
        } else {
            self.env.cdf.probability(i)
        }
    }
    pub fn object_count(&self) -> usize {
        self.objects.len()
    }
    pub(crate) fn occluded(&self, ray: Ray, end: f32) -> bool {
        self.occluded_except(ray, end, usize::MAX)
    }
    pub(crate) fn occluded_except(&self, ray: Ray, end: f32, skip: usize) -> bool {
        if self.objects.len() <= 4 {
            return self
                .objects
                .iter()
                .enumerate()
                .any(|(i, o)| i != skip && o.occludes(ray, end));
        }
        self.tree.any(ray, end, |i| {
            i != skip && self.objects[i].occludes(ray, end)
        })
    }
    pub(crate) fn intersect(&self, ray: Ray, end: f32, camera: bool) -> Option<Hit<'_>> {
        self.intersect_except(ray, end, camera, usize::MAX)
    }
    pub(crate) fn intersect_except(
        &self,
        ray: Ray,
        end: f32,
        camera: bool,
        skip: usize,
    ) -> Option<Hit<'_>> {
        let visit = |i: usize, end| {
            let obj = &self.objects[i];
            if i == skip || (camera && !obj.camera_visible) {
                return None;
            }
            obj.intersect(ray, end).map(|(t, h)| (t, (i, h)))
        };
        let (distance, (id, surface)) = if self.objects.len() <= 4 {
            let mut result = None;
            let mut best = end;
            for i in 0..self.objects.len() {
                if let Some(h) = visit(i, best) {
                    best = h.0;
                    result = Some(h);
                }
            }
            result
        } else {
            self.tree.closest(ray, end, visit)
        }?;
        Some(Hit {
            id,
            face: match surface {
                LocalHit::Triangle(i, ..) => i,
                LocalHit::Sphere(_) => usize::MAX,
            },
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
        let primary = depth == 0 && !self.transparent_shadows;
        // Consume the same dimension even with a single lamp, including
        // when later bounces use the stateful random stream.
        let pick = s.direct(primary, 0);
        let (index, prob) = if self.emitters.len() == 1 {
            (0, 1.)
        } else {
            let index = self.weights.pick(pick);
            (index, self.weights.probability(index))
        };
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
            Emitter::Analytic(Light::Sphere {
                position,
                power,
                radius,
            }) => {
                let delta = position - p;
                let d2 = delta.dot(delta);
                let r2 = radius * radius;
                // Sample the solid angle subtended by the lamp. Fold its PDF
                // into radiance since BSDF rays cannot hit analytic lights.
                let (wi, distance, scale) = if d2 > r2 {
                    let sin2 = r2 / d2;
                    let denom = 1. + (1. - sin2).sqrt();
                    let cos = 1. - s.direct(primary, 1) * sin2 / denom;
                    let wi = polar(cos, TAU * s.direct(primary, 2)).local_to_world(delta.unit());
                    let chord = (r2 - d2 * (1. - cos * cos)).max(0.).sqrt();
                    (wi, d2.sqrt() * cos - chord, 1. / (TAU * d2 * denom))
                } else {
                    let wi = polar(1. - 2. * s.direct(primary, 1), TAU * s.direct(primary, 2));
                    let proj = delta.dot(wi);
                    (wi, proj + (r2 - d2 + proj * proj).sqrt(), 1. / (PI * r2))
                };
                (wi, distance, power * scale, 1., true)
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_strength_does_not_create_lights() {
        let xml = r#"<cycles>
            <background color="1"/>
            <shader name="m"><principled_bsdf emission_color=".3 .5 1" emission_strength="0"/></shader>
            <mesh shader="m" P="-1 -1 3 -1 1 3 1 1 3" verts="0 1 2" nverts="3"/>
        </cycles>"#;
        let (s, _) = crate::parse_scene(xml, ".").unwrap();
        assert!(s.emitters.is_empty());
        assert!(s.exposed_sky.is_some());
        let (s, _) =
            crate::parse_scene(&xml.replace("strength=\"0\"", "strength=\"1\""), ".").unwrap();
        assert_eq!(s.emitters.len(), 1);
        assert!(s.exposed_sky.is_none());
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn sky_specialization_requires_a_closed_front_visible_shell() {
        let cube = r#"<cycles><background color="1"/>
            <shader name="m"><principled_bsdf base_color=".6"/></shader>
            <mesh shader="m" P="-1 -1 3 1 -1 3 1 1 3 -1 1 3 -1 -1 5 1 -1 5 1 1 5 -1 1 5"
              verts="0 3 2 1 4 5 6 7 0 1 5 4 1 2 6 5 2 3 7 6 3 0 4 7" nverts="4 4 4 4 4 4"/>
            </cycles>"#;
        let (mut scene, _) = crate::parse_scene(cube, ".").unwrap();
        let eligible = |s: &Scene| s.exposed_sky.as_ref().unwrap().covers_camera(s);
        assert!(eligible(&scene));
        scene.camera.near = 3.5;
        assert!(!eligible(&scene));
        scene.camera.near = 0.1;
        scene.camera.transform.t = Z * 4.;
        assert!(!eligible(&scene));
        scene.camera.transform.t = ZERO;
        scene.camera.aperture = 0.2;
        assert!(!eligible(&scene));
        let open = cube
            .replace("3 0 4 7\"", "\"")
            .replace("4 4 4 4 4 4", "4 4 4 4 4");
        assert!(!eligible(&crate::parse_scene(&open, ".").unwrap().0));
    }
    #[test]
    fn preintegrated_sky_requires_unobstructed_front_hemisphere() {
        let xml = r#"<cycles>
            <camera width="1" height="1" type="orthographic" ortho_scale="1"/>
            <background color="1"/>
            <shader name="m"><principled_bsdf base_color=".4 .6 .8" roughness=".53" ior="1.45"/></shader>
            <mesh shader="m" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4"/>
        </cycles>"#;
        let (mut scene, mut s) = crate::parse_scene(xml, ".").unwrap();
        assert_eq!(scene.exposed_sky.as_ref().unwrap().sky, ONE);
        s.samples = 1;
        let integrated = crate::render(&scene, &s).unwrap().pixels()[0].color;
        scene.exposed_sky = None;
        s.samples = 16384;
        let sampled = crate::render(&scene, &s).unwrap().pixels()[0].color;
        assert!(
            (integrated - sampled).length() < 0.01,
            "{integrated:?} {sampled:?}"
        );
        let occluded = xml.replace(
            "</cycles>",
            r#"<mesh shader="m" P="-1 -1 2 -1 1 2 1 1 2" verts="0 1 2" nverts="3"/></cycles>"#,
        );
        let masks = crate::parse_scene(&occluded, ".")
            .unwrap()
            .0
            .exposed_sky
            .unwrap()
            .faces;
        assert_eq!(masks[0], [false, false]);
        assert_eq!(masks[1], [true]);
    }
    #[test]
    fn sphere_light_sample_ends_on_surface() {
        let mut b = SceneBuilder::default();
        b.lights.push(Light::Sphere {
            position: ZERO,
            power: ONE,
            radius: 1.,
        });
        let scene = b.build();
        for p in [ZERO, X * 0.5, Z * 3.] {
            for i in 0..64 {
                let ls = scene.light(p, 0., 0, &mut Sampler::new(1, 1, i)).unwrap();
                assert!(((p + ls.wi * ls.distance).length() - 1.).abs() < 1e-5);
                assert!(ls.radiance.finite() && ls.radiance.peak() > 0.);
            }
        }
    }
}
