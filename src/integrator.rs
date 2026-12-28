use crate::shader::RayInfo;
use crate::{Settings, bsdf::Closure, math::*, media::Media, sampling::*, scene::*};
use std::f32::consts::{PI, TAU};

#[derive(Default, Clone, Copy)]
pub(crate) struct Sample {
    pub direct: Vec3,
    pub indirect: Vec3,
    pub emission: Vec3,
    pub environment: Vec3,
    pub albedo: Vec3,
    pub normal: Vec3,
    pub depth: f32,
    pub alpha: f32,
    pub uv: Vec3,
    pub object: u32,
    pub material: u32,
}
impl Sample {
    pub fn color(&self) -> Vec3 {
        self.direct + self.indirect + self.emission + self.environment
    }
    fn add(&mut self, c: Vec3, depth: u32, hit: bool, settings: &Settings) {
        if !c.finite() {
            return;
        }
        let direct = depth == 0 || (hit && depth == 1);
        let limit = if direct {
            settings.clamp_direct
        } else {
            settings.clamp_indirect
        };
        let c = if limit > 0. && c.peak() > limit {
            c * (limit / c.peak())
        } else {
            c
        };
        if direct {
            self.direct += c;
        } else {
            self.indirect += c;
        }
    }
}

fn power_heuristic(a: f32, b: f32) -> f32 {
    if a == 0. {
        1.
    } else {
        1. / (1. + (b / a).powi(2))
    }
}
fn phase(g: f32, cos: f32) -> f32 {
    (1. - g * g) / (4. * PI * (1. + g * g - 2. * g * cos.clamp(-1., 1.)).powf(1.5))
}
fn scatter(g: f32, d: Vec3, s: &mut Sampler) -> Vec3 {
    let u = s.uniform();
    let cos = if g.abs() < 1e-3 {
        1. - 2. * u
    } else {
        (1. + g * g - ((1. - g * g) / (1. - g + 2. * g * u)).powi(2)) / (2. * g)
    };
    polar(cos.clamp(-1., 1.), TAU * s.uniform()).local_to_world(d)
}

fn visibility(
    scene: &Scene,
    mut ray: Ray,
    mut end: f32,
    mut media: Media,
    depth: u32,
    step: f32,
    skip: usize,
) -> Vec3 {
    if !scene.transparent_shadows {
        if end <= 0. {
            return ONE;
        }
        if scene.occluded_except(ray, end, skip) {
            return ZERO;
        }
        if scene.volumes.is_empty() && !scene.world.has_medium() {
            return ONE;
        }
        return media.march(scene, ray, end, step, None).0;
    }
    let mut tr = ONE;
    for _ in 0..64 {
        if end <= 0. {
            return tr;
        }
        let Some(hit) = scene.intersect(ray, end, false) else {
            return tr * media.march(scene, ray, end, step, None).0;
        };
        let h = hit.surface;
        if !scene.shader(hit.id).transparent_shadow() {
            return ZERO;
        }
        let material = scene.shader(hit.id).evaluate_path(
            h,
            -ray.d,
            depth,
            RayInfo {
                shadow: 1.,
                length: hit.distance,
                ..Default::default()
            },
        );
        tr *= media.march(scene, ray, hit.distance, step, None).0 * material.transparent;
        if tr.peak() < 1e-6 {
            return ZERO;
        }
        media.cross(scene, hit.id, h.geometric.dot(ray.d) < 0.);
        end -= hit.distance + 2e-5;
        ray.o = h.p + ray.d * 2e-5;
    }
    ZERO
}

enum Scatter<'a> {
    Surface(&'a Hit<'a>, &'a Closure),
    Volume(f32, bool),
}
struct Vertex<'a> {
    p: Vec3,
    ray: Ray,
    media: Media,
    depth: u32,
    event: Scatter<'a>,
}
impl Vertex<'_> {
    fn direct(&self, scene: &Scene, s: &mut Sampler, step: f32) -> Vec3 {
        let Some(light) = scene.light(self.p, self.ray.time, self.depth, s) else {
            return ZERO;
        };
        let d = light.wi;
        let mut media = self.media;
        let (f, pdf, n) = match self.event {
            Scatter::Surface(hit, bsdf) => {
                let ng = hit.surface.geometric;
                if !scene.volumes.is_empty() && ng.dot(d) * ng.dot(self.ray.d) > 0. {
                    media.cross(scene, hit.id, ng.dot(d) < 0.);
                }
                let (f, pdf) = bsdf.eval(-self.ray.d, d);
                (f, pdf, ng)
            }
            Scatter::Volume(g, continue_path) => {
                let pdf = phase(g, self.ray.d.dot(d));
                (ONE * pdf, if continue_path { pdf } else { 0. }, ZERO)
            }
        };
        if f.peak() <= 0. {
            return ZERO;
        }
        let mut ray = Ray::spawn(self.p, n, d, self.ray.time);
        let mut distance = light.distance;
        if distance.is_finite() {
            let target = self.p + d * distance;
            ray.d = (target - ray.o).unit();
            distance = (target - ray.o).length() * (1. - 2e-5) - 2e-5;
        }
        let skip = match self.event {
            Scatter::Surface(hit, _) if !scene.transparent_shadows => hit.exclude(scene, ray),
            _ => usize::MAX,
        };
        let tr = visibility(scene, ray, distance, media, self.depth, step, skip);
        let weight = if light.delta {
            1.
        } else {
            power_heuristic(light.pdf, pdf)
        };
        f * tr * light.radiance * (weight / light.pdf)
    }
}

pub(crate) fn trace(
    scene: &Scene,
    settings: &Settings,
    pixel: (u32, u32),
    mut ray: Ray,
    mut s: Sampler,
    mat: &mut Closure,
    primary: Option<&crate::primary::Primary>,
) -> Sample {
    let mut result = Sample::default();
    let mut throughput = ONE;
    let has_media = !scene.volumes.is_empty() || scene.world.has_medium();
    let mut media = if has_media {
        Media::at_camera(scene, ray)
    } else {
        Media::default()
    };
    let mut volume_bounces = 0;
    let (mut depth, mut transparent) = (0, 0);
    let mut path = RayInfo::<f32>::default();
    let mut previous_pdf = 0.;
    let mut previous_p = ray.o;
    let mut camera_distance = 0.;
    let mut skip = usize::MAX;
    loop {
        let end = if depth == 0 {
            scene.camera.far - camera_distance
        } else {
            f32::INFINITY
        };
        let hit = if depth == 0
            && transparent == 0
            && let Some(cache) = primary
        {
            cache.intersect(scene, pixel.0, pixel.1, ray, end)
        } else {
            scene.intersect_except(ray, end, depth == 0, skip)
        };
        skip = usize::MAX;
        let surface_distance = hit.as_ref().map_or(end, |h| h.distance);
        path.length = surface_distance.min(1e30);
        path.transparent_depth = transparent as f32;
        path.volume_depth = volume_bounces as f32;
        let collision = if has_media {
            let (tr, collision, emission) = media.march(
                scene,
                ray,
                surface_distance,
                settings.volume_step,
                Some(&mut s),
            );
            if depth == 0 {
                result.emission += throughput * emission;
            } else if emission != ZERO {
                result.add(throughput * emission, depth, true, settings);
            }
            throughput *= tr;
            collision
        } else {
            None
        };
        if let Some((free_path, medium)) = collision {
            if depth == settings.max_bounces {
                break;
            }
            let p = ray.at(free_path);
            throughput *= medium.albedo;
            let g = medium.anisotropy;
            if depth == 0 {
                result.alpha = 1.;
                result.depth = camera_distance + free_path;
                result.albedo = medium.albedo;
            }
            let v = Vertex {
                p,
                ray,
                media,
                depth,
                event: Scatter::Volume(g, volume_bounces < settings.volume_bounces),
            };
            result.add(
                throughput * v.direct(scene, &mut s, settings.volume_step),
                depth,
                false,
                settings,
            );
            if volume_bounces >= settings.volume_bounces {
                break;
            }
            volume_bounces += 1;
            path.volume = 1.;
            path.reflection = 0.;
            path.transmission = 0.;
            path.diffuse = 0.;
            path.glossy = 0.;
            path.singular = 0.;
            let d = scatter(g, ray.d, &mut s);
            previous_pdf = phase(g, ray.d.dot(d));
            previous_p = p;
            ray = Ray {
                o: p,
                d,
                time: ray.time,
                min: 0.,
            };
        } else if let Some(hit) = hit {
            let h = hit.surface;
            let front = h.geometric.dot(ray.d) < 0.;
            scene.shader(hit.id).shade_into(h, -ray.d, depth, path, mat);
            if front || !scene.objects[hit.id].one_sided {
                if depth == 0 {
                    result.emission += throughput * mat.emission;
                } else if mat.emission.peak() > 0. {
                    let w = power_heuristic(previous_pdf, scene.light_pdf(&hit, previous_p, ray.d));
                    result.add(throughput * mat.emission * w, depth, true, settings);
                }
            }
            if depth < settings.max_bounces && mat.continuous() {
                if depth + 1 < settings.max_bounces {
                    result.add(
                        throughput * scene.photons.gather(&hit, mat),
                        depth + 1,
                        false,
                        settings,
                    );
                }
                let v = Vertex {
                    p: h.p,
                    ray,
                    media,
                    depth,
                    event: Scatter::Surface(&hit, mat),
                };
                result.add(
                    throughput * v.direct(scene, &mut s, settings.volume_step),
                    depth,
                    false,
                    settings,
                );
            }
            let bounce = if depth == settings.max_bounces && mat.transparent == ZERO {
                // Emission and primary guides still contribute at the
                // limit. Only transparent events may continue past it.
                None
            } else if let Some(exposure) = &scene.exposed_sky
                && front
                && depth == 0
                && exposure.faces[hit.id][hit.face]
                && settings.max_bounces > 0
                && settings.clamp_direct <= 0.
            {
                result.direct += exposure.sky * mat.sky_response;
                None
            } else {
                mat.sample_path(-ray.d, &mut s, depth == 0 && !scene.transparent_shadows)
            };
            let pass = bounce.as_ref().is_some_and(|b| b.transparent);
            if depth == 0 {
                camera_distance += hit.distance;
                if !pass {
                    result.alpha = if settings.transparent {
                        (1. - mat.holdout).max(0.)
                    } else {
                        1.
                    };
                    result.depth = camera_distance;
                    result.normal = mat.n;
                    result.albedo = mat.albedo;
                    result.uv = h.uv;
                    result.object = hit.id as u32 + 1;
                    result.material = scene.objects[hit.id].shader as u32 + 1;
                }
            }
            let Some(b) = bounce else {
                break;
            };
            let transmitted = b.wi.dot(h.geometric) * ray.d.dot(h.geometric) > 0.;
            if !pass {
                path.volume = 0.;
                path.diffuse = f32::from(b.diffuse);
                path.glossy = f32::from(!b.diffuse);
                path.singular = f32::from(b.pdf == 0.);
                path.transmission = f32::from(transmitted);
                path.reflection = 1. - path.transmission;
                path.diffuse_depth += path.diffuse * path.reflection;
                path.glossy_depth += path.glossy * path.reflection;
                path.transmission_depth += path.transmission;
            }
            if transmitted && !scene.volumes.is_empty() {
                media.cross(scene, hit.id, front);
            }
            throughput *= b.weight;
            ray = Ray::spawn(h.p, h.geometric, b.wi, ray.time);
            skip = hit.exclude(scene, ray);
            if pass {
                transparent += 1;
                if transparent > settings.transparent_bounces {
                    break;
                }
                continue;
            }
            if depth == settings.max_bounces {
                break;
            }
            previous_pdf = b.pdf;
            previous_p = h.p;
        } else {
            let radiance = throughput * scene.world.background_path(ray.d, depth, path);
            if depth == 0 {
                if !settings.transparent {
                    result.environment = radiance;
                    result.alpha = 1.;
                }
            } else {
                let w = power_heuristic(previous_pdf, scene.world_pdf(ray.d));
                result.add(radiance * w, depth, true, settings);
            }
            break;
        }
        depth += 1;
        if !throughput.finite() || throughput.peak() <= 0. {
            break;
        }
        if depth >= settings.rr_start {
            let survival = throughput.peak().clamp(0.05, 0.95);
            if s.uniform() >= survival {
                break;
            }
            throughput = throughput / survival;
        }
    }
    result
}
