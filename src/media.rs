use crate::{math::*, sampling::Sampler, scene::Scene, shader::Medium};

#[derive(Default, Clone, Copy)]
pub(crate) struct Media {
    stack: [usize; 16],
    len: usize,
}
impl Media {
    pub fn at_camera(scene: &Scene, ray: Ray) -> Self {
        let mut media = Self::default();
        if scene.volumes.is_empty() {
            return media;
        }
        // In nested shells, the next boundary to be crossed belongs to the
        // innermost medium. Keep the nearest exits at the top of the stack.
        let mut distances = [0.; 16];
        for &id in &scene.volumes {
            let Some((t, h)) = scene.objects[id].hit(ray, f32::INFINITY) else {
                continue;
            };
            if h.geometric.dot(ray.d) <= 0. {
                continue;
            }
            if media.len == media.stack.len() {
                if t >= distances[0] {
                    continue;
                }
                media.stack.copy_within(1.., 0);
                distances.copy_within(1.., 0);
                media.len -= 1;
            }
            let at = distances[..media.len].partition_point(|&d| d > t);
            media.stack.copy_within(at..media.len, at + 1);
            distances.copy_within(at..media.len, at + 1);
            distances[at] = t;
            media.stack[at] = id;
            media.len += 1;
        }
        media
    }
    // Sample one exponential optical depth per path segment. A shadow segment
    // instead accumulates the complete extinction along the same intervals.
    pub fn march(
        &self,
        scene: &Scene,
        ray: Ray,
        end: f32,
        step: f32,
        rng: Option<&mut Sampler>,
    ) -> (Vec3, Option<(f32, Medium)>, Vec3) {
        let object = self.len.checked_sub(1).map(|i| self.stack[i]);
        let shader = object.map_or(&scene.world, |i| scene.shader(i));
        if !shader.has_medium() {
            return (ONE, None, ZERO);
        }
        let count = if shader.heterogeneous() && end.is_finite() {
            ((end / step).ceil() as usize).clamp(1, 4096)
        } else {
            1
        };
        let shadow = rng.is_none();
        let mut tau = if shader.heterogeneous() || shader.medium.scattering > 0. {
            rng.map_or(f32::INFINITY, |s| -(1. - s.uniform()).ln())
        } else {
            f32::INFINITY
        };
        let ds = end / count as f32;
        let mut absorption = ZERO;
        let mut emission = ZERO;
        for i in 0..count {
            let m = if let Some(id) = object
                && shader.heterogeneous()
                && ds.is_finite()
            {
                let p = ray.at((i as f32 + 0.5) * ds);
                let obj = &scene.objects[id];
                let local = obj.local_point(p, ray.time);
                shader.medium_at(p, local, obj.geometry.generated(local))
            } else {
                shader.medium
            };
            if !shadow && m.emission.peak() > 0. {
                // Free-flight sampling already accounts for scattering. Integrate
                // only absorption through the portion before this collision.
                let travel = if m.scattering > 0. {
                    ds.min(tau / m.scattering)
                } else {
                    ds
                };
                let length = m.absorption.map(|s| {
                    if s > 0. {
                        -(-s * travel).exp_m1() / s
                    } else {
                        travel
                    }
                });
                emission += (-absorption).map(f32::exp) * m.emission * length;
            }
            if m.scattering > 0. && tau < m.scattering * ds {
                let d = tau / m.scattering;
                absorption += m.absorption * d;
                // A homogeneous world segment may have infinite extent.
                let t = if i == 0 { d } else { i as f32 * ds + d };
                return ((-absorption).map(f32::exp), Some((t, m)), emission);
            }
            if count == 1 {
                let m = if shadow {
                    m
                } else {
                    Medium {
                        scattering: 0.,
                        ..m
                    }
                };
                return (m.transmittance(end), None, emission);
            }
            tau -= m.scattering * ds;
            absorption += (if shadow {
                m.absorption + ONE * m.scattering
            } else {
                m.absorption
            }) * ds;
        }
        ((-absorption).map(f32::exp), None, emission)
    }
    pub fn cross(&mut self, scene: &Scene, id: usize, entering: bool) {
        if !scene.shader(id).has_medium() {
            return;
        }
        if entering {
            if self.len < self.stack.len() {
                self.stack[self.len] = id;
                self.len += 1;
            }
        } else if let Some(i) = self.stack[..self.len].iter().rposition(|&x| x == id) {
            self.stack.copy_within(i + 1..self.len, i);
            self.len -= 1;
        }
    }
}
