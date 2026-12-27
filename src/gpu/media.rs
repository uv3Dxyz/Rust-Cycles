use super::{
    ir::*,
    sampling::*,
    trace::{self, Ray},
};
use crate::{
    ONE, Scene, Settings, ZERO,
    shader::gpu::{Compiler, Inputs},
};
use std::f32::consts::{PI, TAU};
pub struct Transport<'s, 'a> {
    pub scene: &'s Scene,
    pub root: E<'a>,
    pub settings: &'s Settings,
}
pub struct Segment<'a> {
    pub emission: E<'a>,
    pub tr: E<'a>,
    pub collision: E<'a>,
    pub distance: E<'a>,
    pub color: E<'a>,
    pub g: E<'a>,
}
pub fn phase<'a>(g: E<'a>, cos: E<'a>) -> E<'a> {
    let k = g.k;
    let q = k.f(1.) + g * g - k.f(2.) * g * cos.clamp(-1., 1.);
    (k.f(1.) - g * g) / (k.f(4. * PI) * q * q.sqrt())
}
pub fn scatter<'a>(g: E<'a>, d: E<'a>, rng: &Rng<'a>) -> E<'a> {
    let k = g.k;
    let u = rng.next();
    let t = (k.f(1.) - g * g) / (k.f(1.) - g + k.f(2.) * g * u);
    let cos = g.abs().lt(k.f(0.001)).select(
        k.f(1.) - k.f(2.) * u,
        (k.f(1.) + g * g - t * t) / (k.f(2.) * g),
    );
    rotate(polar(cos.clamp(-1., 1.), rng.next() * k.f(TAU)), d)
}
// Specialize the number of GPU registers to the scene. The newest boundary
// is at the front. Removing a non-top object also handles overlapping shells.
pub struct Stack<'a> {
    k: &'a Kernel,
    entries: Vec<Var<'a>>,
}
impl<'a> Stack<'a> {
    pub fn camera(ray: Ray<'a>, scene: &Scene, addresses: u32) -> Self {
        let k = ray.p.k;
        let len = scene.volumes.len();
        let stack = Self {
            k,
            entries: (0..len.min(16)).map(|_| k.u(0).var()).collect(),
        };
        if len > 0 {
            // Ordered by exit distance, nearest first, just like Media::at_camera.
            let exits: Vec<_> = stack.entries.iter().map(|_| k.f(f32::MAX).var()).collect();
            let i = k.u(0).var();
            k.repeat(
                || i.get().lt(k.u(len as u32)),
                || {
                    let obj = (k.u(addresses) + i.get()).word(0);
                    let hit = trace::intersect_object(obj, ray);
                    k.when(hit.obj.gt(k.u(0)), || {
                        let h = hit.surface(ray);
                        k.when(h.front.not(), || {
                            let (mut candidate, mut distance) = (obj, hit.t);
                            for (&slot, &exit) in stack.entries.iter().zip(&exits) {
                                let (old, far) = (slot.get(), exit.get());
                                let nearer = distance.lt(far);
                                slot.set(nearer.select(candidate, old));
                                exit.set(nearer.select(distance, far));
                                candidate = nearer.select(old, candidate);
                                distance = nearer.select(far, distance);
                            }
                        });
                    });
                    i.add(k.u(1));
                },
            );
        }
        stack
    }
    pub fn fork(&self) -> Self {
        Self {
            k: self.k,
            entries: self.entries.iter().map(|v| v.get().var()).collect(),
        }
    }
    pub fn get(&self) -> E<'a> {
        self.entries
            .first()
            .map_or_else(|| self.k.u(0), |v| v.get())
    }
    pub fn cross(&self, obj: E<'a>, front: E<'a>) {
        let Some(last) = self.entries.last() else {
            return;
        };
        let k = self.k;
        k.when(obj.word(33).eq(k.u(1)), || {
            k.branch(
                front,
                || {
                    k.when(last.get().eq(k.u(0)), || {
                        for pair in self.entries.windows(2).rev() {
                            pair[1].set(pair[0].get());
                        }
                        self.entries[0].set(obj);
                    });
                },
                || {
                    let mut remove = k.u(1).eq(k.u(0));
                    for (i, v) in self.entries.iter().enumerate() {
                        remove = remove.or(v.get().eq(obj));
                        let next = self.entries.get(i + 1).map_or_else(|| k.u(0), |n| n.get());
                        v.set(remove.select(next, v.get()));
                    }
                },
            );
        });
    }
}
impl<'a> Transport<'_, 'a> {
    pub fn active(&self) -> bool {
        self.scene.world.has_medium() || !self.scene.volumes.is_empty()
    }
    pub fn march(
        &self,
        compiler: &mut Compiler,
        ray: Ray<'a>,
        end: E<'a>,
        obj: E<'a>,
        rng: Option<&Rng<'a>>,
    ) -> Segment<'a> {
        let k = obj.k;
        let zero = k.f(0.);
        let no = k.u(0).eq(k.u(1));
        if !self.active() {
            return Segment {
                emission: k.v(ZERO),
                tr: k.v(ONE),
                collision: no,
                distance: end,
                color: k.v(ZERO),
                g: zero,
            };
        }
        let tau = rng.map_or(k.f(1e35), |r| -(k.f(1.) - r.next()).ln()).var();
        let count = obj.word(34).eq(k.u(1)).select(
            (end / k.f(self.settings.volume_step) + k.f(0.99999))
                .clamp(1., 4096.)
                .uint(),
            k.u(1),
        );
        let ds = end / count.float();
        let count = if self.scene.world.has_medium() {
            count
        } else {
            obj.eq(k.u(0)).select(k.u(0), count)
        };
        let i = k.u(0).var();
        let absorption = k.v(ZERO).var();
        let emission = k.v(ZERO).var();
        let collided = no.var();
        let dist = end.var();
        let tint = k.v(ZERO).var();
        let asymmetry = zero.var();
        k.repeat(
            || i.get().lt(count).and(collided.get().not()),
            || {
                let p = ray.p + ray.d * ((i.get().float() + k.f(0.5)) * ds);
                let local = trace::transform(obj, p - obj.vec(12) * ray.time) + obj.vec(9);
                let (abs, scat, color, g, emit) = compiler.medium(self.scene, obj, p, local);
                if rng.is_some() {
                    let found = scat.gt(zero).and(tau.get().lt(scat * ds));
                    let travel = found.select(tau.get() / scat.max(k.f(1e-30)), ds);
                    k.when(emit.peak().gt(zero), || {
                        let dt = abs * travel;
                        let falloff = (-dt).exp();
                        let integral = |i| {
                            dt.at(i).lt(k.f(1e-4)).select(
                                travel,
                                (k.f(1.) - falloff.at(i)) / abs.at(i).max(k.f(1e-30)),
                            )
                        };
                        emission.add(
                            (-absorption.get()).exp()
                                * emit
                                * k.xyz(integral(0), integral(1), integral(2)),
                        );
                    });
                    absorption.add(abs * travel);
                    tau.set(tau.get() - scat * ds);
                    k.when(found, || {
                        collided.set(found);
                        dist.set(i.get().float() * ds + travel);
                        tint.set(color);
                        asymmetry.set(g);
                    });
                } else {
                    absorption.add((abs + scat) * ds);
                }
                i.add(k.u(1));
            },
        );
        Segment {
            emission: emission.get(),
            tr: (-absorption.get()).exp(),
            collision: collided.get(),
            distance: dist.get(),
            color: tint.get(),
            g: asymmetry.get(),
        }
    }
    pub fn visibility(
        &self,
        compiler: &mut Compiler,
        ray: Ray<'a>,
        end: E<'a>,
        medium: Stack<'a>,
        depth: E<'a>,
    ) -> E<'a> {
        let k = end.k;
        let no = k.u(0).eq(k.u(1));
        if !self.scene.transparent_shadows {
            let blocked = trace::occluded(self.root, ray, end);
            if !self.active() {
                return blocked.select(k.v(ZERO), k.v(ONE));
            }
            let tr = k.v(ZERO).var();
            k.when(blocked.not(), || {
                tr.set(self.march(compiler, ray, end, medium.get(), None).tr)
            });
            return tr.get();
        }
        let tr = k.v(ONE).var();
        let origin = ray.p.var();
        let limit = end.var();
        let i = k.u(0).var();
        k.repeat(
            || {
                limit
                    .get()
                    .gt(k.f(0.))
                    .and(tr.get().peak().gt(k.f(1e-6)))
                    .and(i.get().lt(k.u(64)))
            },
            || {
                let shadow = Ray {
                    p: origin.get(),
                    ..ray
                };
                let hit = trace::intersect(self.root, shadow, limit.get(), no);
                tr.set(tr.get() * self.march(compiler, shadow, hit.t, medium.get(), None).tr);
                limit.set(limit.get() - hit.t - k.f(2e-5));
                k.when(hit.obj.gt(k.u(0)), || {
                    let h = hit.surface(shadow);
                    let transmission = compiler.shadow(
                        &self.scene.shaders,
                        hit.obj.word(15),
                        Inputs {
                            hit: h,
                            wo: -ray.d,
                            depth,
                            path: crate::shader::RayInfo {
                                shadow: k.f(1.),
                                length: hit.t,
                                ..crate::shader::RayInfo::zero(k.f(0.))
                            },
                        },
                    );
                    tr.set(tr.get() * transmission);
                    medium.cross(hit.obj, h.front);
                    origin.set(h.p + ray.d * k.f(2e-5));
                });
                i.add(k.u(1));
            },
        );
        // Match CPU behavior if the transparent-shadow traversal budget
        // runs out before the light is reached.
        limit
            .get()
            .le(k.f(0.))
            .and(tr.get().peak().ge(k.f(1e-6)))
            .select(tr.get(), k.v(ZERO))
    }
}
