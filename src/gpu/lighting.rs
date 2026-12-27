use super::{ir::*, pack::*, sampling::*, trace};
use crate::{
    Scene, ZERO,
    shader::gpu::{Compiler, Inputs},
};
use std::f32::consts::{PI, TAU};

fn choose<'a>(table: E<'a>, len: u32, u: E<'a>) -> E<'a> {
    let k = u.k;
    if len == 1 {
        return k.u(0);
    }
    let (lo, hi) = (k.u(0).var(), k.u(len - 1).var());
    k.repeat(
        || lo.get().lt(hi.get()),
        || {
            let mid = (lo.get() + hi.get()) / k.u(2);
            let higher = (table + mid * k.u(2)).read(0).le(u);
            lo.set(higher.select(mid + k.u(1), lo.get()));
            hi.set(higher.select(hi.get(), mid));
        },
    );
    lo.get()
}

pub fn sky_pdf<'a>(scene: &Packed, d: E<'a>) -> E<'a> {
    let k = d.k;
    if scene.sky == 0 {
        return k.f(scene.sky_probability / (4. * PI));
    }
    let x = ((d.z().atan2(d.x()) / k.f(TAU)).frac() * k.f(SKY_W as f32))
        .uint()
        .min(k.u(SKY_W - 1));
    let y = ((d.y() + k.f(1.)).clamp(0., 2.) * k.f(SKY_H as f32 * 0.5))
        .uint()
        .min(k.u(SKY_H - 1));
    let entry = (k.u(scene.sky) + (y * k.u(SKY_W) + x) * k.u(2)).word(1);
    entry.read(0) * k.f(scene.sky_probability)
}

pub struct LightSample<'a> {
    pub d: E<'a>,
    pub distance: E<'a>,
    pub energy: E<'a>,
    pub pdf: E<'a>,
    pub delta: E<'a>,
}
pub fn light<'a>(
    scene: &Packed,
    p: E<'a>,
    time: E<'a>,
    rng: &Rng<'a>,
    source: &Scene,
    compiler: &mut Compiler,
    depth: E<'a>,
) -> LightSample<'a> {
    let k = p.k;
    let draw = |dim| {
        if source.transparent_shadows {
            rng.next()
        } else {
            rng.direct(scene.direct, depth, dim)
        }
    };
    let index = choose(k.u(scene.lights), scene.light_count, draw(0));
    let light = (k.u(scene.lights) + index * k.u(2)).word(1);
    let kind = light.word(0);
    let probability = light.read(1);
    let (position, axis, other, n, power, motion) = (
        light.vec(2),
        light.vec(5),
        light.vec(8),
        light.vec(11),
        light.vec(14),
        light.vec(17),
    );
    let (angle, blend, obj) = (light.read(20), light.read(21), light.word(22));
    let wi = k.v(ZERO).var();
    let distance = k.f(1e30).var();
    let energy = k.v(ZERO).var();
    let density = k.f(1.).var();
    use crate::{Light, scene::Emitter};
    if scene.sky_probability > 0. {
        k.when(kind.eq(k.u(0)), || {
            let table = k.u(scene.sky);
            let id = if scene.sky == 0 {
                (rng.next() * k.f((SKY_W * SKY_H) as f32)).uint()
            } else {
                choose(table, SKY_W * SKY_H, rng.next())
            };
            let u = id.modulo(k.u(SKY_W)).float() + rng.next();
            let v = (id / k.u(SKY_W)).float() + rng.next();
            let d = polar(
                v * k.f(2. / SKY_H as f32) - k.f(1.),
                u * k.f(TAU / SKY_W as f32),
            );
            wi.set(k.xyz(d.x(), d.z(), d.y()));
            energy.set(compiler.background(
                &source.world,
                wi.get(),
                depth + k.u(1),
                crate::shader::RayInfo::zero(k.f(0.)),
            ));
            density.set(if scene.sky == 0 {
                k.f(1. / (4. * PI))
            } else {
                (table + id * k.u(2)).word(1).read(0)
            });
        });
    }
    if source.emitters.iter().any(|e| {
        matches!(
            e,
            Emitter::Analytic(Light::Point { .. } | Light::Spot { .. })
        )
    }) {
        k.when(kind.eq(k.u(1)).or(kind.eq(k.u(2))), || {
            let delta = position - p;
            let d = delta.unit();
            let outer = (angle * k.f(0.5)).cos();
            let inner = (angle * k.f(0.5) * (k.f(1.) - blend)).cos();
            let t = ((-d.dot(n) - outer) / (inner - outer).max(k.f(1e-6))).clamp(0., 1.);
            let factor = kind
                .eq(k.u(1))
                .select(k.f(1.), t * t * (k.f(3.) - k.f(2.) * t));
            wi.set(d);
            distance.set(delta.length());
            energy.set(power * factor / (k.f(4. * PI) * delta.dot(delta).max(k.f(1e-12))));
        });
    }
    if source
        .emitters
        .iter()
        .any(|e| matches!(e, Emitter::Analytic(Light::Sphere { .. })))
    {
        k.when(kind.eq(k.u(6)), || {
            let delta = position - p;
            let d2 = delta.dot(delta);
            let r2 = angle.sq();
            let u = draw(1);
            let phi = draw(2) * k.f(TAU);
            k.branch(
                d2.gt(r2),
                || {
                    let sin2 = r2 / d2;
                    let denom = k.f(1.) + (k.f(1.) - sin2).sqrt();
                    let cos = k.f(1.) - u * sin2 / denom;
                    wi.set(rotate(polar(cos, phi), delta.unit()));
                    let chord = (r2 - d2 * (k.f(1.) - cos.sq())).max(k.f(0.)).sqrt();
                    distance.set(d2.sqrt() * cos - chord);
                    energy.set(power / (k.f(TAU) * d2 * denom));
                },
                || {
                    let dir = polar(k.f(1.) - k.f(2.) * u, phi);
                    let proj = delta.dot(dir);
                    wi.set(dir);
                    distance.set(proj + (r2 - d2 + proj.sq()).sqrt());
                    energy.set(power / (k.f(PI) * r2));
                },
            );
        });
    }
    if source
        .emitters
        .iter()
        .any(|e| matches!(e, Emitter::Analytic(Light::Sun { .. })))
    {
        k.when(kind.eq(k.u(3)), || {
            let cos = k.f(1.) - rng.next() * (k.f(1.) - (angle * k.f(0.5)).cos());
            wi.set(rotate(polar(cos, rng.next() * k.f(TAU)), -n));
            energy.set(power);
        });
    }
    if source
        .emitters
        .iter()
        .any(|e| matches!(e, Emitter::Shape(_)))
    {
        k.when(kind.eq(k.u(4)).or(kind.eq(k.u(5))), || {
            let pos = position + motion * time;
            let target = pos.var();
            let norm = n.var();
            let area = k.f(0.).var();
            let u = k.f(0.).var();
            let v = k.f(0.).var();
            k.branch(
                kind.eq(k.u(4)),
                || {
                    let r = rng.next().sqrt();
                    u.set(k.f(1.) - r);
                    v.set(r * rng.next());
                    target.set(pos + axis * u.get() + other * v.get());
                    area.set(axis.cross(other).length() * k.f(0.5));
                },
                || {
                    let v = polar(k.f(1.) - k.f(2.) * rng.next(), rng.next() * k.f(TAU));
                    target.set(pos + axis * v.x() + other * v.y() + n * v.z());
                    let g = trace::normal(obj, v);
                    norm.set(g.unit());
                    area.set(k.f(4. * PI) * axis.dot(other.cross(n)).abs() * g.length());
                },
            );
            let delta = target.get() - p;
            let d = delta.unit();
            let cosine = -d.dot(norm.get());
            wi.set(d);
            distance.set(delta.length());
            density.set(delta.dot(delta) / (area.get() * cosine.abs()).max(k.f(1e-20)));
            k.when(obj.word(18).eq(k.u(0)).or(cosine.gt(k.f(0.))), || {
                let hit = trace::Intersection {
                    t: k.f(0.),
                    obj,
                    tri: light.word(23),
                    u: u.get(),
                    v: v.get(),
                }
                .surface(trace::Ray {
                    p: target.get(),
                    d,
                    time,
                    min: k.f(0.),
                });
                let c = Inputs {
                    hit,
                    wo: -d,
                    depth: depth + k.u(1),
                    path: crate::shader::RayInfo::zero(k.f(0.)),
                };
                for (id, shader) in source
                    .shaders
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.emissive())
                {
                    k.when(obj.word(15).eq(k.u(id as u32)), || {
                        energy.set(compiler.emission(shader, c))
                    });
                }
            });
        });
    }
    LightSample {
        d: wi.get(),
        distance: distance.get(),
        energy: energy.get(),
        pdf: probability * density.get(),
        delta: kind.gt(k.u(0)).and(kind.lt(k.u(4))).or(kind.eq(k.u(6))),
    }
}
