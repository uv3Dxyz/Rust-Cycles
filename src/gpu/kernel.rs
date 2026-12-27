use super::media;
use super::{
    ir::*,
    lighting,
    pack::Packed,
    sampling::Rng,
    trace::{self, Ray},
    vulkan,
};
use crate::{
    Film, ONE, Pixel, Scene, Settings, Vec3, ZERO,
    shader::gpu::{Compiler, Inputs},
};
use std::collections::HashMap;
const WORDS: u32 = 30;
fn mis<'a>(a: E<'a>, b: E<'a>) -> E<'a> {
    let k = a.k;
    a.eq(k.f(0.))
        .select(k.f(1.), k.f(1.) / (k.f(1.) + (b / a.max(k.f(1e-20))).sq()))
}
fn clamp(e: E, limit: f32) -> E {
    if limit > 0. {
        e * (e.k.f(limit) / e.peak().max(e.k.f(limit)))
    } else {
        e
    }
}

struct Sample<'a> {
    direct: Var<'a>,
    indirect: Var<'a>,
    emission: Var<'a>,
    environment: Var<'a>,
    normal: Var<'a>,
    albedo: Var<'a>,
    depth: Var<'a>,
    alpha: Var<'a>,
    uv: Var<'a>,
    object: Var<'a>,
    material: Var<'a>,
}
impl<'a> Sample<'a> {
    fn new(k: &'a Kernel) -> Self {
        let black = k.v(ZERO);
        Self {
            direct: black.var(),
            indirect: black.var(),
            emission: black.var(),
            environment: black.var(),
            uv: black.var(),
            object: k.u(0).var(),
            material: k.u(0).var(),
            normal: black.var(),
            albedo: black.var(),
            depth: k.f(0.).var(),
            alpha: k.f(0.).var(),
        }
    }
    fn add(&self, c: E<'a>, direct: E<'a>, settings: &Settings) {
        let k = c.k;
        k.branch(
            direct,
            || self.direct.add(clamp(c, settings.clamp_direct)),
            || self.indirect.add(clamp(c, settings.clamp_indirect)),
        );
    }
    fn accumulate(self, ptr: E<'a>, count: E<'a>) {
        let k = ptr.k;
        let f = k.f(1.) / (count + k.u(1)).float();
        let c =
            self.direct.get() + self.indirect.get() + self.emission.get() + self.environment.get();
        let old = ptr.out_vec(2);
        let mean = old.mix(c, f);
        let m2 = ptr.out_float(1) + (c - old).lum() * (c - mean).lum();
        ptr.store(0, count + k.u(1));
        ptr.store(1, m2);
        ptr.store(2, mean);
        for (off, v) in [
            (5, self.direct),
            (8, self.indirect),
            (11, self.emission),
            (14, self.environment),
            (17, self.normal),
            (20, self.albedo),
        ] {
            ptr.store(off, ptr.out_vec(off).mix(v.get(), f));
        }
        ptr.store(23, ptr.out_float(23).mix(self.depth.get(), f));
        ptr.store(24, ptr.out_float(24).mix(self.alpha.get(), f));
        ptr.store(25, ptr.out_vec(25).mix(self.uv.get(), f));
        k.when(count.eq(k.u(0)), || {
            ptr.store(28, self.object.get());
            ptr.store(29, self.material.get());
        });
    }
}

fn program(scene: &Scene, s: &Settings, packed: &mut Packed) -> Vec<u32> {
    let mut kernel = Kernel::new();
    kernel.ray_table = packed.rt.lookup;
    let k = &kernel;
    let pixel = k.index() + k.param(0);
    let sample_end = k.param(2);
    let mut image_data = std::mem::take(&mut packed.data);
    let volume_addresses = image_data.len() as u32;
    image_data.extend(scene.volumes.iter().map(|&id| packed.geometry[id].0));
    let mut compiler = Compiler {
        data: &mut image_data,
        images: HashMap::new(),
    };
    k.when(pixel.lt(k.param(1)), || {
        let ptr = k.index() * k.u(WORDS);
        let count = ptr.output(0).var();
        k.repeat(
            || {
                let n = count.get();
                let more = n.lt(sample_end);
                if s.adaptive_threshold <= 0. {
                    return more;
                }
                let error = (ptr.out_float(1).max(k.f(0.))
                    / (n.float() * (n.float() - k.f(1.))).max(k.f(1.)))
                .sqrt();
                let converged = n
                    .ge(k.u(s.adaptive_min_samples.max(4)))
                    .and(n.modulo(k.u(4)).eq(k.u(0)))
                    .and(error.le(k.f(s.adaptive_threshold) * (ptr.out_vec(2).lum() + k.f(0.01))));
                more.and(converged.not())
            },
            || {
                let sample = Sample::new(k);
                let (rng, ray, valid) = Rng::camera(&scene.camera, s, pixel, count.get());
                let (p, d, min, time) = (ray.p.var(), ray.d.var(), ray.min.var(), ray.time);
                let active = valid.var();
                let root = k.u(packed.root);
                let depth = k.u(0).var();
                let pass = k.u(0).var();
                let beta = k.v(ONE).var();
                let previous_pdf = k.f(0.).var();
                let previous_origin = ray.p.var();
                let camera_distance = k.f(0.).var();
                let transport = media::Transport {
                    scene,
                    root,
                    settings: s,
                };
                let medium = media::Stack::camera(ray, scene, volume_addresses);
                let volume_depth = k.u(0).var();
                let diffuse_depth = k.f(0.).var();
                let glossy_depth = k.f(0.).var();
                let transmission_depth = k.f(0.).var();
                let diffuse = k.f(0.).var();
                let transmitted = k.f(0.).var();
                let singular = k.f(0.).var();
                let volume = k.f(0.).var();
                let roulette = || {
                    k.when(depth.get().ge(k.u(s.rr_start)), || {
                        let survival = beta.get().peak().clamp(0.05, 0.95);
                        active.set(active.get().and(rng.next().lt(survival)));
                        beta.set(beta.get() / survival);
                    });
                };
                k.repeat(
                    || {
                        active
                            .get()
                            .and(depth.get().le(k.u(s.max_bounces)))
                            .and(pass.get().le(k.u(s.transparent_bounces)))
                    },
                    || {
                        let ray = Ray {
                            p: p.get(),
                            d: d.get(),
                            min: min.get(),
                            time,
                        };
                        let primary = depth.get().eq(k.u(0));
                        let limit = primary.select(
                            k.f(scene.camera.far.min(1e30)) - camera_distance.get(),
                            k.f(1e30),
                        );
                        let isect = trace::intersect(root, ray, limit, primary);
                        let obj = isect.obj;
                        let surface = primary.select(k.f(0.), k.f(1.)) - volume.get();
                        let path = crate::shader::RayInfo {
                            shadow: k.f(0.),
                            volume: volume.get(),
                            diffuse: diffuse.get(),
                            glossy: surface - diffuse.get(),
                            singular: singular.get(),
                            reflection: surface - transmitted.get(),
                            transmission: transmitted.get(),
                            diffuse_depth: diffuse_depth.get(),
                            glossy_depth: glossy_depth.get(),
                            transmission_depth: transmission_depth.get(),
                            transparent_depth: pass.get().float(),
                            volume_depth: volume_depth.get().float(),
                            length: isect.t,
                        };
                        let segment =
                            transport.march(&mut compiler, ray, isect.t, medium.get(), Some(&rng));
                        if transport.active() {
                            let emitted = beta.get() * segment.emission;
                            k.branch(
                                primary,
                                || sample.emission.add(emitted),
                                || sample.add(emitted, depth.get().eq(k.u(1)), s),
                            );
                        }
                        beta.set(beta.get() * segment.tr);
                        if transport.active() {
                            let can_scatter = depth.get().lt(k.u(s.max_bounces));
                            active.set(active.get().and(segment.collision.not().or(can_scatter)));
                            k.when(segment.collision.and(can_scatter), || {
                                let event = ray.p + ray.d * segment.distance;
                                let g = segment.g;
                                beta.set(beta.get() * segment.color);
                                k.when(primary, || {
                                    sample.alpha.set(k.f(1.));
                                    sample.depth.set(camera_distance.get() + segment.distance);
                                    sample.albedo.set(segment.color);
                                });
                                let more = volume_depth.get().lt(k.u(s.volume_bounces));
                                if packed.light_count != 0 {
                                    let l = lighting::light(
                                        packed,
                                        event,
                                        time,
                                        &rng,
                                        scene,
                                        &mut compiler,
                                        depth.get(),
                                    );
                                    let phase = media::phase(g, ray.d.dot(l.d));
                                    let weight =
                                        l.delta.or(more.not()).select(k.f(1.), mis(l.pdf, phase));
                                    let shadow = Ray {
                                        p: event,
                                        d: l.d,
                                        time,
                                        min: k.f(0.),
                                    };
                                    let tr = transport.visibility(
                                        &mut compiler,
                                        shadow,
                                        l.distance * k.f(1. - 2e-5),
                                        medium.fork(),
                                        depth.get(),
                                    );
                                    sample.add(
                                        beta.get()
                                            * tr
                                            * l.energy
                                            * (weight * phase / l.pdf.max(k.f(1e-20))),
                                        primary,
                                        s,
                                    );
                                }
                                let out = media::scatter(g, ray.d, &rng);
                                previous_pdf.set(media::phase(g, ray.d.dot(out)));
                                previous_origin.set(event);
                                p.set(event);
                                d.set(out);
                                min.set(k.f(0.));
                                depth.add(k.u(1));
                                volume_depth.add(k.u(1));
                                volume.set(k.f(1.));
                                singular.set(k.f(0.));
                                diffuse.set(k.f(0.));
                                transmitted.set(k.f(0.));
                                active.set(more.and(beta.get().peak().gt(k.f(0.))));
                                roulette();
                            });
                        }
                        k.when(segment.collision.not(), || {
                            k.when(obj.eq(k.u(0)), || {
                                let radiance =
                                    compiler.background(&scene.world, ray.d, depth.get(), path);
                                let pdf = lighting::sky_pdf(packed, ray.d);
                                k.branch(
                                    primary,
                                    || {
                                        if !s.transparent {
                                            sample.environment.set(beta.get() * radiance);
                                            sample.alpha.set(k.f(1.));
                                        }
                                    },
                                    || {
                                        sample.add(
                                            beta.get() * radiance * mis(previous_pdf.get(), pdf),
                                            depth.get().eq(k.u(1)),
                                            s,
                                        )
                                    },
                                );
                                active.set(k.u(0).eq(k.u(1)));
                            });
                            k.when(obj.gt(k.u(0)), || {
                                let h = isect.surface(ray);
                                let wo = -ray.d;
                                let ctx = Inputs {
                                    hit: h,
                                    wo,
                                    depth: depth.get(),
                                    path,
                                };
                                let mat =
                                    compiler.shade(&scene.shaders, obj.word(15), ctx, rng.next());
                                if packed.photons.0 != 0 {
                                    k.when(
                                        mat.kind
                                            .eq(k.u(super::bsdf::DIFFUSE))
                                            .and((depth.get() + k.u(1)).lt(k.u(s.max_bounces))),
                                        || {
                                            let energy =
                                                trace::gather(packed.photons, obj, h.p, mat.n);
                                            sample.add(
                                                beta.get() * mat.color * energy,
                                                k.u(0).eq(k.u(1)),
                                                s,
                                            );
                                        },
                                    );
                                }
                                k.when(h.front.or(obj.word(18).eq(k.u(0))), || {
                                    let emission = beta.get() * mat.emission;
                                    k.branch(
                                        primary,
                                        || sample.emission.add(emission),
                                        || {
                                            let delta = h.p - previous_origin.get();
                                            let pdf = h.pdf_area * delta.dot(delta)
                                                / h.ng.dot(ray.d).abs().max(k.f(1e-8));
                                            sample.add(
                                                emission * mis(previous_pdf.get(), pdf),
                                                depth.get().eq(k.u(1)),
                                                s,
                                            );
                                        },
                                    );
                                });
                                if packed.light_count != 0 {
                                    k.when(
                                        mat.continuous()
                                            .and(depth.get().lt(k.u(s.max_bounces)))
                                            .and(mat.color.peak().gt(k.f(0.))),
                                        || {
                                            let l = lighting::light(
                                                packed,
                                                h.p,
                                                time,
                                                &rng,
                                                scene,
                                                &mut compiler,
                                                depth.get(),
                                            );
                                            let (value, pdf) = mat.eval(wo, l.d);
                                            k.when(
                                                value
                                                    .peak()
                                                    .gt(k.f(0.))
                                                    .and(l.energy.peak().gt(k.f(0.)))
                                                    .and(l.pdf.gt(k.f(0.))),
                                                || {
                                                    let origin = trace::offset(h.p, h.ng, l.d);
                                                    let finite = l.distance.lt(k.f(1e29));
                                                    let delta = h.p - origin
                                                        + l.d * finite.select(l.distance, k.f(1.));
                                                    let distance = finite.select(
                                                        delta.length() * k.f(1. - 2e-5) - k.f(2e-5),
                                                        l.distance,
                                                    );
                                                    let shadow = Ray {
                                                        p: origin,
                                                        d: finite.select(delta.unit(), l.d),
                                                        min: k.f(0.),
                                                        time,
                                                    };
                                                    let through = (l.d.dot(h.ng) * ray.d.dot(h.ng))
                                                        .gt(k.f(0.));
                                                    let shadow_medium = medium.fork();
                                                    k.when(through, || {
                                                        shadow_medium.cross(obj, h.front)
                                                    });
                                                    let tr = transport.visibility(
                                                        &mut compiler,
                                                        shadow,
                                                        distance,
                                                        shadow_medium,
                                                        depth.get(),
                                                    );
                                                    k.when(tr.peak().gt(k.f(0.)), || {
                                                        let weight = l
                                                            .delta
                                                            .select(k.f(1.), mis(l.pdf, pdf))
                                                            / l.pdf;
                                                        sample.add(
                                                            beta.get()
                                                                * value
                                                                * l.energy
                                                                * tr
                                                                * weight,
                                                            primary,
                                                            s,
                                                        );
                                                    });
                                                },
                                            );
                                        },
                                    );
                                }
                                let bounce = mat.sample(wo, &rng);
                                k.when(primary, || {
                                    camera_distance.add(isect.t);
                                    k.when(mat.pass().not(), || {
                                        sample.alpha.set(if s.transparent {
                                            (k.f(1.) - mat.holdout).max(k.f(0.))
                                        } else {
                                            k.f(1.)
                                        });
                                        sample.depth.set(camera_distance.get());
                                        sample.albedo.set(mat.albedo);
                                        sample.normal.set(mat.n);
                                        sample.uv.set(h.uv);
                                        sample.object.set(obj.word(20) + k.u(1));
                                        sample.material.set(obj.word(15) + k.u(1));
                                    });
                                });
                                k.when((bounce.d.dot(h.ng) * ray.d.dot(h.ng)).gt(k.f(0.)), || {
                                    medium.cross(obj, h.front);
                                });
                                beta.set(beta.get() * bounce.weight);
                                p.set(trace::offset(h.p, h.ng, bounce.d));
                                d.set(bounce.d);
                                min.set(k.f(0.));
                                active.set(
                                    beta.get()
                                        .peak()
                                        .gt(k.f(0.))
                                        .and(beta.get().peak().lt(k.f(1e29))),
                                );
                                k.branch(
                                    mat.pass(),
                                    || pass.add(k.u(1)),
                                    || {
                                        fn flag(x: E) -> E {
                                            x.select(x.k.f(1.), x.k.f(0.))
                                        }
                                        let trans =
                                            (bounce.d.dot(h.ng) * ray.d.dot(h.ng)).gt(k.f(0.));
                                        diffuse.set(flag(mat.diffuse()));
                                        singular.set(flag(bounce.pdf.eq(k.f(0.))));
                                        volume.set(k.f(0.));
                                        transmitted.set(flag(trans));
                                        diffuse_depth.add(flag(trans.not().and(mat.diffuse())));
                                        glossy_depth
                                            .add(flag(trans.not().and(mat.diffuse().not())));
                                        transmission_depth.add(flag(trans));
                                        previous_pdf.set(bounce.pdf);
                                        previous_origin.set(h.p);
                                        depth.add(k.u(1));
                                        roulette();
                                    },
                                );
                            });
                        });
                    },
                );
                sample.accumulate(ptr, count.get());
                count.add(k.u(1));
            },
        );
    });
    packed.data = image_data;
    kernel.finish()
}

// Preserve running means and the variance estimator when a progressive
// tile resumes on another adapter. The device ABI uses words, never Rust layout.
fn encode(p: &Pixel, r: &mut [u32; WORDS as usize]) {
    r[0] = p.samples;
    r[1] = p.m2.to_bits();
    for (i, v) in [
        (2, p.color),
        (5, p.direct),
        (8, p.indirect),
        (11, p.emission),
        (14, p.environment),
        (17, p.normal),
        (20, p.albedo),
        (25, p.uv),
    ] {
        r[i..i + 3].copy_from_slice(&[v.0, v.1, v.2].map(f32::to_bits));
    }
    r[23] = p.depth.to_bits();
    r[24] = p.alpha.to_bits();
    r[28] = p.object;
    r[29] = p.material;
}
fn decode(record: &[u32; WORDS as usize]) -> Pixel {
    let f = |i: usize| f32::from_bits(record[i]);
    let v = |i: usize| Vec3(f(i), f(i + 1), f(i + 2));
    Pixel {
        samples: record[0],
        m2: f(1),
        color: v(2),
        direct: v(5),
        indirect: v(8),
        emission: v(11),
        environment: v(14),
        normal: v(17),
        albedo: v(20),
        depth: f(23),
        alpha: f(24),
        uv: v(25),
        object: record[28],
        material: record[29],
    }
}

pub(crate) fn render(
    scene: &Scene,
    s: &Settings,
    indices: &[usize],
    batch: u32,
    mut progress: impl FnMut(&Film, u32) -> bool,
) -> Result<Film, String> {
    let devices = vulkan::Devices::open()?;
    let count = (s.width * s.height) as usize;
    let mut pool = super::tiles::Pool::new(count, WORDS as usize, indices, |index, words| {
        let adapter = devices.get(index)?;
        let mut packed = Packed::new(scene, s.hardware_ray_tracing && adapter.ray_query())?;
        let code = program(scene, s, &mut packed);
        adapter.session(&code, &packed.data, words, &packed.rt)
    })?;
    let mut film = Film {
        width: s.width,
        height: s.height,
        pixels: vec![Pixel::default(); count],
    };
    let resident = pool.resident(count);
    let mut end = 0;
    while end < s.samples {
        let target = end.saturating_add(batch).min(s.samples);
        pool.tiles(&mut film.pixels, |worker, start, pixels| {
            let len = pixels.len() * WORDS as usize;
            if end > 0 && s.adaptive_threshold > 0. && pixels.iter().all(|p| p.samples < end) {
                // Counts below the previous target were stopped by the kernel.
                return Ok(());
            }
            if !resident && !worker.fresh {
                worker.session.write_film(|words| {
                    if end == 0 {
                        words[..len].fill(0);
                    } else {
                        for (p, r) in pixels
                            .iter()
                            .zip(words[..len].as_chunks_mut::<{ WORDS as usize }>().0)
                        {
                            encode(p, r);
                        }
                    }
                })?;
            }
            worker.fresh = false;
            // For a large adaptive batch, check the device's actual counts
            // periodically. A converged tile needs no more dispatches even
            // when render() requests the entire sample budget in one call.
            let mut current = end;
            loop {
                let until = if s.adaptive_threshold > 0. {
                    current.saturating_add(128).min(target)
                } else {
                    target
                };
                worker
                    .session
                    .advance(start, start + pixels.len() as u32, current, until, 4)?;
                let mut valid = true;
                worker.session.read(0..len, |words| {
                    for (p, r) in pixels
                        .iter_mut()
                        .zip(words.as_chunks::<{ WORDS as usize }>().0)
                    {
                        *p = decode(r);
                        valid &= p.samples > 0
                            && p.samples <= until
                            && p.color.finite()
                            && (s.adaptive_threshold > 0. || p.samples == until);
                    }
                })?;
                if !valid {
                    return Err("GPU returned invalid film data".into());
                }
                current = until;
                if current == target || pixels.iter().all(|p| p.samples < current) {
                    break;
                }
            }
            Ok(())
        })?;
        end = target;
        if !progress(&film, end)
            || (s.adaptive_threshold > 0.
                && end < s.samples
                && film.pixels.iter().all(|p| p.samples < end))
        {
            break;
        }
    }
    Ok(film)
}
