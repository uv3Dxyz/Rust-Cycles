use super::{
    ir::*,
    pack::Packed,
    sampling::{Rng, rotate},
    trace::{self, Intersection, Ray},
    vulkan,
};
use crate::{
    bake::Texel,
    shader::gpu::{Compiler, Inputs},
    *,
};
use std::{
    collections::HashMap,
    f32::consts::{PI, TAU},
};

fn session(
    scene: &Scene,
    s: &Settings,
    object: usize,
    pass: BakePass,
    texels: &[Texel],
    adapter: &vulkan::Physical,
    words: usize,
) -> Result<vulkan::Session, String> {
    let hardware =
        s.hardware_ray_tracing && pass == BakePass::AmbientOcclusion && adapter.ray_query(scene, s);
    let mut packed = Packed::new(scene, hardware)?;
    let (address, first) = packed.geometry[object];
    let start = packed.data.len() as u32;
    for t in texels {
        packed.data.extend([t.face, t.u.to_bits(), t.v.to_bits()]);
    }
    let mut compiler = Compiler {
        ggx: None,
        data: &mut packed.data,
        images: HashMap::new(),
    };
    let kernel = Kernel::for_scene(scene, packed.rt.lookup);
    let k = &kernel;
    let pixel = k.index() + k.param(0);
    k.when(pixel.lt(k.param(1)), || {
        let record = k.u(start) + pixel * k.u(3);
        let face = record.word(0);
        k.when(face.gt(k.u(0)), || {
            let obj = k.u(address);
            let u = record.read(1);
            let v = record.read(2);
            let time = k.f(0.5);
            // Reuse the renderer's vertex interpolation and normal transforms
            // by constructing a front-facing hit at the texel's barycentrics.
            let (tri, p, g) = if first == 0 {
                let theta = (u - k.f(0.5)) * k.f(TAU);
                let phi = (v - k.f(0.5)) * k.f(PI);
                let n = k.xyz(theta.cos() * phi.cos(), phi.sin(), theta.sin() * phi.cos());
                (
                    k.u(0),
                    trace::transform(obj + k.u(21), n) + obj.vec(30) + obj.vec(12) * time,
                    n,
                )
            } else {
                let tri = k.u(first) + (face - k.u(1)) * k.u(super::pack::TRIANGLE_WORDS);
                (tri, k.v(ZERO), tri.vec(3).cross(tri.vec(6)))
            };
            let ray = Ray {
                p,
                d: -trace::normal(obj, g).unit(),
                time,
                min: k.f(0.),
            };
            let hit = Intersection {
                t: k.f(0.),
                obj,
                tri,
                u,
                v,
            }
            .surface(ray);
            let context = Inputs {
                hit,
                wo: hit.n,
                depth: k.u(0),
                path: crate::shader::RayInfo::zero(k.f(0.)),
            };
            let shader = &scene.shaders[scene.objects[object].shader];
            let mat = compiler.shade(std::slice::from_ref(shader), k.u(0), context, k.f(0.5));
            let out = k.index() * k.u(4);
            let value = match pass {
                BakePass::Normal => (mat.n + k.v(ONE)) * k.f(0.5),
                BakePass::Albedo => mat.albedo,
                BakePass::Emission => mat.emission,
                BakePass::AmbientOcclusion => {
                    let visible = out.out_float(0).var();
                    let n = out.output(3).var();
                    k.repeat(
                        || n.get().lt(k.param(2)),
                        || {
                            let (x, y) = Rng::new(s.seed, pixel, n.get()).disk();
                            let d = rotate(
                                k.xyz(x, y, (k.f(1.) - x * x - y * y).max(k.f(0.)).sqrt()),
                                mat.n,
                            );
                            let ray = Ray {
                                p: trace::offset(hit.p, hit.ng, d),
                                d,
                                time,
                                min: k.f(0.),
                            };
                            let blocked = trace::occluded(k.u(packed.root), ray, k.f(1e30));
                            visible.add(blocked.select(k.f(0.), k.f(1.)));
                            n.add(k.u(1));
                        },
                    );
                    k.v(ONE) * visible.get()
                }
            };
            out.store(0, value);
            out.store(3, k.param(2));
        });
    });

    adapter.session(&kernel.finish(), &packed.data, words, &packed.rt)
}
pub(crate) fn run(
    scene: &Scene,
    s: &Settings,
    object: usize,
    pass: BakePass,
    texels: &[Texel],
    indices: &[usize],
) -> Result<Film, String> {
    let count = texels.len();
    let samples = if pass == BakePass::AmbientOcclusion {
        s.samples
    } else {
        1
    };
    let devices = vulkan::Devices::open()?;
    let mut pool = super::tiles::Pool::new(count, 4, indices, |index, words| {
        session(scene, s, object, pass, texels, devices.get(index)?, words)
    })?;
    let mut pixels = vec![Pixel::default(); count];
    pool.tiles(&mut pixels, |worker, start, tile| {
        let len = tile.len() * 4;
        // Uncovered texels receive no shader writes. AO also accumulates
        // from the existing buffer contents, including on the first tile.
        worker.session.write_film(|words| words[..len].fill(0))?;
        worker.session.advance(
            start..start + tile.len() as u32,
            0..samples,
            32,
            len,
            |words| {
                for (p, w) in tile.iter_mut().zip(words.as_chunks::<4>().0) {
                    let color = Vec3(
                        f32::from_bits(w[0]),
                        f32::from_bits(w[1]),
                        f32::from_bits(w[2]),
                    ) / samples as f32;
                    *p = Pixel {
                        color,
                        samples: w[3],
                        alpha: if w[3] > 0 { 1. } else { 0. },
                        ..Default::default()
                    };
                }
            },
        )?;
        Ok(())
    })?;
    if pixels
        .iter()
        .zip(texels)
        .any(|(p, t)| !p.color.finite() || (t.face > 0 && p.samples != samples))
    {
        return Err("GPU returned invalid bake data".into());
    }
    Ok(Film {
        width: s.width,
        height: s.height,
        pixels,
    })
}
