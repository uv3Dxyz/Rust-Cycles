//! Lower the same shader graph used by CPU rendering into the Vulkan kernel.
//! Material graphs are specialized at scene upload. No source shader frontend.
use super::{Coord, Distribution, Image, Math, Node, NormalSpace, Shader, Value};
use crate::{
    gpu::{bsdf::*, ir::*, pack::vector, trace::Hit},
    math::*,
};
use std::{
    collections::HashMap,
    f32::consts::{PI, TAU},
    sync::Arc,
};

#[derive(Clone, Copy)]
pub(crate) struct Inputs<'a> {
    pub hit: Hit<'a>,
    pub wo: E<'a>,
    pub depth: E<'a>,
    pub path: super::RayInfo<E<'a>>,
}
pub(crate) struct Compiler<'a> {
    pub ggx: Option<u32>,
    pub data: &'a mut Vec<u32>,
    pub images: HashMap<*const Image, u32>,
}
struct Lobe<'a> {
    anisotropy: Option<(E<'a>, E<'a>)>,
    kind: u32,
    color: E<'a>,
    alpha: E<'a>,
    f0: E<'a>,
    eta: E<'a>,
    beck: bool,
}
struct Material<'a> {
    sky_response: E<'a>,
    holdout: E<'a>,
    lobes: Vec<Lobe<'a>>,
    emission: E<'a>,
    albedo: E<'a>,
}
// Share one GGX lookup and lobe selection across dielectrics which
// differ only in base color. Keep arbitrary base graphs inside their
// own branches. Other materials retain their own closure evaluation.
fn dielectric_key(shader: &Shader) -> Option<([u32; 3], bool)> {
    let Node::Principled {
        rough,
        ior,
        specular,
        multi_ggx,
        ..
    } = &shader.root
    else {
        return None;
    };
    let scalar = |arg: &super::Input| match arg.as_ref() {
        Value::Constant(v) => Some(v.luminance().to_bits()),
        _ => None,
    };
    if !shader.simple_dielectric() {
        return None;
    }
    Some((
        [scalar(rough)?, scalar(ior)?, scalar(specular)?],
        *multi_ggx,
    ))
}

fn lattice<'a>(q: E<'a>, channel: usize) -> E<'a> {
    let k = q.k;
    let int = |v: E<'a>| {
        v.lt(k.f(0.))
            .select(k.u(0) - v.abs().uint(), v.abs().uint())
    };
    let (a, b, c) = match channel {
        1 => (int(q.y()), int(q.z()), int(q.x()).xor(k.u(73))),
        2 => (int(q.z()), int(q.x()), int(q.y()).xor(k.u(19))),
        _ => (int(q.x()), int(q.y()), int(q.z())),
    };
    let v = (a * k.u(0x9e3779b9))
        .xor(b * k.u(0x1f123bb5))
        .xor(c * k.u(0x05491333));
    let v = v.xor(v.shr(k.u(16))) * k.u(0x846ca68b);
    v.xor(v.shr(k.u(16))).float() * k.f(1. / u32::MAX as f32)
}
impl Compiler<'_> {
    // A material set may use the same fractal with different coordinates
    // and output sockets. Emit the parameters separately from the loops.
    pub fn unlit<'a>(&mut self, shaders: &[Shader], id: E<'a>, c: Inputs<'a>) -> E<'a> {
        let k = id.k;
        let energy = k.v(ZERO).var();
        let mut sets = std::collections::BTreeMap::new();
        for (i, s) in shaders
            .iter()
            .enumerate()
            .filter(|(_, s)| s.emission_only())
        {
            if let Node::Emission(v, strength) = &s.root
                && let Value::Noise(n) = v.as_ref()
            {
                let warp = !matches!(n.inputs[6].as_ref(),Value::Constant(v) if *v==ZERO);
                sets.entry((n.dimensions, n.normalize, warp))
                    .or_insert_with(Vec::new)
                    .push((i, n, strength));
            } else {
                k.when(id.eq(k.u(i as u32)), || {
                    energy.set(self.camera_emission(s, c))
                });
            }
        }
        for group in sets.values() {
            let &(i, n, _) = &group[0];
            if group.len() == 1 {
                k.when(id.eq(k.u(i as u32)), || {
                    energy.set(self.camera_emission(&shaders[i], c))
                });
                continue;
            }
            let selected = |i: usize| id.eq(k.u(i as u32));
            let inputs = std::array::from_fn::<_, 7, _>(|_| k.v(ZERO).var());
            let power = k.f(0.).var();
            let color = k.u(0).var();
            let active = group
                .iter()
                .map(|&(i, _, _)| selected(i))
                .reduce(|a, b| a.or(b))
                .unwrap();
            k.when(active, || {
                for &(i, noise, strength) in group {
                    k.when(selected(i), || {
                        for (out, v) in inputs.iter().zip(&noise.inputs) {
                            out.set(self.value(v, c));
                        }
                        color.set(k.u(noise.color as u32));
                        power.set(self.value(strength, c).lum());
                    });
                }
                energy.set(
                    n.device_channels(inputs.map(|v| v.get()), Some(color.get().eq(k.u(1))))
                        * power.get(),
                );
            });
        }
        energy.get()
    }
    pub fn emission<'a>(&mut self, shader: &Shader, c: Inputs<'a>) -> E<'a> {
        self.camera_emission(shader, c).max(c.wo.k.v(ZERO))
    }
    // Keep signed channels on camera hits, as in the full material path.
    // Only the light sampler and background require nonnegative energy.
    pub fn camera_emission<'a>(&mut self, shader: &Shader, c: Inputs<'a>) -> E<'a> {
        let k = c.wo.k;
        let mut m = Material {
            sky_response: k.v(ZERO),
            holdout: k.f(0.),
            lobes: vec![],
            emission: k.v(ZERO),
            albedo: k.v(ZERO),
        };
        self.node(&shader.root, c, k.f(1.), &mut m);
        m.emission
    }
    pub fn background<'a>(
        &mut self,
        shader: &Shader,
        d: E<'a>,
        depth: E<'a>,
        path: super::RayInfo<E<'a>>,
    ) -> E<'a> {
        let k = d.k;
        if let Some(color) = shader.constant_emission() {
            return k.v(color);
        }
        let uv = k.xyz(
            k.f(0.5) + d.x().atan2(d.z()) / k.f(TAU),
            k.f(0.5) + d.y().clamp(-1., 1.).asin() / k.f(PI),
            k.f(0.),
        );
        let hit = Hit {
            object: None,
            p: d,
            local: d,
            generated: d,
            uv,
            n: -d,
            ng: -d,
            tangent: k.v(ZERO),
            front: k.u(0).eq(k.u(0)),
            pdf_area: k.f(0.),
        };
        self.emission(
            shader,
            Inputs {
                hit,
                wo: -d,
                depth,
                path,
            },
        )
    }
    pub fn shadow<'a>(&mut self, shaders: &[Shader], id: E<'a>, c: Inputs<'a>) -> E<'a> {
        let k = id.k;
        let black = k.v(ZERO);
        let tr = black.var();
        for (i, s) in shaders
            .iter()
            .enumerate()
            .filter(|(_, s)| s.transparent_shadow())
        {
            k.when(id.eq(k.u(i as u32)), || {
                let mut m = Material {
                    sky_response: black,
                    holdout: k.f(0.),
                    lobes: vec![],
                    emission: black,
                    albedo: black,
                };
                self.node(&s.root, c, k.f(1.), &mut m);
                for l in m.lobes {
                    if l.kind == PASS {
                        tr.add(l.color);
                    }
                }
            });
        }
        tr.get()
    }
    pub fn medium<'a>(
        &mut self,
        scene: &crate::Scene,
        obj: E<'a>,
        p: E<'a>,
        local: E<'a>,
    ) -> (E<'a>, E<'a>, E<'a>, E<'a>, E<'a>) {
        let k = p.k;
        let empty = k.v(ZERO);
        let c = Inputs {
            hit: Hit {
                object: Some(obj),
                p,
                local,
                generated: (local - obj.vec(35)) * obj.vec(38),
                n: empty,
                ng: empty,
                tangent: empty,
                uv: empty,
                front: k.u(0).eq(k.u(0)),
                pdf_area: k.f(0.),
            },
            wo: empty,
            depth: k.u(0),
            path: super::RayInfo::zero(k.f(0.)),
        };
        let m = scene.world.medium;
        let emission = k.v(m.emission).var();
        let (abs, scat, color, g) = (
            k.v(m.absorption).var(),
            k.f(m.scattering).var(),
            k.v(m.albedo).var(),
            k.f(m.anisotropy).var(),
        );
        for (i, s) in scene
            .shaders
            .iter()
            .enumerate()
            .filter(|(_, s)| s.has_medium())
        {
            k.when(obj.gt(k.u(0)).and(obj.word(15).eq(k.u(i as u32))), || {
                abs.set(k.v(s.medium.absorption));
                emission.set(k.v(s.medium.emission));
                scat.set(k.f(s.medium.scattering));
                color.set(k.v(s.medium.albedo));
                g.set(k.f(s.medium.anisotropy));
                for v in &s.volume {
                    let density = self.value(&v.density, c).lum().max(k.f(0.));
                    if v.emit {
                        emission.add(self.value(&v.color, c).max(empty) * density);
                        continue;
                    }
                    let tint = self.value(&v.color, c).max(empty).min(k.v(ONE));
                    if v.scatter {
                        let f = density / (density + scat.get()).max(k.f(1e-20));
                        color.set(color.get().mix(tint, f));
                        g.set(g.get().mix(self.value(&v.g, c).lum().clamp(-0.99, 0.99), f));
                        scat.add(density);
                        abs.add(self.value(&v.absorption, c).max(empty));
                    } else {
                        abs.add((k.v(ONE) - tint) * density);
                    }
                }
            });
        }
        (abs.get(), scat.get(), color.get(), g.get(), emission.get())
    }
    fn image<'a>(&mut self, image: &Arc<Image>, uv: E<'a>, s: crate::texture::Sampling) -> E<'a> {
        let k = uv.k;
        let base = *self.images.entry(Arc::as_ptr(image)).or_insert_with(|| {
            let address = self.data.len() as u32;
            for &(v, a) in &image.pixels {
                vector(self.data, v);
                self.data.push(a.to_bits());
            }
            address
        });
        let (w, h) = (image.width as u32, image.height as u32);
        use crate::texture::{Extension, Filter};
        let map = |t: E<'a>, ext| match ext {
            Extension::Repeat => t.frac(),
            Extension::Mirror => k.f(1.) - ((t * k.f(0.5)).frac() * k.f(2.) - k.f(1.)).abs(),
            Extension::Extend => t.clamp(0., 1.),
            Extension::Clip => t.clamp(-1., 2.),
        };
        let tx = map(uv.x(), s.x) * k.f(w as f32);
        let ty = map(uv.y(), s.y);
        let x = tx - k.f(0.5);
        let y = (k.f(1.) - ty) * k.f(h as f32) - k.f(0.5);
        let index = |i: E<'a>, n: u32, ext| match ext {
            Extension::Repeat => (i + k.f((2 * n) as f32)).uint().modulo(k.u(n)),
            Extension::Mirror => {
                let t = (i + k.f((2 * n) as f32)).uint().modulo(k.u(2 * n));
                t.lt(k.u(n)).select(t, k.u(2 * n - 1) - t)
            }
            _ => i.clamp(0., (n - 1) as f32).uint(),
        };
        let get = |i: E<'a>, j: E<'a>| {
            let col = index(i, w, s.x);
            let row = index(j, h, s.y);
            let ptr = k.u(base) + (row * k.u(w) + col) * k.u(4);
            let mut v = if s.alpha {
                ptr.read(3).splat()
            } else {
                ptr.vec(0)
            };
            for (p, n, ext) in [(i, w, s.x), (j, h, s.y)] {
                if ext == Extension::Clip {
                    v = p.ge(k.f(0.)).and(p.lt(k.f(n as f32))).select(v, k.v(ZERO));
                }
            }
            v
        };
        match s.filter {
            Filter::Closest => get(
                tx.floor(),
                k.f((h - 1) as f32) - (ty * k.f(h as f32)).floor(),
            ),
            Filter::Linear => {
                let row = |j| get(x.floor(), j).mix(get(x.floor() + k.f(1.), j), x.frac());
                row(y.floor()).mix(row(y.floor() + k.f(1.)), y.frac())
            }
            Filter::Cubic => {
                let weights = |t: E<'a>| {
                    let other = k.f(1.) - t;
                    let mid =
                        |t: E<'a>| (k.f(4.) - k.f(6.) * t.sq() + k.f(3.) * t.sq() * t) / k.f(6.);
                    [
                        other.sq() * other / k.f(6.),
                        mid(t),
                        mid(other),
                        t.sq() * t / k.f(6.),
                    ]
                };
                let (a, b) = (weights(x.frac()), weights(y.frac()));
                let mut color = k.v(ZERO);
                for (j, wy) in b.into_iter().enumerate() {
                    for (i, wx) in a.into_iter().enumerate() {
                        color = color
                            + get(
                                x.floor() + k.f(i as f32 - 1.),
                                y.floor() + k.f(j as f32 - 1.),
                            ) * (wx * wy);
                    }
                }
                color
            }
        }
    }
    fn value<'a>(&mut self, v: &Value, c: Inputs<'a>) -> E<'a> {
        let h = c.hit;
        let k = h.n.k;
        let (zero, one) = (k.f(0.), k.f(1.));
        let mut get = |input: &Value| self.value(input, c);
        match v {
            Value::Constant(v) => k.v(*v),
            Value::Coord(coord) => match coord {
                Coord::Path(socket) => socket.read(c.path).splat(),
                Coord::Facing => h.n.dot(c.wo).abs().splat(),
                Coord::Tangent => h.tangent,
                Coord::Geometric => h.ng,
                Coord::Local => h.local,
                Coord::Generated => h.generated,
                Coord::Position => h.p,
                Coord::Uv => h.uv,
                Coord::Normal => h.n,
                Coord::Incoming => c.wo,
                Coord::Reflection => h.n * (k.f(2.) * h.n.dot(c.wo)) - c.wo,
                Coord::Backface => h.front.select(zero, one).splat(),
                Coord::Depth => c.depth.float().splat(),
                Coord::Camera => c
                    .depth
                    .eq(k.u(0))
                    .and(c.path.shadow.eq(zero))
                    .select(one, zero)
                    .splat(),
            },
            Value::Image(image, input, sampling) => {
                let p = get(input);
                let d = p.unit();
                let uv = if sampling.env {
                    k.xyz(
                        k.f(0.5) + d.x().atan2(d.z()) / k.f(TAU),
                        k.f(0.5) + d.y().clamp(-1., 1.).asin() / k.f(PI),
                        zero,
                    )
                } else {
                    p
                };
                self.image(image, uv, *sampling)
            }
            Value::Mapping(v, m) => {
                let p = get(v);
                k.v(m.t) + k.v(m.x) * p.x() + k.v(m.y) * p.y() + k.v(m.z) * p.z()
            }
            Value::BrickColor(brick, [a, b, mortar]) => {
                let factors = get(brick);
                get(a)
                    .mix(get(b), factors.x())
                    .mix(get(mortar), factors.y())
            }
            Value::Checker(v, a, b, scale) => {
                let p = ((get(v) * get(scale).lum() + k.f(1e-6)) * k.f(0.999999)).floor();
                let odd = ((p.x() + p.y() + p.z()) * k.f(0.5)).frac().ge(k.f(0.5));
                odd.select(get(b), get(a))
            }
            Value::Noise(noise) => noise.device(noise.inputs.each_ref().map(|arg| get(arg))),
            Value::Voronoi(v, s) => {
                let q = get(v) * get(s).lum();
                let d = k.f(3.).var();
                let i = k.u(0).var();
                k.repeat(
                    || i.get().lt(k.u(27)),
                    || {
                        let j = i.get();
                        let b = q.floor()
                            + k.xyz(
                                j.modulo(k.u(3)).float(),
                                (j / k.u(3)).modulo(k.u(3)).float(),
                                (j / k.u(9)).float(),
                            )
                            - one;
                        let r = b + k.xyz(lattice(b, 0), lattice(b, 1), lattice(b, 2)) - q;
                        d.set(d.get().min(r.dot(r)));
                        i.add(k.u(1));
                    },
                );
                d.get().sqrt().splat()
            }
            Value::Function(op, args, clamp) => {
                let [a, b, d] = args.each_ref().map(|arg| {
                    let v = get(arg);
                    [v.x(), v.y(), v.z()]
                });
                let [x, y, z] = op.eval(a, b, d);
                let v = k.xyz(x, y, z);
                if *clamp {
                    v.max(k.v(ZERO)).min(k.v(ONE))
                } else {
                    v
                }
            }
            Value::Math(op, a, b, clamp) => {
                let (a, b) = (get(a), get(b));
                let div = |i: u32| b.at(i).eq(zero).select(zero, a.at(i) / b.at(i));
                let v = match op {
                    Math::Add => a + b,
                    Math::Subtract => a - b,
                    Math::Multiply => a * b,
                    Math::Divide => k.xyz(div(0), div(1), div(2)),
                    Math::Power => {
                        let pow = |x| super::ops::Scalar::safe_power(x, b.x());
                        k.xyz(pow(a.x()), pow(a.y()), pow(a.z()))
                    }
                    Math::Gamma => {
                        let gamma = |x: E<'a>| {
                            b.x().eq(zero).select(
                                one,
                                x.gt(zero).select(x.gt(zero).select(x, one).pow(b.x()), x),
                            )
                        };
                        k.xyz(gamma(a.x()), gamma(a.y()), gamma(a.z()))
                    }
                    Math::Min => a.min(b),
                    Math::Max => a.max(b),
                    Math::Sin => a.sin(),
                    Math::Cos => a.cos(),
                    Math::Abs => a.abs(),
                    Math::Dot => a.dot(b).splat(),
                    Math::Less => a.x().lt(b.x()).select(one, zero).splat(),
                    Math::Greater => a.x().gt(b.x()).select(one, zero).splat(),
                    Math::Cross => a.cross(b),
                    Math::Scale => a * b.lum(),
                };
                if *clamp {
                    v.min(k.v(ONE)).max(k.v(ZERO))
                } else {
                    v
                }
            }
            Value::Fresnel(v) => {
                let ior = get(v).lum().max(k.f(1e-4));
                fresnel(c.wo.dot(h.n).abs().min(one), h.front.select(one / ior, ior)).splat()
            }
            Value::Normal(space, v, s) => {
                let q = get(v) * k.f(2.) - one;
                let mapped = match space {
                    NormalSpace::Tangent => {
                        let mirror = h.object.map_or(one, |obj| {
                            obj.vec(0)
                                .dot(obj.vec(3).cross(obj.vec(6)))
                                .lt(zero)
                                .select(-one, one)
                        });
                        let tangent = h.front.select(h.tangent, -h.tangent);
                        tangent * q.x() + h.n.cross(h.tangent) * (mirror * q.y()) + h.n * q.z()
                    }
                    NormalSpace::World | NormalSpace::Object => {
                        let v = if matches!(space, NormalSpace::Object) {
                            h.object.map_or(q, |obj| crate::gpu::trace::normal(obj, q))
                        } else {
                            q
                        }
                        .unit();
                        h.front.select(v, -v)
                    }
                };
                h.n.mix(mapped, get(s).lum()).unit()
            }
            Value::Bump(height, distance) => {
                let distance = get(distance).lum();
                let mut derivative = |axis: E<'a>, uv: E<'a>| {
                    let (local, generated) = h.object.map_or((axis, axis), |obj| {
                        let local = crate::gpu::trace::transform(obj, axis);
                        (local, local * obj.vec(38))
                    });
                    let mut at = |t: f32| {
                        let mut q = c;
                        q.hit.p = h.p + axis * k.f(t);
                        q.hit.local = h.local + local * k.f(t);
                        q.hit.generated = h.generated + generated * k.f(t);
                        q.hit.uv = h.uv + uv * k.f(t);
                        self.value(height, q).lum()
                    };
                    (at(0.001) - at(-0.001)) * k.f(500.)
                };
                let b = h.n.cross(h.tangent);
                (h.n - (h.tangent * derivative(h.tangent, k.v(X)) + b * derivative(b, k.v(Y)))
                    * distance)
                    .unit()
            }
            Value::Channel(v, i) => get(v).at(*i as u32).splat(),
            Value::Combine(x, y, z) => k.xyz(get(x).lum(), get(y).lum(), get(z).lum()),
            Value::Sky(sun, haze) => {
                let d = h.p.unit();
                let sky = k
                    .v(Vec3(0.62, 0.69, 0.78))
                    .mix(k.v(Vec3(0.08, 0.22, 0.55)), d.y().max(zero).pow(k.f(0.4)));
                let g = d.dot(k.v(*sun)).clamp(0., 1.);
                let sky = sky
                    + k.v(Vec3(1., 0.78, 0.55))
                        * (g.pow(k.f(70. / haze)) * k.f(0.8) + g.pow(k.f(4500.)) * k.f(9.));
                sky.mix(
                    k.v(Vec3(0.15, 0.125, 0.105)),
                    (-d.y() * k.f(12.)).clamp(0., 1.),
                )
            }
        }
    }
    fn materials<'a>(
        &mut self,
        shaders: &[Shader],
        id: E<'a>,
        c: Inputs<'a>,
        exposed: bool,
        mut emit: impl FnMut(&mut Self, &Shader, Material<'a>),
    ) {
        let k = id.k;
        let mut sets: Vec<Vec<usize>> = Vec::new();
        let mut groups = HashMap::new();
        for (i, s) in shaders.iter().enumerate() {
            if exposed && !s.simple_dielectric() {
                continue;
            }
            let index = dielectric_key(s)
                .map_or(sets.len(), |key| *groups.entry(key).or_insert(sets.len()));
            if index == sets.len() {
                sets.push(Vec::new());
            }
            sets[index].push(i);
        }
        for group in sets {
            let shader = &shaders[group[0]];
            let selected = |i: usize| id.eq(k.u(i as u32));
            let matches = group
                .iter()
                .map(|&i| selected(i))
                .reduce(|a, b| a.or(b))
                .unwrap();
            k.when(matches, || {
                let base = (group.len() > 1).then(|| {
                    let value = k.v(ZERO).var();
                    for &i in &group {
                        let Node::Principled { base, .. } = &shaders[i].root else {
                            unreachable!()
                        };
                        k.when(selected(i), || value.set(self.value(base, c)));
                    }
                    value.get()
                });
                let mut m = Material {
                    sky_response: k.v(ZERO),
                    holdout: k.f(0.),
                    lobes: vec![],
                    emission: k.v(ZERO),
                    albedo: k.v(ZERO),
                };
                self.node_with_base(&shader.root, c, k.f(1.), &mut m, base);
                emit(self, shader, m);
            });
        }
    }
    fn node<'a>(&mut self, node: &Node, c: Inputs<'a>, w: E<'a>, m: &mut Material<'a>) {
        self.node_with_base(node, c, w, m, None);
    }
    fn node_with_base<'a>(
        &mut self,
        node: &Node,
        c: Inputs<'a>,
        w: E<'a>,
        m: &mut Material<'a>,
        shared: Option<E<'a>>,
    ) {
        let k = w.k;
        if matches!(node, Node::Principled { .. }) && self.ggx.is_none() {
            self.ggx = Some(self.data.len() as u32);
            self.data
                .extend(super::ggx::TABLE.as_flattened().iter().map(|x| x.to_bits()));
        }
        let table = self.ggx;
        let (zero, one, black, white) = (k.f(0.), k.f(1.), k.v(ZERO), k.v(ONE));
        let mut get = |input: &Value| self.value(input, c);
        let anisotropy = node
            .anisotropy()
            .filter(|(strength, _)| !matches!(**strength,Value::Constant(v) if v==ZERO))
            .map(|(strength, rotation)| {
                let a = get(strength).lum().clamp(-1., 1.);
                let aspect = (one - k.f(0.9) * a.abs()).sqrt();
                (
                    a.lt(zero).select(one / aspect, aspect),
                    get(rotation).lum() * k.f(TAU),
                )
            });
        let mut add = |kind, color: E<'a>, alpha, f0, ior: E<'a>, dist: Distribution| {
            let eta = if kind == SCHLICK {
                one / ior
            } else {
                c.hit.front.select(one / ior, ior)
            };
            let alpha = if kind == GLASS || kind == REFRACT {
                (ior - one).abs().lt(k.f(1e-5)).select(zero, alpha)
            } else {
                alpha
            };
            m.lobes.push(Lobe {
                anisotropy,
                kind,
                color: color.max(black),
                alpha,
                f0,
                eta,
                beck: matches!(dist, Distribution::Beckmann),
            });
        };
        let ggx = Distribution::Ggx;
        match node {
            Node::Mix(f, a, b) => {
                let (x, y) = if let Some(f) = f {
                    let t = get(f).lum().clamp(0., 1.);
                    (one - t, t)
                } else {
                    (one, one)
                };
                self.node(a, c, w * x, m);
                self.node(b, c, w * y, m);
            }
            Node::Emission(color, strength) => {
                m.emission = m.emission + get(color) * (get(strength).lum() * w)
            }
            Node::Transparent(color) => add(PASS, get(color) * w, zero, white, one, ggx),
            Node::Holdout => m.holdout = m.holdout + w,
            Node::Sheen(s) => {
                let a = get(&s.color) * (get(&s.weight).lum().clamp(0., 1.) * w);
                m.albedo = m.albedo + a;
                add(
                    SHEEN,
                    a,
                    get(&s.rough).lum().clamp(0.01, 1.),
                    white,
                    one,
                    ggx,
                );
            }
            Node::Toon(color, size, smooth, glossy) => {
                let a = get(color) * w;
                m.albedo = m.albedo + a;
                add(
                    if *glossy { TOON_GLOSSY } else { TOON },
                    a,
                    get(size).lum().clamp(0., 1.),
                    get(smooth).lum().clamp(0., 1.).splat(),
                    one,
                    ggx,
                );
            }
            Node::Metallic(color, r, dist, _) => {
                let f = get(color).max(black).min(white);
                m.albedo = m.albedo + f * w;
                add(
                    SCHLICK,
                    white * w,
                    get(r).lum().clamp(0., 1.).sq(),
                    f,
                    one,
                    *dist,
                );
            }
            Node::Diffuse(color, r, transmit) => {
                let a = get(color) * w;
                m.albedo = m.albedo + a;
                add(
                    if *transmit { TRANSLUCENT } else { DIFFUSE },
                    a,
                    get(r).lum().clamp(0., 1.).sq(),
                    white,
                    one,
                    ggx,
                );
            }
            Node::Glossy(color, r, dist, _) => {
                let a = get(color) * w;
                m.albedo = m.albedo + a;
                add(
                    GLOSSY,
                    a,
                    get(r).lum().clamp(0., 1.).sq(),
                    white,
                    one,
                    *dist,
                );
            }
            Node::Glass(color, r, ior, dist, refract) => {
                let a = get(color) * w;
                m.albedo = m.albedo + a;
                add(
                    if *refract { REFRACT } else { GLASS },
                    a,
                    get(r).lum().clamp(0., 1.).sq(),
                    white,
                    get(ior).lum().max(k.f(0.001)),
                    *dist,
                );
            }
            Node::Principled {
                base,
                rough,
                metal,
                ior,
                transmission,
                alpha,
                emission,
                strength,
                coat,
                coat_ior,
                coat_tint,
                spec_tint,
                sheen,
                coat_roughness,
                specular,
                multi_ggx,
                ..
            } => {
                let w = if matches!(**alpha, Value::Constant(v) if v == ONE) {
                    w
                } else {
                    let alpha = get(alpha).lum().clamp(0., 1.);
                    add(PASS, white * (w * (one - alpha)), zero, white, one, ggx);
                    w * alpha
                };
                let base = shared.unwrap_or_else(|| get(base)).max(black);
                let metal = get(metal).lum().clamp(0., 1.);
                let trans = get(transmission).lum().clamp(0., 1.);
                let ior = get(ior).lum().max(k.f(0.001));
                let f0 = (((ior - one) / (ior + one)).sq() * k.f(2.) * get(specular).lum())
                    .clamp(0., 1.);
                let rough = get(rough).lum().clamp(0., 1.).sq();
                if node.emissive() {
                    m.emission = m.emission + get(emission) * (w * get(strength).lum());
                }
                m.albedo = m.albedo + base * w;
                if let Some(s) = sheen {
                    let tint = get(&s.color) * (get(&s.weight).lum().clamp(0., 1.) * w);
                    add(
                        SHEEN,
                        tint,
                        get(&s.rough).lum().clamp(0.01, 1.),
                        white,
                        one,
                        ggx,
                    );
                }
                let w = if matches!(**coat,Value::Constant(v) if v==ZERO) {
                    w
                } else {
                    let coat = get(coat).lum().clamp(0., 1.);
                    let index = get(coat_ior).lum().max(one);
                    let coat_f0 = ((index - one) / (index + one)).sq();
                    add(
                        SCHLICK,
                        get(coat_tint) * (coat * w),
                        get(coat_roughness).lum().clamp(0., 1.).sq(),
                        coat_f0.splat(),
                        index,
                        ggx,
                    );
                    w * (one - coat * coat_f0)
                };
                let opaque = (one - metal) * (one - trans);
                let [falloff, scale, darkening, integral] =
                    super::ggx::device(table.unwrap(), rough.sqrt(), c.hit.n.dot(c.wo), f0);
                let (scale, darkening) = if *multi_ggx {
                    (scale, darkening)
                } else {
                    (one, one)
                };
                let tint = (get(spec_tint).max(black) * f0).min(white);
                let layer = tint.mix(white, falloff).peak() * darkening;
                add(
                    DIFFUSE,
                    base * (opaque * (one - layer) * w),
                    zero,
                    white,
                    one,
                    ggx,
                );
                let dielectric = f0.gt(zero).select(opaque * scale, zero);
                m.sky_response = base * (one - layer) + (dielectric * integral).splat();
                let spec = (tint * dielectric + base.min(white) * metal)
                    / (dielectric + metal).max(k.f(1e-12));
                let r = f0.sqrt();
                let eta = ((one - r) / (one + r)).max(k.f(1e-5));
                add(
                    SCHLICK,
                    white * ((dielectric + metal) * w),
                    rough,
                    spec,
                    metal
                        .eq(zero)
                        .select(ior.lt(one).select(eta, one / eta), one),
                    ggx,
                );
                if !matches!(**transmission,Value::Constant(v) if v==ZERO) {
                    add(
                        GLASS,
                        base.min(white) * ((one - metal) * trans * w),
                        rough,
                        white,
                        ior,
                        ggx,
                    );
                }
            }
        }
    }
    // Sum both lobes for analytic lamps and integrate the entire visible
    // hemisphere for a constant world. Scene construction checks visibility.
    pub fn exposed<'a>(
        &mut self,
        shaders: &[Shader],
        id: E<'a>,
        c: Inputs<'a>,
        direction: Option<E<'a>>,
        mut emit: impl FnMut(E<'a>, E<'a>, E<'a>),
    ) {
        let k = c.wo.k;
        let black = k.v(ZERO);
        self.materials(shaders, id, c, true, |_, _, m| {
            let mut response = black;
            if let Some(wi) = direction {
                for l in m.lobes {
                    if l.kind == DIFFUSE {
                        response =
                            response + l.color * (wi.dot(c.hit.n).max(k.f(0.)) * k.f(1. / PI));
                    } else if l.kind == SCHLICK {
                        let spec = Bsdf {
                            holdout: m.holdout,
                            anisotropy: None,
                            kind: k.u(SCHLICK),
                            color: l.color,
                            n: c.hit.n,
                            smooth_normal: None,
                            f0: l.f0,
                            alpha: l.alpha,
                            eta: l.eta,
                            beckmann: k.u(0).eq(k.u(1)),
                            albedo: m.albedo,
                            emission: black,
                        };
                        response = response + spec.eval(c.wo, wi).0;
                    }
                }
            }
            emit(m.albedo, m.sky_response, response);
        });
    }
    pub fn shade<'a>(
        &mut self,
        shaders: &[Shader],
        id: E<'a>,
        c: Inputs<'a>,
        pick: E<'a>,
    ) -> Bsdf<'a> {
        let k = id.k;
        let black = k.v(ZERO);
        let kind = k.u(DIFFUSE).var();
        let color = black.var();
        let n = c.hit.n.var();
        let f0 = black.var();
        let alpha = k.f(0.).var();
        let eta = k.f(1.).var();
        let beckmann = k.u(0).eq(k.u(1)).var();
        let mut directional = false;
        let mut diffuse_only = true;
        let aspect = k.f(1.).var();
        let rotation = k.f(0.).var();
        let albedo = black.var();
        let holdout = k.f(0.).var();
        let emission = black.var();
        self.materials(shaders, id, c, false, |compiler, shader, m| {
            if let Some(v) = &shader.normal {
                let mapped = compiler.value(v, c).unit();
                let valid = if shader.lambertian() {
                    mapped.dot(mapped).gt(k.f(0.))
                } else {
                    mapped.dot(c.wo).gt(k.f(0.))
                };
                n.set(valid.select(mapped, c.hit.n));
            }
            albedo.set(m.albedo);
            holdout.set(m.holdout);
            emission.set(m.emission);
            let weights: Vec<_> = m
                .lobes
                .iter()
                .map(|l| {
                    let w = l.color.lum();
                    if l.kind == SCHLICK {
                        w * l.f0.lum().max(k.f(0.08))
                    } else {
                        w
                    }
                })
                .collect();
            let total = weights.iter().copied().fold(k.f(0.), |a, b| a + b);
            let mut r = pick * total;
            for (l, w) in m.lobes.iter().zip(weights) {
                diffuse_only &= l.kind == DIFFUSE;
                k.when(r.ge(k.f(0.)).and(r.lt(w)), || {
                    kind.set(k.u(l.kind));
                    color.set(l.color * (total / w.max(k.f(1e-20))));
                    alpha.set(l.alpha);
                    f0.set(l.f0);
                    eta.set(l.eta);
                    beckmann.set(k.u(l.beck as u32).eq(k.u(1)));
                    if let Some((a, r)) = l.anisotropy {
                        directional = true;
                        aspect.set(a);
                        rotation.set(r);
                    }
                });
                r = r - w;
            }
        });
        let anisotropy = directional.then(|| {
            let normal = n.get();
            let t = c.hit.tangent - normal * normal.dot(c.hit.tangent);
            let axis = t
                .dot(t)
                .gt(k.f(1e-12))
                .and(aspect.get().eq(k.f(1.)).not())
                .select(t.unit(), crate::gpu::sampling::frame(normal).0);
            let x = axis * rotation.get().cos() + normal.cross(axis) * rotation.get().sin();
            (aspect.get(), x, normal.cross(x))
        });
        Bsdf {
            holdout: holdout.get(),
            anisotropy,
            // A constant kind lets the driver eliminate all microfacet,
            // transmission and transparent paths in diffuse scenes.
            kind: if diffuse_only {
                k.u(DIFFUSE)
            } else {
                kind.get()
            },
            color: color.get(),
            n: n.get(),
            smooth_normal: shaders
                .iter()
                .any(|s| s.normal.is_some())
                .then_some(c.hit.n),
            f0: f0.get(),
            alpha: alpha.get(),
            eta: eta.get(),
            beckmann: beckmann.get(),
            albedo: albedo.get(),
            emission: emission.get(),
        }
    }
}
