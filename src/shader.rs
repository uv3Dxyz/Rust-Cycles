use crate::{bsdf::*, geometry::Surface, math::*, texture::Image};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;
mod ggx;
#[cfg(feature = "vulkan")]
pub(crate) mod gpu;
mod graph;
mod noise;
mod ops;

#[derive(Clone, Copy, Debug, Default)]
pub struct Medium {
    /// Radiance emitted per unit distance.
    pub emission: Vec3,
    /// Absorption per unit of distance.
    pub absorption: Vec3,
    pub scattering: f32,
    pub albedo: Vec3,
    pub anisotropy: f32,
}
impl Medium {
    pub(crate) fn active(self) -> bool {
        self.absorption.peak() > 0. || self.scattering > 0. || self.emission.peak() > 0.
    }
    pub(crate) fn transmittance(self, d: f32) -> Vec3 {
        (self.absorption + ONE * self.scattering).map(|a| if a <= 0. { 1. } else { (-a * d).exp() })
    }
}

// All path socket values are represented as scalars on both backends.
#[derive(Clone, Copy, Default)]
pub(crate) struct RayInfo<T> {
    pub shadow: T,
    pub diffuse: T,
    pub glossy: T,
    pub singular: T,
    pub reflection: T,
    pub transmission: T,
    pub volume: T,
    pub diffuse_depth: T,
    pub glossy_depth: T,
    pub transmission_depth: T,
    pub transparent_depth: T,
    pub volume_depth: T,
    pub length: T,
}
#[cfg(feature = "vulkan")]
impl<T: Copy> RayInfo<T> {
    pub fn zero(z: T) -> Self {
        Self {
            shadow: z,
            diffuse: z,
            glossy: z,
            singular: z,
            reflection: z,
            transmission: z,
            volume: z,
            diffuse_depth: z,
            glossy_depth: z,
            transmission_depth: z,
            transparent_depth: z,
            volume_depth: z,
            length: z,
        }
    }
}
#[derive(Clone, Copy)]
struct Context<'a> {
    path: RayInfo<f32>,
    surface: Surface<'a>,
    wo: Vec3,
    front: bool,
    depth: u32,
}

fn lattice(x: i32, y: i32, z: i32) -> f32 {
    let v = (x as u32).wrapping_mul(0x9e3779b9)
        ^ (y as u32).wrapping_mul(0x1f123bb5)
        ^ (z as u32).wrapping_mul(0x05491333);
    let v = (v ^ (v >> 16)).wrapping_mul(0x846ca68b);
    (v ^ (v >> 16)) as f32 / u32::MAX as f32
}
fn voronoi(p: Vec3) -> f32 {
    let cell = p.map(f32::floor);
    let mut d = 3f32;
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let b = cell + Vec3(x as f32, y as f32, z as f32);
                let (i, j, k) = (b.0 as i32, b.1 as i32, b.2 as i32);
                let r = b + Vec3(
                    lattice(i, j, k),
                    lattice(j, k, i ^ 73),
                    lattice(k, i, j ^ 19),
                ) - p;
                d = d.min(r.dot(r));
            }
        }
    }
    d.sqrt()
}
fn spherical(d: Vec3) -> Vec3 {
    Vec3(
        0.5 + d.0.atan2(d.2) / TAU,
        0.5 + d.1.clamp(-1., 1.).asin() / PI,
        0.,
    )
}

#[derive(Clone, Copy)]
enum PathSocket {
    Shadow,
    Diffuse,
    Glossy,
    Singular,
    Reflection,
    Transmission,
    Volume,
    DiffuseDepth,
    GlossyDepth,
    TransmissionDepth,
    TransparentDepth,
    VolumeDepth,
    Length,
}
impl PathSocket {
    fn read<T: Copy>(self, p: RayInfo<T>) -> T {
        match self {
            Self::Shadow => p.shadow,
            Self::Diffuse => p.diffuse,
            Self::Glossy => p.glossy,
            Self::Singular => p.singular,
            Self::Reflection => p.reflection,
            Self::Transmission => p.transmission,
            Self::Volume => p.volume,
            Self::DiffuseDepth => p.diffuse_depth,
            Self::GlossyDepth => p.glossy_depth,
            Self::TransmissionDepth => p.transmission_depth,
            Self::TransparentDepth => p.transparent_depth,
            Self::VolumeDepth => p.volume_depth,
            Self::Length => p.length,
        }
    }
}
#[derive(Clone, Copy)]
enum Coord {
    Path(PathSocket),
    Generated,
    Facing,
    Tangent,
    Geometric,
    Local,
    Position,
    Uv,
    Normal,
    Incoming,
    Reflection,
    Backface,
    Depth,
    Camera,
}
#[derive(Clone, Copy)]
enum Math {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    Gamma,
    Min,
    Max,
    Sin,
    Cos,
    Abs,
    Less,
    Greater,
    Dot,
    Cross,
    Scale,
}
type Input = Arc<Value>;
#[derive(Clone, Copy)]
enum NormalSpace {
    Tangent,
    Object,
    World,
}
enum Value {
    Function(ops::Function, [Input; 3], bool),
    Constant(Vec3),
    Coord(Coord),
    Image(Arc<Image>, Input, crate::texture::Sampling),
    Sky(Vec3, f32),
    Checker(Input, Input, Input, Input),
    BrickColor(Input, [Input; 3]),
    Noise(noise::Noise),
    Voronoi(Input, Input),
    Mapping(Input, Transform),
    Math(Math, Input, Input, bool),
    Fresnel(Input),
    Normal(NormalSpace, Input, Input),
    Bump(Input, Input),
    Channel(Input, usize),
    Combine(Input, Input, Input),
}
fn constant(v: Vec3) -> Input {
    Arc::new(Value::Constant(v))
}
impl Value {
    // Unlit camera hits can skip the shading frame if no input reads it.
    // Bound the walk even for complex graphs with shared subexpressions.
    fn coordinates_only(&self, budget: &mut usize) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let mut check = |v: &Input| v.coordinates_only(budget);
        match self {
            Self::Constant(_)
            | Self::Sky(..)
            | Self::Coord(Coord::Generated | Coord::Uv | Coord::Local | Coord::Position) => true,
            Self::Function(_, args, _) => args.iter().all(check),
            Self::BrickColor(v, args) => check(v) && args.iter().all(check),
            Self::Noise(noise) => noise.inputs.iter().all(check),
            Self::Math(_, a, b, _) | Self::Voronoi(a, b) => check(a) && check(b),
            Self::Mapping(v, _) | Self::Channel(v, _) | Self::Image(_, v, _) => check(v),
            Self::Combine(a, b, c) => check(a) && check(b) && check(c),
            Self::Checker(v, a, b, s) => check(v) && check(a) && check(b) && check(s),
            _ => false,
        }
    }

    /// Fold only operations whose result depends exclusively on their inputs.
    /// In particular a constant height or normal map can still depend on the
    /// surface frame. Never evaluate such nodes in a dummy frame.
    fn into_input(self) -> Input {
        let fixed = |arg: &Input| matches!(arg.as_ref(), Self::Constant(_));
        let pure = match &self {
            Self::Function(_, args, _) => args.iter().all(fixed),
            Self::Noise(noise) => noise.inputs.iter().all(fixed),
            Self::Math(_, a, b, _) | Self::Voronoi(a, b) => fixed(a) && fixed(b),
            Self::Mapping(v, _) | Self::Channel(v, _) => fixed(v),
            Self::BrickColor(v, args) => fixed(v) && args.iter().all(fixed),
            Self::Combine(a, b, c) => fixed(a) && fixed(b) && fixed(c),
            Self::Checker(a, b, c, d) => fixed(a) && fixed(b) && fixed(c) && fixed(d),
            _ => false,
        };
        if pure {
            let v = self.eval(&Context {
                surface: Surface::default(),
                path: RayInfo::default(),
                wo: ZERO,
                front: true,
                depth: 0,
            });
            if v.finite() {
                return constant(v);
            }
        }
        Arc::new(self)
    }
    #[inline]
    fn scalar(&self, c: &Context) -> f32 {
        match self {
            Self::Constant(v) => v.luminance(),
            _ => self.eval(c).luminance(),
        }
    }
    fn eval(&self, c: &Context) -> Vec3 {
        let h = c.surface;
        match self {
            Self::Constant(v) => *v,
            Self::Coord(v) => match v {
                Coord::Path(socket) => ONE * socket.read(c.path),
                Coord::Generated => h.generated,
                Coord::Facing => ONE * h.normal.dot(c.wo).abs(),
                Coord::Tangent => h.tangent,
                Coord::Geometric => h.geometric,
                Coord::Local => h.local,
                Coord::Position => h.p,
                Coord::Normal => h.normal,
                Coord::Uv => h.uv,
                Coord::Incoming => c.wo,
                Coord::Reflection => h.normal * (2. * h.normal.dot(c.wo)) - c.wo,
                Coord::Backface => ONE * (!c.front as u32 as f32),
                Coord::Depth => ONE * c.depth as f32,
                Coord::Camera => ONE * ((c.depth == 0 && c.path.shadow == 0.) as u32 as f32),
            },
            Self::Image(image, input, sampling) => {
                let p = input.eval(c);
                let uv = if sampling.env { spherical(p.unit()) } else { p };
                image.sample(uv, *sampling)
            }
            Self::Sky(sun, haze) => {
                let d = h.p.unit();
                let t = d.1.max(0.);
                let horizon = Vec3(0.62, 0.69, 0.78);
                let sky = horizon.mix(Vec3(0.08, 0.22, 0.55), t.powf(0.4));
                let glow = d.dot(*sun).clamp(0., 1.);
                let sky = sky
                    + Vec3(1., 0.78, 0.55) * (glow.powf(70. / haze) * 0.8 + glow.powf(4500.) * 9.);
                sky.mix(Vec3(0.15, 0.125, 0.105), (-d.1 * 12.).clamp(0., 1.))
            }
            Self::BrickColor(brick, colors) => {
                let [a, b, mortar] = colors.each_ref().map(|v| v.eval(c));
                let factors = brick.eval(c);
                a.mix(b, factors.0).mix(mortar, factors.1)
            }
            Self::Checker(v, a, b, scale) => {
                let q = ((v.eval(c) * scale.scalar(c) + ONE * 1e-6) * 0.999999).map(f32::floor);
                if (q.0 + q.1 + q.2).rem_euclid(2.) < 1. {
                    a.eval(c)
                } else {
                    b.eval(c)
                }
            }
            Self::Noise(noise) => noise.eval(c),
            Self::Voronoi(v, scale) => ONE * voronoi(v.eval(c) * scale.scalar(c)),
            Self::Mapping(v, m) => m.point(v.eval(c)),
            Self::Function(op, args, clamp) => {
                let [a, b, d] = args.each_ref().map(|arg| {
                    let v = arg.eval(c);
                    [v.0, v.1, v.2]
                });
                let [x, y, z] = op.eval(a, b, d);
                let v = Vec3(x, y, z);
                if *clamp { v.max(ZERO).min(ONE) } else { v }
            }
            Self::Math(op, a, b, clamp) => {
                let a = a.eval(c);
                let b = b.eval(c);
                let out = match op {
                    Math::Add => a + b,
                    Math::Subtract => a - b,
                    Math::Multiply => a * b,
                    Math::Scale => a * b.luminance(),
                    Math::Divide => Vec3(
                        ops::Scalar::div0(a.0, b.0),
                        ops::Scalar::div0(a.1, b.1),
                        ops::Scalar::div0(a.2, b.2),
                    ),
                    Math::Power => a.map(|x| ops::Scalar::safe_power(x, b.0)),
                    Math::Gamma => a.map(|x| {
                        if b.0 == 0. {
                            1.
                        } else if x > 0. {
                            x.powf(b.0)
                        } else {
                            x
                        }
                    }),
                    Math::Min => a.min(b),
                    Math::Max => a.max(b),
                    Math::Sin => a.map(f32::sin),
                    Math::Cos => a.map(f32::cos),
                    Math::Abs => a.map(f32::abs),
                    Math::Less => ONE * ((a.0 < b.0) as u32 as f32),
                    Math::Greater => ONE * ((a.0 > b.0) as u32 as f32),
                    Math::Dot => ONE * a.dot(b),
                    Math::Cross => a.cross(b),
                };
                if *clamp { out.max(ZERO).min(ONE) } else { out }
            }
            Self::Fresnel(ior) => {
                let ior = ior.scalar(c).max(1e-4);
                ONE * fresnel(
                    c.wo.dot(h.normal).abs().min(1.),
                    if c.front { 1. / ior } else { ior },
                )
            }
            Self::Bump(height, distance) => {
                let bitangent = h.normal.cross(h.tangent);
                let derivative = |axis: Vec3, uv_axis: Vec3| {
                    let (local, generated) = h.space.map_or((axis, axis), |(inverse, scale)| {
                        let local = inverse.vector(axis);
                        (local, local * scale)
                    });
                    let at = |t: f32| {
                        let mut q = *c;
                        q.surface.p += axis * t;
                        q.surface.local += local * t;
                        q.surface.generated += generated * t;
                        q.surface.uv += uv_axis * t;
                        height.scalar(&q)
                    };
                    (at(0.001) - at(-0.001)) / 0.002
                };
                let gradient =
                    h.tangent * derivative(h.tangent, X) + bitangent * derivative(bitangent, Y);
                (h.normal - gradient * distance.scalar(c)).unit()
            }
            Self::Normal(space, v, strength) => {
                let n = v.eval(c) * 2. - ONE;
                let mapped = match space {
                    NormalSpace::Tangent => {
                        let mirror = h.space.map_or(1., |(inv, _)| inv.determinant().signum());
                        let tangent = if c.front { h.tangent } else { -h.tangent };
                        tangent * n.0 + h.normal.cross(h.tangent) * (mirror * n.1) + h.normal * n.2
                    }
                    NormalSpace::World | NormalSpace::Object => {
                        let v = if matches!(space, NormalSpace::Object) {
                            h.space.map_or(n, |(inv, _)| inv.transpose_vector(n))
                        } else {
                            n
                        }
                        .unit();
                        if c.front { v } else { -v }
                    }
                };
                h.normal.mix(mapped, strength.scalar(c)).unit()
            }
            Self::Channel(v, i) => ONE * v.eval(c)[*i],
            Self::Combine(x, y, z) => Vec3(x.scalar(c), y.scalar(c), z.scalar(c)),
        }
    }
}
struct Sheen {
    color: Input,
    rough: Input,
    weight: Input,
}
enum Node {
    Sheen(Sheen),
    Toon(Input, Input, Input, bool),
    Metallic(Input, Input, Distribution, Option<(Input, Input)>),
    Holdout,
    Diffuse(Input, Input, bool),
    Glossy(Input, Input, Distribution, Option<(Input, Input)>),
    Glass(Input, Input, Input, Distribution, bool),
    Transparent(Input),
    Emission(Input, Input),
    Principled {
        anisotropy: Option<(Input, Input)>,
        base: Input,
        rough: Input,
        metal: Input,
        ior: Input,
        transmission: Input,
        alpha: Input,
        emission: Input,
        strength: Input,
        sheen: Option<Sheen>,
        coat_ior: Input,
        coat_tint: Input,
        spec_tint: Input,
        coat: Input,
        coat_roughness: Input,
        specular: Input,
        multi_ggx: bool,
    },
    Mix(Option<Input>, Box<Node>, Box<Node>),
}
impl Node {
    fn anisotropy(&self) -> Option<&(Input, Input)> {
        match self {
            Self::Metallic(_, _, _, pair)
            | Self::Glossy(_, _, _, pair)
            | Self::Principled {
                anisotropy: pair, ..
            } => pair.as_ref(),
            _ => None,
        }
    }
    fn lobes(&self) -> usize {
        match self {
            Self::Mix(_, a, b) => a.lobes() + b.lobes(),
            Self::Principled { sheen, .. } => 5 + usize::from(sheen.is_some()),
            Self::Emission(..) | Self::Holdout => 0,
            _ => 1,
        }
    }
    fn emissive(&self) -> bool {
        match self {
            Self::Mix(_, a, b) => a.emissive() || b.emissive(),
            Self::Principled {
                emission, strength, ..
            }
            | Self::Emission(emission, strength) => {
                !matches!(**emission,Value::Constant(v) if v==ZERO)
                    && !matches!(**strength,Value::Constant(v) if v.luminance()==0.)
            }
            _ => false,
        }
    }
    fn shade(&self, c: &Context, w: f32, out: &mut Closure) {
        if w <= 0. {
            return;
        }
        let (axis, aspect) = if let Some((strength, rotation)) = self.anisotropy()
            && let a = strength.scalar(c).clamp(-1., 1.)
            && a != 0.
        {
            let aspect = (1. - 0.9 * a.abs()).sqrt();
            let n = out.n;
            let mut t = (c.surface.tangent - n * n.dot(c.surface.tangent)).unit();
            if t == ZERO {
                t = n.tangent();
            }
            let (s, c) = (rotation.scalar(c) * TAU).sin_cos();
            (
                t * c + n.cross(t) * s,
                if a < 0. { 1. / aspect } else { aspect },
            )
        } else {
            (ZERO, 1.)
        };
        let micro = |r: &Input, model| Microfacet {
            axis,
            aspect,
            alpha: r.scalar(c).clamp(0., 1.).powi(2),
            model,
        };
        let glass = |ior: f32, mut m: Microfacet, refraction_only| {
            let ior = ior.max(0.001);
            if (ior - 1.).abs() < 1e-5 {
                m.alpha = 0.;
            }
            Kind::Glass {
                micro: m,
                eta: if c.front { 1. / ior } else { ior },
                refraction_only,
            }
        };
        match self {
            Self::Mix(f, a, b) => {
                let (x, y) = if let Some(f) = f {
                    let t = f.scalar(c).clamp(0., 1.);
                    (1. - t, t)
                } else {
                    (1., 1.)
                };
                a.shade(c, w * x, out);
                b.shade(c, w * y, out);
            }
            Self::Emission(color, strength) => {
                out.emission += color.eval(c) * (strength.scalar(c) * w)
            }
            Self::Holdout => out.holdout += w,
            Self::Sheen(s) => {
                let a = s.color.eval(c) * (s.weight.scalar(c).clamp(0., 1.) * w);
                out.albedo += a;
                out.add(
                    Kind::Sheen {
                        rough: s.rough.scalar(c).clamp(0.01, 1.),
                    },
                    a,
                );
            }
            Self::Toon(color, size, smooth, glossy) => {
                let a = color.eval(c) * w;
                out.albedo += a;
                out.add(
                    Kind::Toon {
                        size: size.scalar(c).clamp(0., 1.),
                        smooth: smooth.scalar(c).clamp(0., 1.),
                        glossy: *glossy,
                    },
                    a,
                );
            }
            Self::Metallic(color, r, dist, _) => {
                let f = color.eval(c).max(ZERO).min(ONE);
                out.albedo += f * w;
                out.add(
                    Kind::Glossy {
                        micro: micro(r, *dist),
                        f0: Some(f),
                        dielectric_eta: None,
                    },
                    ONE * w,
                );
            }
            Self::Transparent(color) => out.add(Kind::Transparent, color.eval(c) * w),
            Self::Diffuse(color, rough, transmit) => {
                let a = color.eval(c) * w;
                out.albedo += a;
                out.add(
                    Kind::Diffuse {
                        rough: rough.scalar(c).clamp(0., 1.),
                        transmit: *transmit,
                    },
                    a,
                );
            }
            Self::Glossy(color, r, dist, _) => {
                let a = color.eval(c) * w;
                out.albedo += a;
                out.add(
                    Kind::Glossy {
                        micro: micro(r, *dist),
                        f0: None,
                        dielectric_eta: None,
                    },
                    a,
                );
            }
            Self::Glass(color, r, ior, dist, refract) => {
                let a = color.eval(c) * w;
                out.albedo += a;
                out.add(glass(ior.scalar(c), micro(r, *dist), *refract), a);
            }
            Self::Principled {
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
                let alpha = alpha.scalar(c).clamp(0., 1.);
                if alpha < 1. {
                    out.add(Kind::Transparent, ONE * (w * (1. - alpha)));
                    if alpha == 0. {
                        return;
                    }
                }
                let w = w * alpha;
                let base = base.eval(c).max(ZERO);
                let metal = metal.scalar(c).clamp(0., 1.);
                let trans = transmission.scalar(c).clamp(0., 1.);
                let ior = ior.scalar(c).max(0.001);
                let f0 =
                    (((ior - 1.) / (ior + 1.)).powi(2) * 2. * specular.scalar(c)).clamp(0., 1.);
                let coat = coat.scalar(c).clamp(0., 1.);
                let m = micro(rough, Distribution::Ggx);
                let energy = w * strength.scalar(c);
                if energy != 0. {
                    out.emission += emission.eval(c) * energy;
                }
                out.albedo += base * w;
                if let Some(s) = sheen {
                    let tint = s.color.eval(c) * (s.weight.scalar(c).clamp(0., 1.) * w);
                    out.add(
                        Kind::Sheen {
                            rough: s.rough.scalar(c).clamp(0.01, 1.),
                        },
                        tint,
                    );
                }
                let w = if coat > 0. {
                    let index = coat_ior.scalar(c).max(1.);
                    let coat_f0 = ((index - 1.) / (index + 1.)).powi(2);
                    out.add(
                        Kind::Glossy {
                            micro: micro(coat_roughness, Distribution::Ggx),
                            f0: Some(ONE * coat_f0),
                            dielectric_eta: Some(1. / index),
                        },
                        coat_tint.eval(c) * (coat * w),
                    );
                    w * (1. - coat * coat_f0)
                } else {
                    w
                };
                let opaque = (1. - metal) * (1. - trans);
                let [falloff, scale, darkening, integral] =
                    ggx::lookup(m.alpha.sqrt(), c.surface.normal.dot(c.wo), f0);
                let (scale, darkening) = if *multi_ggx {
                    (scale, darkening)
                } else {
                    (1., 1.)
                };
                let tint = spec_tint.eval(c).max(ZERO);
                let layer = (tint * f0).min(ONE).mix(ONE, falloff).peak() * darkening;
                out.add(
                    Kind::Diffuse {
                        rough: 0.,
                        transmit: false,
                    },
                    base * (opaque * (1. - layer) * w),
                );
                let dielectric = if f0 > 0. { opaque * scale } else { 0. };
                out.sky_response = base * (1. - layer) + ONE * (dielectric * integral);
                if dielectric + metal > 0. {
                    let spec = ((tint * f0).min(ONE) * dielectric + base.min(ONE) * metal)
                        / (dielectric + metal);
                    let r = f0.sqrt();
                    let eta = ((1. - r) / (1. + r)).max(1e-5);
                    out.add(
                        Kind::Glossy {
                            micro: m,
                            f0: Some(spec),
                            dielectric_eta: (metal == 0.).then_some(if ior < 1. {
                                1. / eta
                            } else {
                                eta
                            }),
                        },
                        ONE * ((dielectric + metal) * w),
                    );
                }
                if trans > 0. && metal < 1. {
                    out.add(
                        glass(ior, m, false),
                        base.min(ONE) * ((1. - metal) * trans * w),
                    );
                }
            }
        }
    }
}

/// A compiled material. Node names and socket lookups are resolved at load time.
pub struct Shader {
    displacement: Option<(Input, f32, f32)>,
    root: Node,
    normal: Option<Input>,
    pub medium: Medium,
    volume: Vec<Volume>,
}

struct Volume {
    emit: bool,
    density: Input,
    color: Input,
    scatter: bool,
    g: Input,
    absorption: Input,
}
impl Volume {
    fn apply(&self, c: &Context, m: &mut Medium) {
        let d = self.density.scalar(c).max(0.);
        if self.emit {
            m.emission += self.color.eval(c).max(ZERO) * d;
            return;
        }
        let col = self.color.eval(c).min(ONE).max(ZERO);
        if self.scatter {
            if d > 0. {
                let f = d / (d + m.scattering);
                m.albedo = m.albedo.mix(col, f);
                m.anisotropy += f * (self.g.scalar(c).clamp(-0.99, 0.99) - m.anisotropy);
                m.scattering += d;
            }
            m.absorption += self.absorption.eval(c).max(ZERO);
        } else {
            m.absorption += (ONE - col) * d;
        }
    }
}
impl Shader {
    pub(crate) fn transparent_shadow(&self) -> bool {
        fn passes(node: &Node) -> bool {
            match node {
                Node::Transparent(_) => true,
                Node::Principled { alpha, .. } => !matches!(**alpha,Value::Constant(v) if v==ONE),
                Node::Mix(_, a, b) => passes(a) || passes(b),
                _ => false,
            }
        }
        passes(&self.root)
    }
    pub(crate) fn heterogeneous(&self) -> bool {
        !self.volume.is_empty()
    }
    pub(crate) fn has_medium(&self) -> bool {
        self.medium.active() || self.heterogeneous()
    }
    pub(crate) fn medium_at(&self, p: Vec3, local: Vec3, generated: Vec3) -> Medium {
        let c = Context {
            surface: Surface {
                p,
                local,
                generated,
                ..Surface::default()
            },
            wo: ZERO,
            front: true,
            depth: 0,
            path: RayInfo::default(),
        };
        let mut m = self.medium;
        for node in &self.volume {
            node.apply(&c, &mut m);
        }
        m
    }
    pub(crate) fn displaced(&self) -> bool {
        self.displacement.is_some()
    }
    pub(crate) fn height(&self, surface: Surface) -> f32 {
        let Some((value, scale, mid)) = &self.displacement else {
            return 0.;
        };
        let context = Context {
            surface,
            wo: surface.normal,
            front: true,
            depth: 0,
            path: RayInfo::default(),
        };
        (value.scalar(&context) - mid) * scale
    }
    fn new(root: Node) -> Self {
        Self {
            root,
            normal: None,
            displacement: None,
            medium: Medium::default(),
            volume: vec![],
        }
    }
    pub fn diffuse(color: Vec3) -> Self {
        Self::new(Node::Diffuse(constant(color), constant(ZERO), false))
    }
    pub fn emission(radiance: Vec3) -> Self {
        Self::new(Node::Emission(constant(radiance), constant(ONE)))
    }
    pub fn glass(color: Vec3, ior: f32, roughness: f32) -> Self {
        Self::new(Node::Glass(
            constant(color),
            constant(ONE * roughness),
            constant(ONE * ior),
            Distribution::Ggx,
            false,
        ))
    }
    pub fn glossy(color: Vec3, roughness: f32) -> Self {
        Self::new(Node::Glossy(
            constant(color),
            constant(ONE * roughness),
            Distribution::Ggx,
            None,
        ))
    }
    pub(crate) fn constant_emission(&self) -> Option<Vec3> {
        if let Node::Emission(color, strength) = &self.root
            && let (Value::Constant(c), Value::Constant(k)) = (&**color, &**strength)
        {
            Some((*c * k.luminance()).max(ZERO))
        } else {
            None
        }
    }
    pub(crate) fn emitted(&self, h: Surface, wo: Vec3, depth: u32) -> Vec3 {
        if let Some(color) = self.constant_emission() {
            return color;
        }
        if let Node::Emission(color, strength) = &self.root {
            let front = h.geometric.dot(wo) >= 0.;
            let surface = if front {
                h
            } else {
                Surface {
                    normal: -h.normal,
                    ..h
                }
            };
            let context = Context {
                surface,
                wo,
                depth,
                front,
                path: RayInfo::default(),
            };
            return (color.eval(&context) * strength.scalar(&context)).max(ZERO);
        }
        self.evaluate(h, wo, depth).emission.max(ZERO)
    }
    pub(crate) fn emission_only(&self) -> bool {
        matches!(self.root, Node::Emission(..)) && self.normal.is_none()
    }
    // The preintegrated GGX response applies only to opaque isotropic
    // dielectrics with untinted Fresnel and no additional layers.
    pub(crate) fn simple_dielectric(&self) -> bool {
        let Node::Principled {
            metal,
            transmission,
            alpha,
            sheen,
            coat,
            spec_tint,
            ior,
            anisotropy,
            ..
        } = &self.root
        else {
            return false;
        };
        let zero = |x: &Input| matches!(**x,Value::Constant(v) if v==ZERO);
        self.normal.is_none()
            && !self.emissive()
            && !self.has_medium()
            && zero(metal)
            && zero(transmission)
            && zero(coat)
            && sheen.is_none()
            && anisotropy.as_ref().is_none_or(|(a, _)| zero(a))
            && matches!(**ior,Value::Constant(v) if v.luminance()>=1.)
            && matches!(**alpha,Value::Constant(v) if v==ONE)
            && matches!(**spec_tint,Value::Constant(v) if v==ONE)
    }
    fn lambertian(&self) -> bool {
        matches!(&self.root, Node::Diffuse(_,rough,_) if matches!(&**rough, Value::Constant(r) if *r == ZERO))
    }
    pub(crate) fn coordinate_emission(&self) -> bool {
        let mut budget = 256;
        self.emission_only()
            && matches!(&self.root, Node::Emission(color, strength)
            if color.coordinates_only(&mut budget) && strength.coordinates_only(&mut budget))
    }
    pub(crate) fn camera_emission(&self, surface: Surface) -> Vec3 {
        let Node::Emission(color, strength) = &self.root else {
            unreachable!()
        };
        let c = Context {
            surface,
            path: RayInfo::default(),
            wo: ZERO,
            front: true,
            depth: 0,
        };
        color.eval(&c) * strength.scalar(&c)
    }
    pub(crate) fn emissive(&self) -> bool {
        self.root.emissive()
    }
    pub(crate) fn evaluate(&self, h: Surface, wo: Vec3, depth: u32) -> Closure {
        self.evaluate_path(h, wo, depth, RayInfo::default())
    }
    pub(crate) fn evaluate_path(
        &self,
        h: Surface,
        wo: Vec3,
        depth: u32,
        path: RayInfo<f32>,
    ) -> Closure {
        let mut out = Closure::new(h.normal);
        self.shade_into(h, wo, depth, path, &mut out);
        out
    }
    pub(crate) fn shade_into(
        &self,
        mut h: Surface,
        wo: Vec3,
        depth: u32,
        path: RayInfo<f32>,
        out: &mut Closure,
    ) {
        let front = h.geometric.dot(wo) >= 0.;
        if !front {
            h.normal = -h.normal;
        }
        let c = Context {
            surface: h,
            wo,
            front,
            depth,
            path,
        };
        let mut n = self.normal.as_ref().map_or(h.normal, |v| v.eval(&c).unit());
        let ng = if front { h.geometric } else { -h.geometric };
        if n.dot(wo) <= 0. && (n == ZERO || self.normal.is_none() || !self.lambertian()) {
            n = ng;
        }
        out.reset(n, ng);
        if self.normal.is_some() && n != h.normal {
            out.smooth_normal = Some(h.normal);
        }
        self.root.shade(&c, 1., out);
    }
    pub(crate) fn background(&self, d: Vec3, depth: u32) -> Vec3 {
        self.background_path(d, depth, RayInfo::default())
    }
    pub(crate) fn background_path(&self, d: Vec3, depth: u32, path: RayInfo<f32>) -> Vec3 {
        if let Some(color) = self.constant_emission() {
            return color;
        }
        self.evaluate_path(
            Surface {
                p: d,
                local: d,
                generated: d,
                normal: -d,
                geometric: -d,
                uv: spherical(d),
                ..Surface::default()
            },
            -d,
            depth,
            path,
        )
        .emission
        .max(ZERO)
    }
}
