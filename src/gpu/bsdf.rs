use super::{ir::*, sampling::*};
use crate::{ONE, ZERO};
use std::f32::consts::{PI, TAU};
pub const DIFFUSE: u32 = 0;
pub const TRANSLUCENT: u32 = 1;
pub const GLOSSY: u32 = 2;
pub const SCHLICK: u32 = 3;
pub const GLASS: u32 = 4;
pub const REFRACT: u32 = 5;
pub const PASS: u32 = 6;
pub const SHEEN: u32 = 7;
pub const TOON: u32 = 8;
pub const TOON_GLOSSY: u32 = 9;

pub fn fresnel<'a>(cos: E<'a>, eta: E<'a>) -> E<'a> {
    let k = cos.k;
    let a = k.f(1.) - eta.sq() * (k.f(1.) - cos.sq());
    let t = a.max(k.f(0.)).sqrt();
    let ratio = |x: E<'a>, y: E<'a>| ((x - y) / (x + y).max(k.f(1e-20))).sq();
    let r = (ratio(eta * cos, t) + ratio(cos, eta * t)) * k.f(0.5);
    eta.eq(k.f(1.))
        .select(k.f(0.), a.le(k.f(0.)).select(k.f(1.), r))
}
pub struct Bsdf<'a> {
    pub holdout: E<'a>,
    pub anisotropy: Option<(E<'a>, E<'a>, E<'a>)>,
    pub kind: E<'a>,
    pub color: E<'a>,
    pub n: E<'a>,
    pub smooth_normal: Option<E<'a>>,
    pub f0: E<'a>,
    pub alpha: E<'a>,
    pub eta: E<'a>,
    pub beckmann: E<'a>,
    pub albedo: E<'a>,
    pub emission: E<'a>,
}
pub struct Bounce<'a> {
    pub d: E<'a>,
    pub weight: E<'a>,
    pub pdf: E<'a>,
}
impl<'a> Bsdf<'a> {
    fn glass(&self) -> E<'a> {
        let k = self.n.k;
        self.kind.eq(k.u(GLASS)).or(self.kind.eq(k.u(REFRACT)))
    }
    pub fn diffuse(&self) -> E<'a> {
        let k = self.n.k;
        self.kind
            .le(k.u(TRANSLUCENT))
            .or(self.kind.eq(k.u(TOON)))
            .or(self.kind.eq(k.u(SHEEN)))
    }
    fn cosine_sampled(&self) -> E<'a> {
        self.diffuse().or(self.kind.eq(self.n.k.u(TOON_GLOSSY)))
    }
    pub fn pass(&self) -> E<'a> {
        self.kind.eq(self.n.k.u(PASS))
    }
    pub fn allows(&self, through: E<'a>, wi: E<'a>) -> E<'a> {
        let transmit = self.kind.eq(self.n.k.u(TRANSLUCENT)).or(self.pass());
        // Glass has both lobes. A perturbed normal must agree with the
        // geometric normal about which side the sampled ray enters.
        let below = self.n.dot(wi).lt(self.n.k.f(0.));
        self.glass().select(
            through.select(below, below.not()),
            through.select(transmit, transmit.not()),
        )
    }
    pub fn continuous(&self) -> E<'a> {
        self.cosine_sampled()
            .or(self.alpha.ge(self.n.k.f(0.001)).and(self.pass().not()))
    }
    fn reflection(&self, cos: E<'a>) -> E<'a> {
        let k = cos.k;
        let f = fresnel(cos, self.eta);
        let glass = self
            .kind
            .eq(k.u(REFRACT))
            .and(f.lt(k.f(1.)))
            .select(k.f(0.), f);
        let one = k.f(1.);
        let f0 = ((one - self.eta) / (one + self.eta)).sq();
        let curve = ((f - f0) / (one - f0).max(k.f(1e-8))).clamp(0., 1.);
        let schlick = self.f0.mix(
            k.v(ONE),
            self.eta
                .eq(one)
                .select((one - cos).max(k.f(0.)).pow(k.f(5.)), curve),
        );
        self.glass().select(
            glass.splat(),
            self.kind.eq(k.u(SCHLICK)).select(schlick, k.v(ONE)),
        )
    }
    fn g1(&self, c: E<'a>, w: E<'a>) -> E<'a> {
        let k = c.k;
        let projected = if let Some((a, x, y)) = self.anisotropy {
            (w.dot(x) / a).sq() + (w.dot(y) * a).sq()
        } else {
            (k.f(1.) - c.sq()).max(k.f(0.))
        };
        let t = self.alpha * projected.sqrt() / c.max(k.f(1e-12));
        let ggx = k.f(2.) / (k.f(1.) + (k.f(1.) + t.sq()).sqrt());
        let beckmann = t.lt(k.f(0.625)).select(
            k.f(1.),
            (k.f(3.535) * t + k.f(2.181)) / (t.sq() + k.f(2.276) * t + k.f(2.577)),
        );
        self.beckmann.select(beckmann, ggx)
    }
    // Both light and BSDF sampling condition on the same randomly chosen lobe.
    // Its inverse selection probability is already included in color.
    pub fn eval(&self, wo: E<'a>, wi: E<'a>) -> (E<'a>, E<'a>) {
        let k = wo.k;
        let n = self.n;
        let no = n.dot(wo).max(k.f(1e-10));
        let ni = n.dot(wi);
        let reflect = ni.gt(k.f(0.));
        let f = k.v(ZERO).var();
        let pdf = k.f(0.).var();
        k.branch(
            self.cosine_sampled(),
            || {
                let valid = reflect.select(
                    self.kind.eq(k.u(TRANSLUCENT)).not(),
                    self.kind.eq(k.u(TRANSLUCENT)),
                );
                let density = valid.select(ni.abs() / k.f(PI), k.f(0.));
                let s = self.alpha;
                let a = k.f(1.) - k.f(0.5) * s / (s + k.f(0.33));
                let b = k.f(0.45) * s / (s + k.f(0.09));
                let correction = (wi.dot(wo) - no * ni).max(k.f(0.)) / no.max(ni.abs());
                let response = (density * (a + b * correction)).var();
                if let Some(ns) = self.smooth_normal {
                    let i = ns.dot(wi);
                    let d = ns.dot(n);
                    let alpha2 =
                        (k.f(0.125) * (k.f(1.) / d.sq().max(k.f(1e-12)) - k.f(1.))).clamp(0., 1.);
                    let slope = (k.f(1.) / i.sq().max(k.f(1e-12)) - k.f(1.)).max(k.f(0.));
                    let shadow = k.f(2.) / (k.f(1.) + (k.f(1.) + alpha2 * slope).sqrt());
                    let valid_side = (i * d * ni).ge(k.f(0.)).and(i.abs().ge(k.f(1e-6)));
                    let apply = self
                        .kind
                        .le(k.u(TRANSLUCENT))
                        .and((ns - n).dot(ns - n).gt(k.f(0.)));
                    response.set(
                        response.get() * apply.select(valid_side.select(shadow, k.f(0.)), k.f(1.)),
                    );
                }
                k.when(self.kind.eq(k.u(SHEEN)).and(valid), || {
                    let nh = (wi + wo).unit().dot(n);
                    let inv = k.f(1.) / s.max(k.f(0.01));
                    let d = (k.f(2.) + inv) * (k.f(1.) - nh.sq()).max(k.f(0.)).pow(k.f(0.5) * inv)
                        / k.f(TAU);
                    response.set(ni * d * k.f(0.25) / (no + ni - no * ni).max(k.f(1e-8)));
                });
                k.when(self.kind.ge(k.u(TOON)).and(valid), || {
                    let cos = self
                        .kind
                        .eq(k.u(TOON_GLOSSY))
                        .select(k.f(2.) * no * ni - wo.dot(wi), ni);
                    let angle = cos.clamp(-1., 1.).math(spirv::GlslStd450Op::Acos) * k.f(2. / PI);
                    let smooth = self.f0.x();
                    let mask = k.f(1.) - ((angle - s) / smooth.max(k.f(1e-6))).clamp(0., 1.);
                    let scale =
                        k.f(2.) * (k.f(1.) - ((s + smooth).min(k.f(1.)) * k.f(PI * 0.5)).cos());
                    response.set(mask / (k.f(PI) * scale.max(k.f(1e-6))));
                });
                f.set(self.color * response.get());
                pdf.set(density);
            },
            || {
                let sum = reflect.select(wo + wi, wo * self.eta + wi);
                let half = sum.unit();
                let h = half.dot(n).lt(k.f(0.)).select(-half, half);
                let oh = wo.dot(h).min(k.f(1.));
                let nh = h.dot(n).min(k.f(1.));
                let valid = oh
                    .gt(k.f(0.))
                    .and(nh.gt(k.f(0.)))
                    .and(self.continuous())
                    .and(reflect.or(self.glass().and(wi.dot(h).lt(k.f(0.)))));
                k.when(valid, || {
                    let jac =
                        reflect.select(k.f(0.25) / oh, -wi.dot(h) / sum.dot(sum).max(k.f(1e-20)));
                    let a = self.alpha.sq();
                    let c = nh.sq();
                    let slope = if let Some((aspect, x, y)) = self.anisotropy {
                        (h.dot(x) * aspect).sq() + (h.dot(y) / aspect).sq()
                    } else {
                        k.f(1.) - c
                    };
                    let ggx = a / (k.f(PI) * (slope + a * c).sq());
                    let beck = (-slope / (c * a).max(k.f(1e-24))).exp()
                        / (k.f(PI) * a * c.sq()).max(k.f(1e-24));
                    let d = self.beckmann.select(beck, ggx);
                    let visible = d * self.g1(no, wo) * oh / no;
                    let r = self.reflection(oh);
                    let ratio = reflect.select(r, k.v(ONE) - r);
                    let scale = reflect.select(k.f(1.), self.eta.sq());
                    let g = self.g1(ni.abs(), wi);
                    let masking = g / (g + self.g1(no, wo) * (k.f(1.) - g)).max(k.f(1e-12));
                    f.set(self.color * ratio * (visible * masking * jac * scale));
                    pdf.set(
                        self.glass().select(ratio.x(), k.f(1.))
                            * self.beckmann.select(d * nh, visible)
                            * jac,
                    );
                });
            },
        );
        (f.get(), pdf.get())
    }
    fn micro_normal(&self, wo: E<'a>, rng: &Rng<'a>, disk: (E<'a>, E<'a>)) -> E<'a> {
        let n = self.n;
        let k = n.k;
        let a = self.alpha;
        let (aspect, x, y) = self.anisotropy.unwrap_or_else(|| {
            let (x, y) = frame(n);
            (k.f(1.), x, y)
        });
        let (ax, ay) = (a / aspect, a * aspect);
        let v = k.xyz(wo.dot(x) * ax, wo.dot(y) * ay, wo.dot(n)).unit();
        let t = v
            .z()
            .lt(k.f(0.99999))
            .select(k.v(crate::Z).cross(v).unit(), k.v(crate::X));
        let (u, w) = disk;
        let w = (k.f(1.) - u.sq())
            .max(k.f(0.))
            .sqrt()
            .mix(w, (k.f(1.) + v.z()) * k.f(0.5));
        let h = t * u + v.cross(t) * w + v * (k.f(1.) - u.sq() - w.sq()).max(k.f(0.)).sqrt();
        let ggx = (x * (ax * h.x()) + y * (ay * h.y()) + n * h.z().max(k.f(0.))).unit();
        let r = (-(k.f(1.) - rng.next()).ln()).sqrt();
        let phi = rng.next() * k.f(TAU);
        let beck = (x * (r * ax * phi.cos()) + y * (r * ay * phi.sin()) + n).unit();
        a.lt(k.f(0.001)).select(n, self.beckmann.select(beck, ggx))
    }
    pub fn sample(&self, wo: E<'a>, rng: &Rng<'a>, direct: Option<(u32, E<'a>)>) -> Bounce<'a> {
        let n = self.n;
        let k = n.k;
        let d = (-wo).var();
        let weight = self.color.var();
        let pdf = k.f(0.).var();
        k.when(self.pass().not(), || {
            let disk = if let Some((table, depth)) = direct {
                let r = rng.direct(table, depth, 4).sqrt();
                let phi = rng.direct(table, depth, 5) * k.f(TAU);
                (r * phi.cos(), r * phi.sin())
            } else {
                rng.disk()
            };
            let valid = k.u(1).eq(k.u(1)).var();
            k.branch(
                self.cosine_sampled(),
                || {
                    let (x, y) = disk;
                    let z = (k.f(1.) - x * x - y * y).max(k.f(0.)).sqrt();
                    d.set(rotate(
                        k.xyz(x, y, z),
                        self.kind.eq(k.u(TRANSLUCENT)).select(-n, n),
                    ));
                },
                || {
                    let h = self.micro_normal(wo, rng, disk);
                    let cos = wo.dot(h).min(k.f(1.));
                    let r = self.reflection(cos);
                    let transmit = self.glass().and(rng.next().ge(r.x()));
                    let t = k.f(1.) - self.eta.sq() * (k.f(1.) - cos.sq());
                    let refracted =
                        (h * (self.eta * cos - t.max(k.f(0.)).sqrt()) - wo * self.eta).unit();
                    d.set(transmit.select(refracted, (h * (k.f(2.) * cos) - wo).unit()));
                    let nd = d.get().dot(n);
                    valid.set(
                        cos.gt(k.f(0.)).and(
                            transmit.select(nd.lt(k.f(0.)).and(t.gt(k.f(0.))), nd.gt(k.f(0.))),
                        ),
                    );
                    weight.set(
                        self.color
                            * transmit
                                .select(self.eta.sq().splat(), self.glass().select(k.v(ONE), r)),
                    );
                },
            );
            k.when(self.continuous(), || {
                let (f, p) = self.eval(wo, d.get());
                pdf.set(p);
                weight.set(f / p.max(k.f(1e-20)));
            });
            weight.set(valid.get().select(weight.get(), k.v(ZERO)));
        });
        Bounce {
            d: d.get(),
            weight: weight.get(),
            pdf: pdf.get(),
        }
    }
}
