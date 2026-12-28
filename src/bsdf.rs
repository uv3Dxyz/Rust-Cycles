use crate::{math::*, sampling::*};
use std::f32::consts::{PI, TAU};

pub(crate) fn fresnel(cos: f32, eta: f32) -> f32 {
    if eta == 1. {
        return 0.;
    }
    let k = 1. - eta * eta * (1. - cos * cos);
    if k <= 0. {
        return 1.;
    }
    let t = k.sqrt();
    let s = (eta * cos - t) / (eta * cos + t);
    let p = (cos - eta * t) / (cos + eta * t);
    (s * s + p * p) * 0.5
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum Distribution {
    #[default]
    Ggx,
    Beckmann,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Microfacet {
    pub alpha: f32,
    pub model: Distribution,
    pub axis: Vec3,
    pub aspect: f32,
}
impl Microfacet {
    fn d(self, cos: f32, h: Vec3, n: Vec3) -> f32 {
        if cos <= 0. {
            return 0.;
        }
        let a2 = self.alpha * self.alpha;
        let c2 = cos * cos;
        let slope = if self.aspect == 1. {
            1. - c2
        } else {
            (h.dot(self.axis) * self.aspect).powi(2)
                + (h.dot(n.cross(self.axis)) / self.aspect).powi(2)
        };
        match self.model {
            Distribution::Ggx => a2 / (PI * (slope + a2 * c2).powi(2)),
            Distribution::Beckmann => (-slope / (c2 * a2)).exp() / (PI * a2 * c2 * c2).max(1e-30),
        }
    }
    fn g1(self, cos: f32, w: Vec3, n: Vec3) -> f32 {
        if cos <= 0. {
            return 0.;
        }
        let projected = if self.aspect == 1. {
            (1. - cos * cos).max(0.)
        } else {
            (w.dot(self.axis) / self.aspect).powi(2)
                + (w.dot(n.cross(self.axis)) * self.aspect).powi(2)
        };
        match self.model {
            Distribution::Ggx => {
                let root = (cos * cos + self.alpha * self.alpha * projected).sqrt();
                2. * cos / (cos + root)
            }
            Distribution::Beckmann => {
                let tan = self.alpha * projected.sqrt() / cos;
                if tan < 0.625 {
                    1.
                } else {
                    let a = 1. / tan;
                    (3.535 * a + 2.181 * a * a) / (1. + 2.276 * a + 2.577 * a * a)
                }
            }
        }
    }
    // Height-correlated Smith G2 divided by the visible normal sampler's G1.
    fn visibility_ratio(self, no: f32, wo: Vec3, ni: f32, wi: Vec3, n: Vec3) -> f32 {
        let g = self.g1(ni, wi, n);
        g / (g + self.g1(no, wo, n) * (1. - g)).max(1e-12)
    }
    fn sample(self, n: Vec3, wo: Vec3, s: &mut Sampler, primary: bool) -> Vec3 {
        if self.alpha < 0.001 {
            return n;
        }
        let x = if self.aspect == 1. {
            n.tangent()
        } else {
            self.axis
        };
        let y = n.cross(x);
        let ax = self.alpha / self.aspect;
        let ay = self.alpha * self.aspect;
        match self.model {
            Distribution::Beckmann => {
                let r = (-(1. - s.uniform()).ln()).sqrt();
                let (sin, cos) = (TAU * s.uniform()).sin_cos();
                (x * (r * ax * cos) + y * (r * ay * sin) + n).unit()
            }
            Distribution::Ggx => {
                // Sample the projected visible hemisphere in stretched tangent space.
                let v = Vec3(wo.dot(x) * ax, wo.dot(y) * ay, wo.dot(n)).unit();
                let t = if v.2 < 0.99999 { Z.cross(v).unit() } else { X };
                let (u, w) = s.scatter_disk(primary);
                let blend = 0.5 * (1. + v.2);
                let w = (1. - blend) * (1. - u * u).max(0.).sqrt() + blend * w;
                let h = t * u + v.cross(t) * w + v * (1. - u * u - w * w).max(0.).sqrt();
                (x * (ax * h.0) + y * (ay * h.1) + n * h.2.max(0.)).unit()
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Sheen {
        rough: f32,
    },
    Toon {
        size: f32,
        smooth: f32,
        glossy: bool,
    },
    Diffuse {
        rough: f32,
        transmit: bool,
    },
    Glossy {
        micro: Microfacet,
        f0: Option<Vec3>,
        dielectric_eta: Option<f32>,
    },
    Glass {
        micro: Microfacet,
        eta: f32,
        refraction_only: bool,
    },
    Transparent,
}
#[derive(Clone, Copy)]
struct Lobe {
    kind: Kind,
    color: Vec3,
    weight: f32,
}
impl Kind {
    fn allows(self, through: bool) -> bool {
        match self {
            Self::Glass { .. } => true,
            Self::Diffuse { transmit, .. } => transmit == through,
            Self::Transparent => through,
            _ => !through,
        }
    }
    fn reflection(self, cos: f32) -> Vec3 {
        match self {
            Self::Glossy {
                f0: Some(f0),
                dielectric_eta,
                ..
            } => {
                let t = if let Some(eta) = dielectric_eta {
                    let f = ((1. - eta) / (1. + eta)).powi(2);
                    ((fresnel(cos, eta) - f) / (1. - f).max(1e-8)).clamp(0., 1.)
                } else {
                    (1. - cos).powi(5)
                };
                f0.mix(ONE, t)
            }
            Self::Glass {
                eta,
                refraction_only,
                ..
            } => {
                let f = fresnel(cos, eta);
                Vec3::splat(if refraction_only && f < 1. { 0. } else { f })
            }
            _ => ONE,
        }
    }
    // Returns f * |cos(theta_i)| and the corresponding solid-angle density.
    fn eval(self, n: Vec3, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        let no = n.dot(wo);
        let ni = n.dot(wi);
        if ni == 0. || (no <= 0. && !matches!(self, Self::Diffuse { rough: 0., .. })) {
            return (ZERO, 0.);
        }
        let micro = match self {
            Self::Transparent => return (ZERO, 0.),
            Self::Sheen { rough } => {
                if ni <= 0. {
                    return (ZERO, 0.);
                }
                // Charlie distribution and Neubelt visibility, sampled with
                // the same cosine hemisphere density used for diffuse.
                let nh = (wi + wo).unit().dot(n);
                let inv = 1. / rough.max(0.01);
                let d = (2. + inv) * (1. - nh * nh).max(0.).powf(0.5 * inv) / (2. * PI);
                let visibility = 0.25 / (no + ni - no * ni).max(1e-8);
                return (ONE * (ni * d * visibility), ni / PI);
            }
            Self::Toon {
                size,
                smooth,
                glossy,
            } => {
                if ni <= 0. {
                    return (ZERO, 0.);
                }
                let cos = if glossy {
                    2. * no * ni - wo.dot(wi)
                } else {
                    ni
                };
                let angle = cos.clamp(-1., 1.).acos() * (2. / PI);
                let mask = 1. - ((angle - size) / smooth.max(1e-6)).clamp(0., 1.);
                let scale = 2. * (1. - ((size + smooth).min(1.) * PI * 0.5).cos());
                return (ONE * (mask / (PI * scale.max(1e-6))), ni / PI);
            }
            Self::Diffuse { rough, transmit } => {
                if (ni < 0.) != transmit {
                    return (ZERO, 0.);
                }
                let pdf = ni.abs() / PI;
                if rough == 0. {
                    return (ONE * pdf, pdf);
                }
                let sigma = rough * rough;
                let a = 1. - 0.5 * sigma / (sigma + 0.33);
                let b = 0.45 * sigma / (sigma + 0.09);
                let correction = (wi.dot(wo) - no * ni).max(0.) / no.max(ni.abs());
                return (ONE * (pdf * (a + b * correction)), pdf);
            }
            Self::Glossy { micro, .. } | Self::Glass { micro, .. } => micro,
        };
        if micro.alpha < 0.001 {
            return (ZERO, 0.);
        }
        let (h, jacobian, scale) = if ni > 0. {
            let h = (wo + wi).unit();
            (h, 0.25 / wo.dot(h), 1.)
        } else if let Self::Glass { eta, .. } = self {
            let sum = wo * eta + wi;
            let h = sum.unit() * sum.dot(n).signum();
            if wi.dot(h) >= 0. {
                return (ZERO, 0.);
            }
            (h, -wi.dot(h) / sum.dot(sum), eta * eta)
        } else {
            return (ZERO, 0.);
        };
        let nh = n.dot(h).min(1.);
        let oh = wo.dot(h).min(1.);
        if oh <= 0. || nh <= 0. {
            return (ZERO, 0.);
        }
        let d = micro.d(nh, h, n);
        let visible = d * micro.g1(no, wo, n) * oh / no;
        let pdf_h = match micro.model {
            Distribution::Ggx => visible,
            Distribution::Beckmann => d * nh,
        };
        let r = self.reflection(oh);
        let f = if ni > 0. { r } else { ONE - r };
        let prob = if matches!(self, Self::Glass { .. }) {
            f.0
        } else {
            1.
        };
        (
            f * (visible * micro.visibility_ratio(no, wo, ni.abs(), wi, n) * jacobian * scale),
            prob * pdf_h * jacobian,
        )
    }
}

pub(crate) struct Bounce {
    pub wi: Vec3,
    pub weight: Vec3,
    pub pdf: f32,
    pub transparent: bool,
    pub diffuse: bool,
}
pub(crate) const MAX_LOBES: usize = 16;
pub(crate) struct Closure {
    pub holdout: f32,
    lobes: [Lobe; MAX_LOBES],
    len: usize,
    sum: f32,
    pub emission: Vec3,
    pub albedo: Vec3,
    pub transparent: Vec3,
    pub n: Vec3,
    pub smooth_normal: Option<Vec3>,
    pub sky_response: Vec3,
    ng: Vec3,
}
impl Closure {
    pub fn new(n: Vec3) -> Self {
        Self {
            lobes: [Lobe {
                kind: Kind::Transparent,
                color: ZERO,
                weight: 0.,
            }; MAX_LOBES],
            len: 0,
            sum: 0.,
            emission: ZERO,
            holdout: 0.,
            albedo: ZERO,
            transparent: ZERO,
            n,
            smooth_normal: None,
            sky_response: ZERO,
            ng: n,
        }
    }
    // Only lobes below len are live. Reuse this storage across paths and
    // bounces rather than initializing and moving MAX_LOBES on every hit.
    pub fn reset(&mut self, n: Vec3, ng: Vec3) {
        self.len = 0;
        self.sum = 0.;
        self.emission = ZERO;
        self.albedo = ZERO;
        self.holdout = 0.;
        self.transparent = ZERO;
        self.n = n;
        self.smooth_normal = None;
        self.sky_response = ZERO;
        self.ng = ng;
    }
    pub fn add(&mut self, kind: Kind, color: Vec3) {
        let color = color.max(ZERO);
        let mut weight = color.luminance();
        if let Kind::Glossy { f0: Some(f), .. } = kind {
            weight *= f.luminance().max(0.08);
        }
        if weight <= 0. {
            return;
        }
        self.lobes[self.len] = Lobe {
            kind,
            color,
            weight,
        };
        self.len += 1;
        self.sum += weight;
        if matches!(kind, Kind::Transparent) {
            self.transparent += color;
        }
    }
    pub fn diffuse(&self) -> Vec3 {
        self.lobes[..self.len]
            .iter()
            .filter(|l| {
                matches!(
                    l.kind,
                    Kind::Diffuse {
                        transmit: false,
                        ..
                    }
                )
            })
            .fold(ZERO, |a, l| a + l.color)
    }
    pub fn continuous(&self) -> bool {
        self.lobes[..self.len].iter().any(|l| match l.kind {
            Kind::Diffuse { .. } | Kind::Sheen { .. } | Kind::Toon { .. } => true,
            Kind::Glossy { micro, .. } | Kind::Glass { micro, .. } => micro.alpha >= 0.001,
            Kind::Transparent => false,
        })
    }
    // Cycles' GGX bump terminator correction (Conty Estevez et al.).
    // Attenuate the response, leaving the sampling density unchanged.
    fn bump_shadow(&self, wi: Vec3) -> f32 {
        let Some(ns) = self.smooth_normal else {
            return 1.;
        };
        let i = ns.dot(wi);
        let d = ns.dot(self.n);
        if i * d * self.n.dot(wi) < 0. || i.abs() < 1e-6 {
            return 0.;
        }
        let alpha2 = (0.125 * (1. / (d * d) - 1.)).clamp(0., 1.);
        2. / (1. + (1. + alpha2 * (1. / (i * i) - 1.).max(0.)).sqrt())
    }
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        let (mut value, mut pdf) = (ZERO, 0.);
        // A perturbed shading normal cannot turn reflection into transmission.
        let through = self.ng.dot(wi) < 0.;
        if through != (self.n.dot(wi) < 0.) {
            return (ZERO, 0.);
        }
        if self.len == 1 {
            let l = &self.lobes[0];
            if !l.kind.allows(through) {
                return (ZERO, 0.);
            }
            let (f, p) = l.kind.eval(self.n, wo, wi);
            let scale = if matches!(l.kind, Kind::Diffuse { .. }) {
                self.bump_shadow(wi)
            } else {
                1.
            };
            return (l.color * f * scale, p);
        }
        for l in &self.lobes[..self.len] {
            if !l.kind.allows(through) {
                continue;
            }
            let (f, p) = l.kind.eval(self.n, wo, wi);
            let scale = if matches!(l.kind, Kind::Diffuse { .. }) {
                self.bump_shadow(wi)
            } else {
                1.
            };
            value += l.color * f * scale;
            pdf += p * l.weight;
        }
        (value, if self.sum > 0. { pdf / self.sum } else { 0. })
    }
    pub fn sample(&self, wo: Vec3, s: &mut Sampler) -> Option<Bounce> {
        self.sample_path(wo, s, false)
    }
    pub fn sample_path(&self, wo: Vec3, s: &mut Sampler, primary: bool) -> Option<Bounce> {
        if self.len == 0 {
            return None;
        }
        let mut choice = s.direct(primary, 3) * self.sum;
        let l = self.lobes[..self.len]
            .iter()
            .find(|l| {
                choice -= l.weight;
                choice <= 0.
            })
            .unwrap_or(&self.lobes[self.len - 1]);
        let n = self.n;
        let delta = |wi: Vec3, f: Vec3, transparent: bool| {
            Some(Bounce {
                wi,
                weight: l.color * f * (self.sum / l.weight),
                pdf: 0.,
                transparent,
                diffuse: false,
            })
        };
        let wi = match l.kind {
            Kind::Transparent => return delta(-wo, ONE, true),
            Kind::Sheen { .. } | Kind::Toon { .. } => s.scatter_cosine(n, primary),
            Kind::Diffuse { transmit, rough } => {
                let axis = if transmit { -n } else { n };
                let wi = s.scatter_cosine(axis, primary);
                if self.len == 1 && rough == 0. {
                    let pdf = axis.dot(wi) / PI;
                    return (pdf > 0. && l.kind.allows(self.ng.dot(wi) < 0.)).then_some(Bounce {
                        wi,
                        weight: l.color * self.bump_shadow(wi),
                        pdf,
                        transparent: false,
                        diffuse: true,
                    });
                }
                wi
            }
            Kind::Glossy { micro, .. } | Kind::Glass { micro, .. } => {
                let h = micro.sample(n, wo, s, primary);
                let cos = wo.dot(h).min(1.);
                if cos <= 0. {
                    return None;
                }
                let r = l.kind.reflection(cos);
                if let Kind::Glass { eta, .. } = l.kind
                    && s.uniform() >= r.0
                {
                    let t = 1. - eta * eta * (1. - cos * cos);
                    if t <= 0. {
                        return None;
                    }
                    let wi = (h * (eta * cos - t.sqrt()) - wo * eta).unit();
                    if wi.dot(n) >= 0. || wi.dot(self.ng) >= 0. {
                        return None;
                    }
                    if micro.alpha < 0.001 {
                        return delta(wi, ONE * (eta * eta), false);
                    }
                    wi
                } else {
                    let wi = (h * (2. * cos) - wo).unit();
                    let ni = wi.dot(n);
                    if ni <= 0. || self.ng.dot(wi) < 0. {
                        return None;
                    }
                    if micro.alpha < 0.001 {
                        return delta(
                            wi,
                            if matches!(l.kind, Kind::Glass { .. }) {
                                ONE
                            } else {
                                r
                            },
                            false,
                        );
                    }
                    // For a single GGX reflection the visible-normal density
                    // cancels out of f*cos/pdf. Keep the PDF for light MIS.
                    if self.len == 1
                        && matches!(l.kind, Kind::Glossy { .. })
                        && matches!(micro.model, Distribution::Ggx)
                    {
                        let no = n.dot(wo);
                        let d = micro.d(n.dot(h).min(1.), h, n);
                        let pdf = 0.25 * d * micro.g1(no, wo, n) / no;
                        return (pdf > 0. && pdf.is_finite()).then_some(Bounce {
                            wi,
                            weight: l.color * r * micro.visibility_ratio(no, wo, ni, wi, n),
                            pdf,
                            transparent: false,
                            diffuse: false,
                        });
                    }
                    wi
                }
            }
        };
        if !l.kind.allows(self.ng.dot(wi) < 0.) {
            return None;
        }
        let (f, pdf) = self.eval(wo, wi);
        (pdf > 0. && pdf.is_finite()).then(|| Bounce {
            wi,
            weight: f / pdf,
            pdf,
            transparent: false,
            diffuse: matches!(
                l.kind,
                Kind::Diffuse { .. } | Kind::Sheen { .. } | Kind::Toon { glossy: false, .. }
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn glass_reflection_cannot_cross_the_geometric_surface() {
        let n = Vec3(3f32.sqrt() * 0.5, 0., 0.5);
        let mut mat = Closure::new(n);
        for alpha in [0., 0.2] {
            mat.reset(n, Z);
            mat.add(
                Kind::Glass {
                    micro: Microfacet {
                        alpha,
                        model: Distribution::Ggx,
                        axis: X,
                        aspect: 1.,
                    },
                    eta: 1.5,
                    refraction_only: false,
                },
                ONE,
            );
            // From inside glass, a 60-degree incidence causes total
            // internal reflection. Its mirror ray points below the mesh.
            if alpha == 0. {
                assert!(mat.sample(Z, &mut Sampler::new(0, 0, 0)).is_none());
            }
            assert_eq!(mat.eval(Z, n - Z), (ZERO, 0.));
        }
    }

    #[test]
    fn single_lobe_weights_match_evaluation() {
        let mut rng = Sampler::new(0, 41, 0);
        for kind in [
            Kind::Diffuse {
                rough: 0.,
                transmit: false,
            },
            Kind::Diffuse {
                rough: 0.,
                transmit: true,
            },
            Kind::Glossy {
                micro: Microfacet {
                    alpha: 0.23,
                    axis: X,
                    aspect: 1.,
                    model: Distribution::Ggx,
                },
                f0: None,
                dielectric_eta: None,
            },
            Kind::Glossy {
                micro: Microfacet {
                    alpha: 0.42,
                    axis: X,
                    aspect: 1.6,
                    model: Distribution::Ggx,
                },
                f0: Some(Vec3(0.7, 0.3, 0.1)),
                dielectric_eta: None,
            },
        ] {
            let mut c = Closure::new(Z);
            c.add(kind, Vec3(0.4, 0.7, 0.8));
            let wo = Vec3(-0.2, 0.6, 0.4).unit();
            let mut accepted = 0;
            for _ in 0..1024 {
                if let Some(b) = c.sample(wo, &mut rng) {
                    let (f, pdf) = c.eval(wo, b.wi);
                    assert!((b.pdf - pdf).abs() < 2e-5 * (1. + pdf));
                    assert!((b.weight * pdf - f).length() < 2e-5 * (1. + f.length()));
                    accepted += 1;
                }
            }
            assert!(accepted > 512);
        }
    }
    #[test]
    fn dielectric_limits() {
        assert!((fresnel(1., 1. / 1.5) - 0.04).abs() < 1e-6);
        assert_eq!(fresnel(0.4, 1.5), 1.);
        assert_eq!(fresnel(0., 1.), 0.);
    }
    #[test]
    fn normal_maps_keep_diffuse_rays_above_the_face() {
        let mut c = Closure::new(Z);
        c.reset(Vec3(1., 0., -0.1).unit(), Z);
        c.add(
            Kind::Diffuse {
                rough: 0.,
                transmit: false,
            },
            ONE,
        );
        assert_eq!(c.eval(Z, -Z), (ZERO, 0.));
        assert!(c.eval(Z, (X + Z).unit()).1 > 0.);
        let mut s = Sampler::new(1, 2, 3);
        for _ in 0..128 {
            if let Some(b) = c.sample(Z, &mut s) {
                assert!(b.wi.2 >= 0.);
            }
        }
    }
    #[test]
    fn rough_glass_is_finite_on_both_sides() {
        let mut s = Sampler::new(0, 0, 0);
        for eta in [1.5, 1. / 1.5] {
            let mut c = Closure::new(Z);
            c.add(
                Kind::Glass {
                    micro: Microfacet {
                        alpha: 0.25,
                        axis: X,
                        aspect: 1.,
                        model: Distribution::Ggx,
                    },
                    eta,
                    refraction_only: false,
                },
                ONE,
            );
            let mut transmitted = 0;
            for _ in 0..5000 {
                if let Some(b) = c.sample(Z, &mut s) {
                    assert!(b.weight.finite() && b.weight.peak() <= eta.max(1.).powi(2) + 0.001);
                    transmitted += usize::from(b.wi.2 < 0.);
                }
            }
            assert!(transmitted > 3000);
        }
    }
}
