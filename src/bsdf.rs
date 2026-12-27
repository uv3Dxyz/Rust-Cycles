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
        let tan = self.alpha * projected.sqrt() / cos;
        match self.model {
            Distribution::Ggx => 2. / (1. + (1. + tan * tan).sqrt()),
            Distribution::Beckmann => {
                if tan < 0.625 {
                    1.
                } else {
                    let a = 1. / tan;
                    (3.535 * a + 2.181 * a * a) / (1. + 2.276 * a + 2.577 * a * a)
                }
            }
        }
    }
    fn sample(self, n: Vec3, wo: Vec3, s: &mut Sampler) -> Vec3 {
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
                let (u, w) = s.disk();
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
    fn reflection(self, cos: f32) -> Vec3 {
        match self {
            Self::Glossy { f0: Some(f0), .. } => f0.mix(ONE, (1. - cos).powi(5)),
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
        if no <= 0. || ni == 0. {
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
            f * (visible * micro.g1(ni.abs(), wi, n) * jacobian * scale),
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
        }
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
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        let (mut value, mut pdf) = (ZERO, 0.);
        for l in &self.lobes[..self.len] {
            let (f, p) = l.kind.eval(self.n, wo, wi);
            value += l.color * f;
            pdf += p * l.weight;
        }
        (value, if self.sum > 0. { pdf / self.sum } else { 0. })
    }
    pub fn sample(&self, wo: Vec3, s: &mut Sampler) -> Option<Bounce> {
        if self.len == 0 {
            return None;
        }
        let mut choice = s.uniform() * self.sum;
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
            Kind::Sheen { .. } | Kind::Toon { .. } => s.cosine(n),
            Kind::Diffuse { transmit, .. } => s.cosine(if transmit { -n } else { n }),
            Kind::Glossy { micro, .. } | Kind::Glass { micro, .. } => {
                let h = micro.sample(n, wo, s);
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
                    if wi.dot(n) >= 0. {
                        return None;
                    }
                    if micro.alpha < 0.001 {
                        return delta(wi, ONE * (eta * eta), false);
                    }
                    wi
                } else {
                    let wi = (h * (2. * cos) - wo).unit();
                    if wi.dot(n) <= 0. {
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
                    wi
                }
            }
        };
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
    fn dielectric_limits() {
        assert!((fresnel(1., 1. / 1.5) - 0.04).abs() < 1e-6);
        assert_eq!(fresnel(0.4, 1.5), 1.);
        assert_eq!(fresnel(0., 1.), 0.);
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
