//! Gradient noise and fractional Brownian motion. Gradient selection,
//! normalization and coordinate offsets follow Cycles SVM noise.h,
//! noisetex.h and fractal_noise.h (Blender Foundation, Apache-2.0).
#[cfg(feature = "vulkan")]
use super::ops::Unary;
use super::{Context, Input, Vec3, ops::Scalar};
#[cfg(feature = "vulkan")]
use crate::gpu::ir::E;
use std::array::from_fn;

pub(super) struct Noise {
    pub dimensions: usize,
    pub color: bool,
    pub normalize: bool,
    // Vector, W, scale, detail, roughness, lacunarity, distortion
    pub inputs: [Input; 7],
}

fn offset<const N: usize>(seed: usize) -> [f32; N] {
    from_fn(|axis| {
        let pair = [seed as f32, axis as f32];
        100. + 100. * f32::white(&pair[..if N == 1 { 1 } else { 2 }])
    })
}

#[cfg(any(test, feature = "vulkan"))]
fn gradient<const N: usize, S: Scalar>(cell: [S; N], v: [S; N]) -> S {
    let h = S::gradient_index(&cell, [15, 7, 15, 31][N - 1]);
    let f = |v| h.num(v);
    let flip = |x: S, bit: u32| {
        (h * f(0.5 / (1 << bit) as f32))
            .fraction()
            .below(f(0.5), x, -x)
    };
    let x = v[0];
    if N == 1 {
        return flip(x * (f(1.) + h - f(8.) * (h * f(0.125)).floor()), 3);
    }
    let y = v[1];
    if N == 2 {
        return flip(h.below(f(4.), x, y), 0) + flip(h.below(f(4.), y, x) * f(2.), 1);
    }
    let z = v[2];
    if N == 3 {
        let u = h.below(f(8.), x, y);
        let other = h.equal(f(12.), x, h.equal(f(14.), x, z));
        return flip(u, 0) + flip(h.below(f(4.), y, other), 1);
    }
    flip(h.below(f(24.), x, y), 0)
        + flip(h.below(f(16.), y, z), 1)
        + flip(h.below(f(8.), z, v[3]), 2)
}

fn fade<S: Scalar>(x: S) -> S {
    x * x * x * (x * (x * x.num(6.) - x.num(15.)) + x.num(10.))
}
fn gain<const N: usize>() -> f32 {
    [0.25, 0.6616, 0.982, 0.8344][N - 1]
}

// The CPU can extract sign and axis bits as integers directly. The generic
// expression above is also used to verify this fast path for all dimensions.
#[inline(always)]
fn dot<const N: usize>(cell: [u32; N], v: [f32; N]) -> f32 {
    let h = super::ops::avalanche(&cell, |x| x) & [15, 7, 15, 31][N - 1];
    let flip = |x: f32, bit: u32| f32::from_bits(x.to_bits() ^ (h << (31 - bit) & 0x80000000));
    if N == 1 {
        return flip((1 + (h & 7)) as f32 * v[0], 3);
    }
    if N == 2 {
        let i = (h >= 4) as usize;
        return flip(v[i], 0) + flip(2. * v[1 - i], 1);
    }
    if N == 3 {
        let a = v[(h >= 8) as usize];
        let b = match h {
            0..4 => v[1],
            12 | 14 => v[0],
            _ => v[2],
        };
        return flip(a, 0) + flip(b, 1);
    }
    flip(v[(h >= 24) as usize], 0)
        + flip(v[1 + (h >= 16) as usize], 1)
        + flip(v[2 + (h >= 8) as usize], 2)
}

#[inline]
fn perlin<const N: usize>(p: [f32; N]) -> f32 {
    let p = p.map(|x| {
        if x.abs() < 100000. {
            x
        } else {
            x % 100000. + if x.abs() >= 1000000. { 0.5 } else { 0. }
        }
    });
    let base = p.map(f32::floor);
    let frac: [f32; N] = from_fn(|i| p[i] - base[i]);
    let base = base.map(|x| x as i32 as u32);
    let mut corners = [0.; 16];
    for (index, out) in corners.iter_mut().take(1 << N).enumerate() {
        let bit = |i: usize| ((index >> i) & 1) as u32;
        *out = dot::<N>(
            from_fn(|i| base[i].wrapping_add(bit(i))),
            from_fn(|i| frac[i] - bit(i) as f32),
        );
    }
    for (i, t) in frac.into_iter().map(fade).enumerate() {
        for j in 0..(1 << (N - 1 - i)) {
            corners[j] = corners[j * 2] * (1. - t) + corners[j * 2 + 1] * t;
        }
    }
    gain::<N>() * corners[0]
}

impl Noise {
    pub fn eval(&self, c: &Context) -> Vec3 {
        let p = self.inputs[0].eval(c);
        let [w, scale, detail, rough, lac, dist] = from_fn(|i| self.inputs[i + 1].scalar(c));
        let p = p * scale;
        let w = w * scale;
        let args = [detail.clamp(0., 15.), rough.max(0.), lac, dist];
        match self.dimensions {
            1 => self.texture([w], args),
            2 => self.texture([p.0, p.1], args),
            3 => self.texture([p.0, p.1, p.2], args),
            4 => self.texture([p.0, p.1, p.2, w], args),
            _ => unreachable!(),
        }
    }
    fn texture<const N: usize>(
        &self,
        mut p: [f32; N],
        [detail, rough, lac, dist]: [f32; 4],
    ) -> Vec3 {
        let shift = |p: [f32; N], seed| {
            let v = offset::<N>(seed);
            from_fn(|i| p[i] + v[i])
        };
        if dist != 0. {
            p = from_fn(|i| p[i] + dist * perlin(shift(p, i)));
        }
        let channel = |point: [f32; N]| {
            let mut amp = 1.;
            let mut freq = 1.;
            let mut weight = 0.;
            let mut sum = 0.;
            let finish = |s: f32, w: f32| if self.normalize { 0.5 * s / w + 0.5 } else { s };
            for _ in 0..=detail as u32 {
                sum += amp * perlin(point.map(|x| x * freq));
                weight += amp;
                amp *= rough;
                freq *= lac;
            }
            let a = finish(sum, weight);
            let f = detail.fract();
            if f == 0. {
                a
            } else {
                let b = finish(sum + amp * perlin(point.map(|x| x * freq)), weight + amp);
                a + (b - a) * f
            }
        };
        let r = channel(p);
        if self.color {
            Vec3(r, channel(shift(p, N)), channel(shift(p, N + 1)))
        } else {
            Vec3::splat(r)
        }
    }
}

// Emit one corner loop per octave to bound driver compilation cost for
// multi-channel 4D graphs. Independent invocations use private variables.
#[cfg(feature = "vulkan")]
fn device_perlin<'a, const N: usize>(p: [E<'a>; N]) -> E<'a> {
    let k = p[0].k;
    let (zero, one) = (k.f(0.), k.f(1.));
    let p = p.map(|x| {
        let r = x - (x / k.f(100000.)).unary(Unary::Trunc) * k.f(100000.);
        r + x.abs().ge(k.f(1000000.)).select(k.f(0.5), zero)
    });
    let base = p.map(E::floor);
    let frac: [E; N] = from_fn(|i| p[i] - base[i]);
    let blend = frac.map(fade);
    let corner = k.u(0).var();
    let sum = zero.var();
    k.repeat(
        || corner.get().lt(k.u(1 << N)),
        || {
            let bit: [E; N] = from_fn(|i| corner.get().shr(k.u(i as u32)).modulo(k.u(2)).float());
            let dot =
                gradient::<N, _>(from_fn(|i| base[i] + bit[i]), from_fn(|i| frac[i] - bit[i]));
            let weight = (0..N).fold(one, |a, i| {
                a * bit[i].eq(zero).select(one - blend[i], blend[i])
            });
            sum.add(weight * dot);
            corner.add(k.u(1));
        },
    );
    sum.get() * k.f(gain::<N>())
}

#[cfg(feature = "vulkan")]
impl Noise {
    pub fn device<'a>(&self, [v, w, scale, detail, rough, lac, dist]: [E<'a>; 7]) -> E<'a> {
        let p = v * scale.lum();
        let w = w.lum() * scale.lum();
        let args = [
            detail.lum().clamp(0., 15.),
            rough.lum().max(v.k.f(0.)),
            lac.lum(),
            dist.lum(),
        ];
        match self.dimensions {
            1 => self.device_texture([w], args),
            2 => self.device_texture([p.x(), p.y()], args),
            3 => self.device_texture([p.x(), p.y(), p.z()], args),
            4 => self.device_texture([p.x(), p.y(), p.z(), w], args),
            _ => unreachable!(),
        }
    }
    fn device_texture<'a, const N: usize>(
        &self,
        mut p: [E<'a>; N],
        [detail, rough, lac, dist]: [E<'a>; 4],
    ) -> E<'a> {
        let k = p[0].k;
        let (zero, one) = (k.f(0.), k.f(1.));
        if !matches!(&*self.inputs[6],super::Value::Constant(v) if *v==super::ZERO) {
            p = from_fn(|i| {
                let shift = offset::<N>(i);
                p[i] + dist * device_perlin::<N>(from_fn(|j| p[j] + k.f(shift[j])))
            });
        }
        let channel = |point: [E<'a>; N]| {
            let (amp, freq, weight, sum, prev) =
                (one.var(), one.var(), zero.var(), zero.var(), zero.var());
            let i = k.u(0).var();
            let finish = |s: E<'a>, w: E<'a>| {
                if self.normalize {
                    s * k.f(0.5) / w + k.f(0.5)
                } else {
                    s
                }
            };
            k.repeat(
                || i.get().le(k.u(15)).and(i.get().float().lt(detail + one)),
                || {
                    prev.set(finish(sum.get(), weight.get().max(one)));
                    sum.add(amp.get() * device_perlin(point.map(|x| x * freq.get())));
                    weight.add(amp.get());
                    amp.set(amp.get() * rough);
                    freq.set(freq.get() * lac);
                    i.add(k.u(1));
                },
            );
            let last = finish(sum.get(), weight.get());
            detail
                .frac()
                .eq(zero)
                .select(last, prev.get().mix(last, detail.frac()))
        };
        let r = channel(p);
        if self.color {
            let other = |seed| {
                let off = offset::<N>(seed);
                channel(from_fn(|i| p[i] + k.f(off[i])))
            };
            k.xyz(r, other(N), other(N + 1))
        } else {
            r.splat()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check<const N: usize>() {
        for j in -120..120 {
            let cell: [f32; N] = from_fn(|axis| (j + 3 * axis as i32) as f32);
            let d = from_fn(|i| 0.125 * i as f32 - 0.375);
            assert_eq!(dot(cell.map(|v| v as i32 as u32), d), gradient(cell, d));
            assert_eq!(perlin(cell), 0.);
        }
    }
    #[test]
    fn integer_gradients_match_device_math() {
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
    }
    #[test]
    fn fractional_detail_blends_normalized_octaves() {
        let noise = Noise {
            dimensions: 3,
            normalize: true,
            color: false,
            inputs: from_fn(|_| super::super::constant(crate::ZERO)),
        };
        let sample = |detail| {
            noise
                .texture([0.213, -1.329, 1.65], [detail, 0.65, 2., 0.27])
                .0
        };
        assert!((sample(2.25) - (0.75 * sample(2.) + 0.25 * sample(3.))).abs() < 1e-6);
    }
}
