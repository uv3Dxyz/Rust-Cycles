//! One AVX2 lane per corner of a 3D cell. For 4D the two slices share
//! the first three lookup3 keys and the entire mixing round.
#![allow(unsafe_code)]
use std::arch::x86_64::*;

pub(super) fn texture<const N: usize>(
    noise: &super::Noise,
    p: [f32; N],
    args: [f32; 4],
) -> super::Vec3 {
    if !is_x86_feature_detected!("avx2") {
        return noise.texture_with(p, args, super::perlin);
    }
    // SAFETY: checked above. Dispatch once for the whole fractal.
    unsafe { texture_inner(noise, p, args) }
}
#[target_feature(enable = "avx2")]
fn texture_inner<const N: usize>(noise: &super::Noise, p: [f32; N], args: [f32; 4]) -> super::Vec3 {
    noise.texture_with(p, args, |v| packed(v))
}
#[cfg(test)]
pub(super) fn evaluate<const N: usize>(p: [f32; N]) -> f32 {
    if N >= 3 && is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU and OS support the AVX2 register state. All
        // operands are values, with no pointer or alignment requirements.
        unsafe { packed(p) }
    } else {
        super::perlin(p)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn packed<const N: usize>(p: [f32; N]) -> f32 {
    if !p.iter().all(|v| v.abs() < 100000.) {
        return super::perlin(p);
    }
    let base = p.map(f32::floor);
    let f: [f32; N] = std::array::from_fn(|i| p[i] - base[i]);
    let t = f.map(super::fade);
    let init = 0xdeadbeefu32 + 4 * N as u32 + 13;
    let key = |i: usize| _mm256_set1_epi32(init.wrapping_add(base[i] as i32 as u32) as i32);
    let dx = _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1);
    let dy = _mm256_setr_epi32(0, 0, 1, 1, 0, 0, 1, 1);
    let dz = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    let mut a = _mm256_add_epi32(key(0), dx);
    let mut b = _mm256_add_epi32(key(1), dy);
    let mut c = _mm256_add_epi32(key(2), dz);
    let delta = |i: usize, bits| _mm256_sub_ps(_mm256_set1_ps(f[i]), _mm256_cvtepi32_ps(bits));
    let (x, y, z) = (delta(0, dx), delta(1, dy), delta(2, dz));
    macro_rules! rot {
        ($v:ident, $n:literal) => {
            _mm256_or_si256(
                _mm256_slli_epi32::<$n>($v),
                _mm256_srli_epi32::<{ 32 - $n }>($v),
            )
        };
    }
    if N == 4 {
        macro_rules! mix {
            ($a:ident,$b:ident,$c:ident,$n:literal) => {{
                $a = _mm256_xor_si256(_mm256_sub_epi32($a, $c), rot!($c, $n));
                $c = _mm256_add_epi32($c, $b);
            }};
        }
        mix!(a, b, c, 4);
        mix!(b, c, a, 6);
        mix!(c, a, b, 8);
        mix!(a, b, c, 16);
        mix!(b, c, a, 19);
        mix!(c, a, b, 4);
        a = _mm256_add_epi32(a, _mm256_set1_epi32(base[3] as i32));
    }
    let slice = |mut a, mut b, mut c, w| {
        macro_rules! finish {
            ($u:ident,$v:ident,$n:literal) => {
                $u = _mm256_sub_epi32(_mm256_xor_si256($u, $v), rot!($v, $n))
            };
        }
        finish!(c, b, 14);
        finish!(a, c, 11);
        finish!(b, a, 25);
        finish!(c, b, 16);
        finish!(a, c, 4);
        finish!(b, a, 14);
        finish!(c, b, 24);
        let h = _mm256_and_si256(c, _mm256_set1_epi32(if N == 3 { 15 } else { 31 }));
        let select = |a, b, n| {
            _mm256_blendv_ps(
                b,
                a,
                _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(n), h)),
            )
        };
        let flip = |v, sign| {
            _mm256_xor_ps(
                v,
                _mm256_castsi256_ps(_mm256_and_si256(sign, _mm256_set1_epi32(i32::MIN))),
            )
        };
        let u = select(x, y, if N == 3 { 8 } else { 24 });
        let v = if N == 3 {
            let swap = _mm256_cmpeq_epi32(
                _mm256_and_si256(h, _mm256_set1_epi32(13)),
                _mm256_set1_epi32(12),
            );
            select(y, _mm256_blendv_ps(z, x, _mm256_castsi256_ps(swap)), 4)
        } else {
            select(y, z, 16)
        };
        let mut d = _mm256_add_ps(
            flip(u, _mm256_slli_epi32::<31>(h)),
            flip(v, _mm256_slli_epi32::<30>(h)),
        );
        if N == 4 {
            d = _mm256_add_ps(
                d,
                flip(select(z, _mm256_set1_ps(w), 8), _mm256_slli_epi32::<29>(h)),
            );
        }
        let lerp = |u, v, t| {
            _mm256_add_ps(
                _mm256_mul_ps(u, _mm256_set1_ps(1. - t)),
                _mm256_mul_ps(v, _mm256_set1_ps(t)),
            )
        };
        let xy = lerp(d, _mm256_permute_ps::<0xb1>(d), t[0]);
        let zz = lerp(xy, _mm256_permute_ps::<0x4e>(xy), t[1]);
        _mm_cvtss_f32(_mm256_castps256_ps128(zz)) * (1. - t[2])
            + _mm_cvtss_f32(_mm256_extractf128_ps::<1>(zz)) * t[2]
    };
    let lo = slice(a, b, c, if N == 4 { f[3] } else { 0. });
    let value = if N == 4 {
        let hi = slice(_mm256_add_epi32(a, _mm256_set1_epi32(1)), b, c, f[3] - 1.);
        lo * (1. - t[3]) + hi * t[3]
    } else {
        lo
    };
    super::gain::<N>() * value
}
