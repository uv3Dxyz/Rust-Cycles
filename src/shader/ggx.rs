//! Directional dielectric reflectance and multiple scattering compensation.
include!(concat!(env!("OUT_DIR"), "/ggx.rs"));

pub(super) fn lookup(rough: f32, mu: f32, f0: f32) -> [f32; 4] {
    let steps = [1, SIDE, SIDE * SIDE];
    let mut base = 0;
    let mut t = [0.; 3];
    for (i, u) in [rough, mu.clamp(0., 1.).sqrt(), f0.sqrt().sqrt()]
        .into_iter()
        .enumerate()
    {
        let a = u.clamp(0., 1.) * (SIDE - 1) as f32;
        let low = (a as usize).min(SIDE - 2);
        base += low * steps[i];
        t[i] = a - low as f32;
    }
    std::array::from_fn(|c| {
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let x = |p: usize| lerp(TABLE[p][c], TABLE[p + 1][c], t[0]);
        let y = |p: usize| lerp(x(p), x(p + SIDE), t[1]);
        lerp(y(base), y(base + SIDE * SIDE), t[2])
    })
}

#[cfg(feature = "vulkan")]
pub(super) fn device<'a>(
    address: u32,
    rough: crate::gpu::ir::E<'a>,
    mu: crate::gpu::ir::E<'a>,
    f0: crate::gpu::ir::E<'a>,
) -> [crate::gpu::ir::E<'a>; 4] {
    let k = mu.k;
    let mut base = k.u(address);
    let mut t = [k.f(0.); 3];
    for (i, u) in [rough, mu.clamp(0., 1.).sqrt(), f0.sqrt().sqrt()]
        .into_iter()
        .enumerate()
    {
        let a = u.clamp(0., 1.) * k.f((SIDE - 1) as f32);
        let low = a.uint().min(k.u((SIDE - 2) as u32));
        base = base + low * k.u(4 * [1, SIDE, SIDE * SIDE][i] as u32);
        t[i] = a - low.float();
    }
    std::array::from_fn(|c| {
        let x = |p: usize| {
            base.read((4 * p + c) as u32)
                .mix(base.read((4 * p + c + 4) as u32), t[0])
        };
        let y = |p: usize| x(p).mix(x(p + SIDE), t[1]);
        y(0).mix(y(SIDE * SIDE), t[2])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dielectric_integral_is_finite_and_preserves_smooth_fresnel() {
        for &[a, b, d, e] in &TABLE {
            assert!(
                (0.0..=1.).contains(&d)
                    && (0.0..=1.).contains(&e)
                    && (0.0..=1.).contains(&a)
                    && b >= 1.
                    && b.is_finite()
            );
        }
        for mu in [0.2, 0.5, 0.8, 1.] {
            let [_, b, _, a] = lookup(0., mu, 0.04);
            assert!((a - crate::bsdf::fresnel(mu, 1. / 1.5)).abs() < 0.004);
            assert!((b - 1.).abs() < 0.001);
        }
    }
}
