//! The same edge-aware à trous filter as Film::denoise. Three passes read and
//! write alternating halves of one storage buffer. A 14-pixel halo covers the
//! full 2*(1+2+4) filter radius, including across tile boundaries.
use super::{ir::*, vulkan::Devices};
use crate::{Film, Vec3, ZERO};

fn program(w: u32, h: u32) -> Vec<u32> {
    let kernel = Kernel::new();
    let k = &kernel;
    let i = k.index();
    let step = k.param(2);
    let stride = k.u(w * h * 3);
    let source = step.eq(k.u(2)).select(stride, k.u(0));
    let dest = stride - source;
    k.when(i.lt(k.u(w * h)), || {
        let x = i.modulo(k.u(w));
        let y = i / k.u(w);
        let a = i * k.u(9);
        let center = (source + i * k.u(3)).out_vec(0);
        let normal = a.vec(0);
        let albedo = a.vec(3);
        let depth = a.read(6);
        let alpha = a.read(7);
        let noise = a.read(8);
        let total = k.f(0.).var();
        let sum = k.v(ZERO).var();
        let t = k.u(0).var();
        k.repeat(
            || t.get().lt(k.u(25)),
            || {
                let u = t.get().modulo(k.u(5));
                let v = t.get() / k.u(5);
                // Unsigned underflow for negative coordinates fails the bounds check.
                let nx = x + (u - k.u(2)) * step;
                let ny = y + (v - k.u(2)) * step;
                k.when(nx.lt(k.u(w)).and(ny.lt(k.u(h))), || {
                    let j = ny * k.u(w) + nx;
                    let b = j * k.u(9);
                    let other = (source + j * k.u(3)).out_vec(0);
                    let sigma = (noise + b.read(8)).max(k.f(0.)).sqrt();
                    let difference = (albedo - b.vec(3)).length() * k.f(6.)
                        + (normal - b.vec(0)).length() * k.f(6.)
                        + (depth - b.read(6)).abs()
                            / (k.f(0.001) + depth * k.f(0.03) * step.float())
                        + (center - other).length() / (k.f(0.04) + sigma * k.f(2.5))
                        + (alpha - b.read(7)).abs() * k.f(16.);
                    fn weight(n: E) -> E {
                        let k = n.k;
                        n.eq(k.u(2)).select(
                            k.f(6.),
                            n.modulo(k.u(2)).eq(k.u(1)).select(k.f(4.), k.f(1.)),
                        )
                    }
                    let factor = weight(u) * weight(v) * (-difference).exp();
                    sum.add(other * factor);
                    total.add(factor);
                });
                t.add(k.u(1));
            },
        );
        (dest + i * k.u(3)).store(0, sum.get() / total.get());
    });
    kernel.finish()
}

pub(crate) fn filter(film: &Film, index: usize) -> Result<Vec<Vec3>, String> {
    let (width, height) = (film.width as usize, film.height as usize);
    let (w, h) = (width.min(512), height.min(512));
    let count = w * h;
    // Three passes of radius two at strides 1, 2 and 4 need 14 real
    // neighbors on each interior side. Whole axes need no overlap.
    let halo = 14;
    let step_x = if w == width { w } else { w - 2 * halo };
    let step_y = if h == height { h } else { h - 2 * halo };
    let mut guides = vec![0u32; 9 * count];
    let mut colors = vec![0u32; 3 * count];
    let mut output = vec![ZERO; width * height];
    let code = program(w as u32, h as u32);
    let mut session =
        Devices::open()?
            .get(index)?
            .session(&code, &guides, 6 * count, &Default::default())?;
    for y in (0..height).step_by(step_y) {
        for x in (0..width).step_by(step_x) {
            let left = x.saturating_sub(halo).min(width - w);
            let top = y.saturating_sub(halo).min(height - h);
            for j in 0..h {
                for i in 0..w {
                    let p = film.pixels[(top + j) * width + left + i];
                    let id = j * w + i;
                    let Vec3(r, g, b) = p.color;
                    colors[3 * id..3 * id + 3].copy_from_slice(&[r, g, b].map(f32::to_bits));
                    let Vec3(nx, ny, nz) = p.normal;
                    let Vec3(ar, ag, ab) = p.albedo;
                    guides[9 * id..9 * id + 9].copy_from_slice(
                        &[
                            nx,
                            ny,
                            nz,
                            ar,
                            ag,
                            ab,
                            p.depth,
                            p.alpha,
                            p.variance() / p.samples.max(1) as f32,
                        ]
                        .map(f32::to_bits),
                    );
                }
            }
            session.upload_scene(&guides)?;
            session.upload_film(&colors)?;
            session.dispatch(count as u32, &[1, 2, 4], 3 * count..6 * count, |words| {
                colors.copy_from_slice(words)
            })?;
            for j in y..(y + step_y).min(height) {
                for i in x..(x + step_x).min(width) {
                    let t = 3 * ((j - top) * w + i - left);
                    let color = Vec3(
                        f32::from_bits(colors[t]),
                        f32::from_bits(colors[t + 1]),
                        f32::from_bits(colors[t + 2]),
                    );
                    if !color.finite() {
                        return Err("GPU returned invalid denoised pixels".into());
                    }
                    output[j * width + i] = color;
                }
            }
        }
    }
    Ok(output)
}
