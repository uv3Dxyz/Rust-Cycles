//! Integrate dielectric GGX at build time in Rust. Both backends read the
//! resulting table, so startup never needs a numerical integration pass.
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
};
const SIZE: usize = 32;
const SAMPLES: usize = 1024;

fn fresnel(c: f64, eta: f64) -> f64 {
    let t = (1. - eta * eta * (1. - c * c)).max(0.).sqrt();
    let ratio = |x: f64, y: f64| ((x - y) / (x + y)).powi(2);
    (ratio(eta * c, t) + ratio(c, eta * t)) * 0.5
}

fn main() -> std::io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    let path = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("ggx.rs");
    let mut out = BufWriter::new(File::create(path)?);
    writeln!(out, "pub const SIDE: usize = {SIZE};")?;
    writeln!(out, "pub static TABLE: [[f32;4]; SIDE*SIDE*SIDE] = [")?;
    // Hammersley points on the disk for visible-normal sampling.
    let disk: Vec<_> = (0..SAMPLES)
        .map(|i| {
            let r = ((i as f64 + 0.5) / SAMPLES as f64).sqrt();
            let phi = (i as u32).reverse_bits() as f64 * std::f64::consts::TAU / 4294967296.;
            (r * phi.cos(), r * phi.sin())
        })
        .collect();
    let axis = |i: usize| i as f64 / (SIZE - 1) as f64;
    let mut table = vec![[0.; 4]; SIZE.pow(3)];
    for x in 0..SIZE {
        let a = axis(x).powi(2).max(0.0001);
        let mut energy = [0.; SIZE];
        let mut curve = [[0.; SIZE]; SIZE];
        let mut reflect = [[0.; SIZE]; SIZE];
        for y in 0..SIZE {
            let mu = axis(y).powi(2).max(0.0001);
            let sin = (1. - mu * mu).sqrt();
            let norm = (mu * mu + (a * sin).powi(2)).sqrt();
            let (vx, vz) = (a * sin / norm, mu / norm);
            let g1 = 2. * mu / (mu + norm);
            for &(u, v) in &disk {
                let t = 0.5 * (1. + vz);
                let v = (1. - t) * (1. - u * u).max(0.).sqrt() + t * v;
                let w = (1. - u * u - v * v).max(0.).sqrt();
                let hx = a * (vx * w - vz * v);
                let hz = (vz * w + vx * v).max(0.);
                let len = (hx * hx + (a * u).powi(2) + hz * hz).sqrt();
                let cos = ((sin * hx + mu * hz) / len).clamp(0., 1.);
                let ni = 2. * cos * hz / len - mu;
                if ni <= 0. {
                    continue;
                }
                let lambda = 0.5 * ((1. + a * a * (1. / (ni * ni) - 1.)).sqrt() - 1.);
                let weight = 1. / (1. + g1 * lambda) / SAMPLES as f64;
                energy[y] += weight;
                for (z, value) in reflect[y].iter_mut().enumerate().skip(1) {
                    let r = axis(z).powi(2).min(0.99999);
                    let f = fresnel(cos, (1. - r) / (1. + r));
                    *value += weight * f;
                    // In the generalized Schlick lookup the GGX factors
                    // cancel in the ratio of the two Fresnel basis lobes.
                    curve[y][z] += ((f - r * r) / (1. - r * r)).clamp(0., 1.) / SAMPLES as f64;
                }
            }
        }
        let avg = (1..SIZE)
            .map(|j| {
                (energy[j] * axis(j).powi(2) + energy[j - 1] * axis(j - 1).powi(2))
                    * (axis(j).powi(2) - axis(j - 1).powi(2))
            })
            .sum::<f64>();
        for z in 0..SIZE {
            let r = axis(z).powi(2).min(0.99999);
            let eta = (1. - r) / (1. + r);
            let fss = (0..128)
                .map(|j| {
                    let mu = (j as f64 + 0.5) / 128.;
                    2. * mu * fresnel(mu, eta) / 128.
                })
                .sum::<f64>();
            let fms = fss * avg / (1. - fss * (1. - avg));
            for y in 0..SIZE {
                let scale = 1. + fms * (1. / energy[y] - 1.);
                table[x + SIZE * (y + SIZE * z)] = [
                    curve[y][z] as f32,
                    scale as f32,
                    (scale * energy[y]) as f32,
                    reflect[y][z] as f32,
                ];
            }
        }
    }
    for pair in table {
        writeln!(out, "{pair:?},")?;
    }
    writeln!(out, "];")?;
    out.flush()
}
