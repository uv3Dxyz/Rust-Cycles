use crate::math::*;
use std::f32::consts::TAU;

fn scramble(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

fn unit(x: u32) -> f32 {
    ((x >> 8) as f32) * (1. / 16777216.)
}

/// Random streams depend only on the pixel and sample indices, never on a worker ID.
pub(crate) struct Sampler {
    state: u32,
    pub jitter: (f32, f32),
}
impl Sampler {
    pub fn new(seed: u32, pixel: u32, sample: u32) -> Self {
        let key = scramble(pixel ^ scramble(seed));
        // A per-pixel rotation of a base-2, base-3 Halton sequence.
        let mut n = sample;
        let (mut y, mut f) = (0., 1. / 3.);
        while n > 0 {
            y += (n % 3) as f32 * f;
            n /= 3;
            f /= 3.;
        }
        Self {
            state: scramble(key ^ sample.wrapping_mul(0x9e3779b9)),
            jitter: (
                unit(sample.reverse_bits() ^ key),
                (y + unit(scramble(key ^ 931))).fract(),
            ),
        }
    }
    pub fn uniform(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(747796405).wrapping_add(2891336453);
        let x = ((self.state >> ((self.state >> 28) + 4)) ^ self.state).wrapping_mul(277803737);
        unit((x >> 22) ^ x)
    }
    pub fn disk(&mut self) -> (f32, f32) {
        let r = self.uniform().sqrt();
        let (s, c) = (TAU * self.uniform()).sin_cos();
        (r * c, r * s)
    }
    pub fn cosine(&mut self, n: Vec3) -> Vec3 {
        let (x, y) = self.disk();
        Vec3(x, y, (1. - x * x - y * y).max(0.).sqrt()).local_to_world(n)
    }
    pub fn sphere(&mut self) -> Vec3 {
        polar(1. - 2. * self.uniform(), TAU * self.uniform())
    }
}

pub(crate) fn polar(cos: f32, phi: f32) -> Vec3 {
    let (s, c) = phi.sin_cos();
    let r = (1. - cos * cos).max(0.).sqrt();
    Vec3(c * r, s * r, cos)
}

/// Discrete distribution with an unnormalized cumulative weight table.
#[derive(Default)]
pub(crate) struct Distribution {
    cdf: Vec<f64>,
}
impl Distribution {
    pub fn push(&mut self, w: f32) {
        self.cdf
            .push(self.cdf.last().copied().unwrap_or(0.) + w.max(0.) as f64);
    }
    pub fn total(&self) -> f32 {
        self.cdf.last().copied().unwrap_or(0.) as f32
    }
    pub fn pick(&self, u: f32) -> usize {
        let v = u as f64 * self.cdf[self.cdf.len() - 1];
        self.cdf.partition_point(|&w| w <= v)
    }
    pub fn probability(&self, i: usize) -> f32 {
        ((self.cdf[i] - if i == 0 { 0. } else { self.cdf[i - 1] }) / self.cdf[self.cdf.len() - 1])
            as f32
    }
}
