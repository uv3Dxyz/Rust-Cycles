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
// Mirror the tail of each Sobol coordinate for the second half of the
// unit interval. The leading four bits are unchanged. Lower bits balance
// in every 16-sample block, reducing jitter of smooth texture gradients.
const fn folded(x: u32) -> u32 {
    x ^ (0u32.wrapping_sub(x >> 31) >> 4)
}

/// Random streams depend only on the pixel and sample indices, never on a worker ID.
pub(crate) struct Sampler {
    state: u32,
    key: u32,
    index: u32,
    pub jitter: (f32, f32),
}
// Pascal transform over GF(2) for the second Sobol dimension. Each stage
// combines independent pairs of bit planes, then we reverse once for the
// binary radical inverse. Use identical masks in the Vulkan kernel.
pub(crate) const SOBOL_STAGES: [(u32, u32); 5] = [
    (1, 0x55555555),
    (2, 0x33333333),
    (4, 0x0f0f0f0f),
    (8, 0x00ff00ff),
    (16, 0xffff),
];
const fn sobol_y(mut x: u32) -> u32 {
    let mut i = 0;
    while i < SOBOL_STAGES.len() {
        let (shift, mask) = SOBOL_STAGES[i];
        x ^= (x >> shift) & mask;
        i += 1;
    }
    x.reverse_bits()
}
// Jitter before per-pixel shifts depends only on the sample number.
// Most paths stay within this small table, including interactive previews.
static JITTER: [(u32, u32); 1024] = {
    let mut entries = [(0, 0); 1024];
    let mut i = 0;
    while i < entries.len() {
        entries[i] = (folded((i as u32).reverse_bits()), folded(sobol_y(i as u32)));
        i += 1;
    }
    entries
};
// Additional Sobol dimensions for light choice, light position, closure
// choice and scattering. Share the direction numbers with device code.
pub(crate) const SHIFTS: [u32; 6] = [
    0x93d765dd, 0x243f6a88, 0xb7e15162, 0x85a308d3, 0x71a1b215, 0x1774f063,
];
pub(crate) static DIRECT: [[u32; 6]; 1024] = {
    let polys = [
        (2, 1, [1, 3, 0, 0, 0]),
        (3, 1, [1, 3, 1, 0, 0]),
        (3, 2, [1, 1, 1, 0, 0]),
        (4, 1, [1, 1, 3, 3, 0]),
        (4, 4, [1, 3, 7, 13, 0]),
        (5, 2, [1, 3, 5, 1, 15]),
    ];
    let mut table = [[0; 6]; 1024];
    let mut d = 0;
    while d < polys.len() {
        let (degree, poly, initial) = polys[d];
        let mut v = [0u32; 10];
        let mut bit = 0;
        while bit < 10 {
            if bit < degree {
                v[bit] = initial[bit] << (31 - bit);
            } else {
                v[bit] = v[bit - degree] ^ (v[bit - degree] >> degree);
                let mut j = 1;
                while j < degree {
                    if poly & (1 << (degree - 1 - j)) != 0 {
                        v[bit] ^= v[bit - j];
                    }
                    j += 1;
                }
            }
            let mut i = 0;
            while i < 1 << bit {
                table[i + (1 << bit)][d] = table[i][d] ^ v[bit];
                i += 1;
            }
            bit += 1;
        }
        d += 1;
    }
    table
};
pub(crate) struct PixelSampler {
    key: u32,
    rotation: u32,
}
impl PixelSampler {
    pub fn new(seed: u32, pixel: u32) -> Self {
        let key = scramble(pixel ^ scramble(seed));
        Self {
            key,
            rotation: scramble(key ^ 931),
        }
    }
    #[inline]
    pub fn sample(&self, sample: u32) -> Sampler {
        let key = self.key;
        let (x, y) = JITTER
            .get(sample as usize)
            .copied()
            .unwrap_or_else(|| (folded(sample.reverse_bits()), folded(sobol_y(sample))));
        Sampler {
            key,
            index: sample,
            state: scramble(key ^ sample.wrapping_mul(0x9e3779b9)),
            jitter: (unit(x ^ key), unit(y ^ self.rotation)),
        }
    }
}
impl Sampler {
    pub fn direct(&mut self, primary: bool, dim: usize) -> f32 {
        if primary && let Some(row) = DIRECT.get(self.index as usize) {
            unit(row[dim] ^ scramble(self.key ^ SHIFTS[dim]))
        } else {
            self.uniform()
        }
    }
    pub fn new(seed: u32, pixel: u32, sample: u32) -> Self {
        PixelSampler::new(seed, pixel).sample(sample)
    }
    pub fn uniform(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(747796405).wrapping_add(2891336453);
        let x = ((self.state >> ((self.state >> 28) + 4)) ^ self.state).wrapping_mul(277803737);
        unit((x >> 22) ^ x)
    }
    pub fn disk(&mut self) -> (f32, f32) {
        self.scatter_disk(false)
    }
    pub fn scatter_disk(&mut self, primary: bool) -> (f32, f32) {
        let r = self.direct(primary, 4).sqrt();
        let (s, c) = (TAU * self.direct(primary, 5)).sin_cos();
        (r * c, r * s)
    }
    pub fn scatter_cosine(&mut self, n: Vec3, primary: bool) -> Vec3 {
        let (x, y) = self.scatter_disk(primary);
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
        // Even finite input radiances can overflow after conversion to
        // flux. An infinite CDF would let partition_point return len().
        let weight = if w == f32::INFINITY {
            f32::MAX
        } else {
            w.max(0.)
        };
        self.cdf
            .push(self.cdf.last().copied().unwrap_or(0.) + f64::from(weight));
    }
    pub fn total(&self) -> f32 {
        (self.cdf.last().copied().unwrap_or(0.) as f32).min(f32::MAX)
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overflowing_flux_keeps_the_distribution_finite() {
        let mut weights = Distribution::default();
        weights.push(f32::INFINITY);
        weights.push(f32::MAX);
        assert!(weights.total().is_finite());
        assert_eq!(weights.pick(0.75), 1);
        assert_eq!(weights.probability(0), 0.5);
    }
    #[test]
    fn digital_shifts_preserve_power_of_two_strata() {
        let p = PixelSampler::new(109, 367);
        for bits in 1..=10 {
            let count = 1 << bits;
            let mut used = vec![vec![false; count]; 8];
            for i in 0..count {
                let mut s = p.sample(i as u32);
                for (dim, strata) in used.iter_mut().enumerate() {
                    let v = match dim {
                        0 => s.jitter.0,
                        1 => s.jitter.1,
                        _ => s.direct(true, dim - 2),
                    };
                    let slot = &mut strata[(v * count as f32) as usize];
                    assert!(!*slot);
                    *slot = true;
                }
            }
        }
        let mut tail = p.sample(DIRECT.len() as u32);
        assert_ne!(tail.direct(true, 0), tail.direct(true, 0));
    }
}
