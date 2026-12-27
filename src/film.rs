use crate::{
    integrator::{Sample, trace},
    math::*,
    scene::Scene,
};
use std::{sync::Mutex, thread};

/// Disjoint chunks keep writes local. A shared iterator lets faster cores take
/// extra work when other chunks contain glass, volumes or converged pixels.
pub(crate) fn parallel_chunks<T: Send>(
    values: &mut [T],
    threads: usize,
    max_chunk: usize,
    task: impl Fn(usize, &mut [T]) + Sync,
) {
    let desired = if threads == 0 {
        thread::available_parallelism().map_or(1, usize::from)
    } else {
        threads
    };
    let workers = desired.min(values.len().div_ceil(128));
    if workers < 2 {
        task(0, values);
        return;
    }
    let size = values.len().div_ceil(workers * 12).clamp(64, max_chunk);
    let queue = Mutex::new(values.chunks_mut(size).enumerate());
    let work = || loop {
        let item = queue.lock().unwrap().next();
        let Some((i, chunk)) = item else { break };
        task(i * size, chunk);
    };
    thread::scope(|scope| {
        for _ in 1..workers {
            // The caller drains any remaining work if a thread cannot start.
            if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                break;
            }
        }
        work();
    });
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub device: crate::Device,
    pub hardware_ray_tracing: bool,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub seed: u32,
    pub max_bounces: u32,
    pub rr_start: u32,
    pub transparent_bounces: u32,
    pub volume_step: f32,
    pub volume_bounces: u32,
    pub clamp_direct: f32,
    pub clamp_indirect: f32,
    pub transparent: bool,
    pub adaptive_threshold: f32,
    pub adaptive_min_samples: u32,
    /// Zero selects the available CPU parallelism.
    pub threads: usize,
    pub exposure: f32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            device: crate::Device::Cpu,
            hardware_ray_tracing: true,
            width: 640,
            height: 400,
            samples: 32,
            seed: 0,
            max_bounces: 8,
            rr_start: 4,
            transparent_bounces: 32,
            volume_step: 0.05,
            volume_bounces: 8,
            clamp_direct: 0.,
            clamp_indirect: 0.,
            transparent: false,
            adaptive_threshold: 0.,
            adaptive_min_samples: 16,
            threads: 0,
            exposure: 0.,
        }
    }
}
impl Settings {
    pub(crate) fn devices(&self) -> Result<Vec<usize>, String> {
        Ok(match self.device {
            crate::Device::Cpu => vec![],
            crate::Device::Auto => {
                if crate::adapters().is_ok_and(|list| !list.is_empty()) {
                    vec![0]
                } else {
                    vec![]
                }
            }
            crate::Device::Gpu(index) => vec![index],
            crate::Device::AllGpus => {
                let count = crate::adapters()?.len();
                if count == 0 {
                    return Err("no Vulkan GPUs available".into());
                }
                (0..count).collect()
            }
        })
    }
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.width == 0
            || self.height == 0
            || self.width as u64 * self.height as u64 > 100_000_000
        {
            return Err("image must contain 1 to 100 million pixels".into());
        }
        if self.samples == 0 || self.samples > 16_777_216 {
            return Err("samples must be in 1..=16777216".into());
        }
        if self.max_bounces > 1024 || self.transparent_bounces > 1024 {
            return Err("bounce limits must not exceed 1024".into());
        }
        if self.threads > 1024 {
            return Err("too many threads".into());
        }
        if self.volume_step <= 0. || !self.volume_step.is_finite() {
            return Err("invalid volume step".into());
        }
        if [self.clamp_direct, self.clamp_indirect]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid radiance clamp".into());
        }
        if self.adaptive_threshold < 0.
            || !self.adaptive_threshold.is_finite()
            || !self.exposure.is_finite()
        {
            return Err("invalid threshold or exposure".into());
        }
        Ok(())
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub struct Pixel {
    pub color: Vec3,
    pub normal: Vec3,
    pub albedo: Vec3,
    pub depth: f32,
    pub alpha: f32,
    pub uv: Vec3,
    /// One-based indices from the first camera sample. Zero means no surface.
    pub object: u32,
    pub material: u32,
    pub direct: Vec3,
    pub indirect: Vec3,
    pub emission: Vec3,
    pub environment: Vec3,
    pub samples: u32,
    pub(crate) m2: f32,
}
impl Pixel {
    pub fn variance(&self) -> f32 {
        self.m2.max(0.) / (self.samples.max(2) - 1) as f32
    }
    fn push(&mut self, s: Sample) {
        if self.samples == 0 {
            self.object = s.object;
            self.material = s.material;
        }
        self.samples += 1;
        let f = 1. / self.samples as f32;
        let c = s.color();
        let delta = c - self.color;
        self.color += delta * f;
        self.m2 += delta.luminance() * (c - self.color).luminance();
        self.direct += (s.direct - self.direct) * f;
        self.indirect += (s.indirect - self.indirect) * f;
        self.emission += (s.emission - self.emission) * f;
        self.environment += (s.environment - self.environment) * f;
        self.normal += (s.normal - self.normal) * f;
        self.albedo += (s.albedo - self.albedo) * f;
        self.depth += (s.depth - self.depth) * f;
        self.alpha += (s.alpha - self.alpha) * f;
        self.uv += (s.uv - self.uv) * f;
    }
    fn converged(&self, s: &Settings) -> bool {
        s.adaptive_threshold > 0.
            && self.samples >= s.adaptive_min_samples.max(4)
            && self.samples.is_multiple_of(4)
            && (self.variance() / self.samples as f32).sqrt()
                <= s.adaptive_threshold * (0.01 + self.color.luminance())
    }
}
pub struct Film {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<Pixel>,
}
impl Film {
    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn pixels(&self) -> &[Pixel] {
        &self.pixels
    }
    pub fn total_samples(&self) -> u64 {
        self.pixels.iter().map(|p| p.samples as u64).sum()
    }

    /// Denoise on the specified device. Multi-GPU renders use the first
    /// adapter for postprocessing. Only combined color is changed.
    pub fn denoise_on(&mut self, device: crate::Device) -> Result<(), String> {
        let s = Settings {
            device,
            ..Default::default()
        };
        if let Some(&index) = s.devices()?.first() {
            #[cfg(feature = "vulkan")]
            match crate::gpu::denoise::filter(self, index) {
                Ok(colors) => {
                    for (p, c) in self.pixels.iter_mut().zip(colors) {
                        p.color = c;
                    }
                    return Ok(());
                }
                Err(e) if device == crate::Device::Auto => {
                    eprintln!("GPU denoising failed ({e}), using CPU")
                }
                Err(e) => return Err(e),
            }
            #[cfg(not(feature = "vulkan"))]
            return Err(format!("GPU {index} requested in a CPU-only build"));
        }
        self.denoise();
        Ok(())
    }
    /// Three edge-aware à trous iterations on the combined pass. Raw passes stay intact.
    pub fn denoise(&mut self) {
        let w = self.width as i32;
        let mut src: Vec<_> = self.pixels.iter().map(|p| p.color).collect();
        let mut dst = vec![ZERO; src.len()];
        let variance: Vec<_> = self
            .pixels
            .iter()
            .map(|p| p.variance() / p.samples.max(1) as f32)
            .collect();
        let kernel = [1., 4., 6., 4., 1.];
        for step in [1, 2, 4] {
            parallel_chunks(&mut dst, 0, 1024, |offset, chunk| {
                for (j, out) in chunk.iter_mut().enumerate() {
                    let i = offset + j;
                    let p = &self.pixels[i];
                    let x = i as i32 % w;
                    let y = i as i32 / w;
                    let mut sum = ZERO;
                    let mut total = 0.;
                    for dy in -2i32..=2 {
                        for dx in -2i32..=2 {
                            let (u, v) = (x + dx * step, y + dy * step);
                            if u < 0 || u >= w || v < 0 || v >= self.height as i32 {
                                continue;
                            }
                            let j = (u + v * w) as usize;
                            let q = &self.pixels[j];
                            let noise = (variance[i] + variance[j]).max(0.).sqrt();
                            let difference = (p.albedo - q.albedo).length() * 6.
                                + (p.normal - q.normal).length() * 6.
                                + (p.depth - q.depth).abs()
                                    / (0.001 + p.depth * 0.03 * step as f32)
                                + (src[i] - src[j]).length() / (0.04 + noise * 2.5)
                                + (p.alpha - q.alpha).abs() * 16.;
                            let w = kernel[(dx + 2) as usize]
                                * kernel[(dy + 2) as usize]
                                * (-difference).exp();
                            total += w;
                            sum += src[j] * w;
                        }
                    }
                    *out = sum / total;
                }
            });
            std::mem::swap(&mut src, &mut dst);
        }
        for (p, c) in self.pixels.iter_mut().zip(src) {
            p.color = c;
        }
    }
}

/// Render in batches. The callback receives a consistent preview and may stop early.
pub fn render_progressive(
    scene: &Scene,
    settings: &Settings,
    batch: u32,
    mut progress: impl FnMut(&Film, u32) -> bool,
) -> Result<Film, String> {
    settings.validate()?;
    scene.camera.validate()?;
    if batch == 0 {
        return Err("batch must be positive".into());
    }
    let indices = settings.devices()?;
    if !indices.is_empty() {
        #[cfg(feature = "vulkan")]
        {
            let mut started = false;
            let result = crate::gpu::kernel::render(scene, settings, &indices, batch, |film, n| {
                started = true;
                progress(film, n)
            });
            if settings.device != crate::Device::Auto || started || result.is_ok() {
                return result;
            }
            if let Err(e) = result {
                eprintln!("GPU startup failed ({e}), using CPU");
            }
        }
        #[cfg(not(feature = "vulkan"))]
        return Err("GPU requested in a CPU-only build".into());
    }
    let (width, height) = (settings.width, settings.height);
    let mut film = Film {
        width,
        height,
        pixels: vec![Pixel::default(); (width * height) as usize],
    };
    let mut end = 0;
    while end < settings.samples {
        end = end.saturating_add(batch).min(settings.samples);
        parallel_chunks(&mut film.pixels, settings.threads, 256, |start, pixels| {
            for (i, p) in pixels.iter_mut().enumerate() {
                let id = (start + i) as u32;
                let (x, y) = (id % width, id / width);
                while p.samples < end && !p.converged(settings) {
                    p.push(trace(scene, settings, x, y, p.samples));
                }
            }
        });
        if !progress(&film, end)
            || (settings.adaptive_threshold > 0.
                && end < settings.samples
                && film.pixels.iter().all(|p| p.converged(settings)))
        {
            break;
        }
    }
    Ok(film)
}
pub fn render(scene: &Scene, settings: &Settings) -> Result<Film, String> {
    render_progressive(scene, settings, settings.samples, |_, _| true)
}
