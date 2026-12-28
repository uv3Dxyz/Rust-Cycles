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
    parallel_aligned(values, threads, max_chunk, 1, 128, task)
}

/// Keep row boundaries intact for image encoders, sharing the same
/// worker scheduling and thread creation fallback as the tracer.
pub(crate) fn parallel_aligned<T: Send>(
    values: &mut [T],
    threads: usize,
    max_chunk: usize,
    alignment: usize,
    min_work: usize,
    task: impl Fn(usize, &mut [T]) + Sync,
) {
    let desired = if threads == 0 {
        thread::available_parallelism().map_or(1, usize::from)
    } else {
        threads
    };
    let workers = desired.min(values.len().div_ceil(min_work.max(alignment)));
    if workers < 2 {
        task(0, values);
        return;
    }
    let size = values
        .len()
        .div_ceil(workers * 12)
        .clamp(64, max_chunk)
        .next_multiple_of(alignment);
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
    fn push_color(&mut self, c: Vec3, alpha: f32) -> f32 {
        self.samples += 1;
        let f = 1. / self.samples as f32;
        let delta = c - self.color;
        self.color += delta * f;
        self.m2 += delta.luminance() * (c - self.color).luminance();
        self.alpha += (alpha - self.alpha) * f;
        f
    }
    fn push(&mut self, s: Sample, full: bool) {
        if full && self.samples == 0 {
            self.object = s.object;
            self.material = s.material;
        }
        let f = self.push_color(s.color(), s.alpha);
        if !full {
            return;
        }
        self.direct += (s.direct - self.direct) * f;
        self.indirect += (s.indirect - self.indirect) * f;
        self.emission += (s.emission - self.emission) * f;
        self.environment += (s.environment - self.environment) * f;
        self.normal += (s.normal - self.normal) * f;
        self.albedo += (s.albedo - self.albedo) * f;
        self.depth += (s.depth - self.depth) * f;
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
        self.filter(false)
    }

    /// Smooth only indirect illumination, preserving primary emission,
    /// highlights and direct shadows. Requires a full film. Uses CPU workers.
    pub fn denoise_indirect(&mut self) {
        if self.pixels.iter().all(|p| p.indirect == ZERO) {
            return;
        }
        self.filter(true)
    }

    fn filter(&mut self, indirect: bool) {
        let w = self.width as i32;
        let guide = if indirect { 10. } else { 6. };
        let mut src: Vec<_> = self
            .pixels
            .iter()
            .map(|p| if indirect { p.indirect } else { p.color })
            .collect();
        let mut dst = vec![ZERO; src.len()];
        let variance: Vec<_> = self
            .pixels
            .iter()
            .map(|p| p.variance() / p.samples.max(1) as f32)
            .collect();
        let kernel = [1., 4., 6., 4., 1.];
        for &step in if indirect {
            &[1, 2][..]
        } else {
            &[1, 2, 4][..]
        } {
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
                            let difference = (p.albedo - q.albedo).length() * guide
                                + (p.normal - q.normal).length() * guide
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
            p.color = if indirect {
                p.direct + p.emission + p.environment + c
            } else {
                c
            };
        }
    }
}

/// A scene and settings prepared for repeated renders. The scene is borrowed
/// immutably, so device buffers, pipelines and acceleration structures remain
/// valid until the renderer is dropped. Each invocation starts a new film.
pub struct Renderer<'a> {
    scene: &'a Scene,
    settings: Settings,
    primary: Option<crate::primary::Primary>,
    full: bool,
    #[cfg(feature = "vulkan")]
    gpu: Option<crate::gpu::kernel::Prepared>,
}
impl<'a> Renderer<'a> {
    pub fn new(scene: &'a Scene, settings: &Settings) -> Result<Self, String> {
        Self::prepare(scene, settings, true)
    }
    /// Prepare a renderer for combined RGBA, sample count and variance only.
    /// Other film passes stay at their default values. Use `new` instead
    /// when denoising or saving auxiliary passes.
    pub fn combined(scene: &'a Scene, settings: &Settings) -> Result<Self, String> {
        Self::prepare(scene, settings, false)
    }
    fn prepare(scene: &'a Scene, settings: &Settings, full: bool) -> Result<Self, String> {
        settings.validate()?;
        scene.camera.validate()?;
        let mut cpu = settings.device == crate::Device::Cpu;
        #[cfg(feature = "vulkan")]
        let gpu = if cpu {
            None
        } else {
            match crate::gpu::kernel::Prepared::new(scene, settings, full) {
                Ok(gpu) => Some(gpu),
                Err(e) if settings.device == crate::Device::Auto => {
                    eprintln!("GPU startup failed ({e}), using CPU");
                    cpu = true;
                    None
                }
                Err(e) => return Err(e),
            }
        };
        #[cfg(not(feature = "vulkan"))]
        if settings.device == crate::Device::Auto {
            cpu = true;
        } else if !cpu {
            return Err("GPU requested in a CPU-only build".into());
        }
        let primary = if cpu {
            crate::primary::Primary::build(scene, settings)
        } else {
            None
        };
        Ok(Self {
            scene,
            settings: settings.clone(),
            primary,
            full,
            #[cfg(feature = "vulkan")]
            gpu,
        })
    }
    /// Selected Vulkan adapters, or an empty slice for a CPU renderer.
    pub fn adapters(&self) -> &[(usize, crate::Adapter)] {
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            return &gpu.adapters;
        }
        &[]
    }
    pub fn render(&mut self, seed: u32) -> Result<Film, String> {
        self.render_progressive(seed, self.settings.samples, |_, _| true)
    }
    /// Render a new film in batches. Returning false stops at a consistent preview.
    pub fn render_progressive(
        &mut self,
        seed: u32,
        batch: u32,
        mut progress: impl FnMut(&Film, u32) -> bool,
    ) -> Result<Film, String> {
        if batch == 0 {
            return Err("batch must be positive".into());
        }
        self.settings.seed = seed;
        let settings = &self.settings;
        let scene = self.scene;
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &mut self.gpu {
            let mut started = false;
            let result = gpu.render(settings, batch, |film, n| {
                started = true;
                progress(film, n)
            });
            if settings.device != crate::Device::Auto || started || result.is_ok() {
                return result;
            }
            if let Err(e) = result {
                eprintln!("GPU render failed ({e}), using CPU");
            }
            self.gpu = None;
            self.primary = crate::primary::Primary::build(scene, settings);
        }
        let primary = &self.primary;
        let full = self.full;
        let empty = if scene.volumes.is_empty() && !scene.world.has_medium() {
            if settings.transparent {
                Some((ZERO, 0.))
            } else {
                scene.world.constant_emission().map(|v| (v, 1.))
            }
        } else {
            None
        };
        let unlit = primary.as_ref().zip(empty).filter(|_| {
            !full
                && scene
                    .objects
                    .iter()
                    .filter(|o| o.camera_visible)
                    .all(|o| !o.one_sided && scene.shaders[o.shader].coordinate_emission())
        });
        let (width, height) = (settings.width, settings.height);
        let rays = scene.camera.rays(width, height);
        let mut film = Film {
            width,
            height,
            pixels: vec![Pixel::default(); (width * height) as usize],
        };
        let mut end = 0;
        while end < settings.samples {
            end = end.saturating_add(batch).min(settings.samples);
            parallel_chunks(&mut film.pixels, settings.threads, 256, |start, pixels| {
                let mut material = crate::bsdf::Closure::new(ZERO);
                for (i, p) in pixels.iter_mut().enumerate() {
                    let id = (start + i) as u32;
                    let (x, y) = (id % width, id / width);
                    if let Some((sky, alpha)) = empty
                        && primary.as_ref().is_some_and(|cache| cache.empty(x, y))
                    {
                        // Every point in this pixel's footprint misses. A uniform
                        // background has an exact mean and zero variance at any budget.
                        p.color = sky;
                        if full {
                            p.environment = sky;
                        }
                        p.alpha = alpha;
                        p.samples = if settings.adaptive_threshold > 0. {
                            end.min(
                                settings
                                    .adaptive_min_samples
                                    .max(4)
                                    .min(settings.samples)
                                    .next_multiple_of(4),
                            )
                        } else {
                            end
                        };
                        continue;
                    }
                    let sampler = crate::sampling::PixelSampler::new(settings.seed, id);
                    if let Some((cache, sky)) = unlit {
                        while p.samples < end && !p.converged(settings) {
                            let ray = rays(x, y, &mut sampler.sample(p.samples));
                            let (c, a) = ray.map_or((ZERO, 0.), |r| {
                                cache.emission(scene, x, y, r).map_or(sky, |c| (c, 1.))
                            });
                            p.push_color(c, a);
                        }
                        continue;
                    }
                    while p.samples < end && !p.converged(settings) {
                        let mut rng = sampler.sample(p.samples);
                        let sample = rays(x, y, &mut rng).map_or_else(Sample::default, |ray| {
                            trace(
                                scene,
                                settings,
                                (x, y),
                                ray,
                                rng,
                                &mut material,
                                primary.as_ref(),
                            )
                        });
                        p.push(sample, full);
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
}
/// Render in batches. The callback receives a consistent preview and may stop early.
pub fn render_progressive(
    scene: &Scene,
    settings: &Settings,
    batch: u32,
    progress: impl FnMut(&Film, u32) -> bool,
) -> Result<Film, String> {
    if batch == 0 {
        return Err("batch must be positive".into());
    }
    Renderer::new(scene, settings)?.render_progressive(settings.seed, batch, progress)
}
pub fn render(scene: &Scene, settings: &Settings) -> Result<Film, String> {
    render_progressive(scene, settings, settings.samples, |_, _| true)
}
#[test]
fn filtering_indirect_preserves_direct_and_raw_passes() {
    let mut film = Film {
        width: 3,
        height: 1,
        pixels: vec![
            Pixel {
                samples: 16,
                alpha: 1.,
                m2: 1.,
                ..Default::default()
            };
            3
        ],
    };
    film.pixels[1].color = X * 10.;
    film.denoise_indirect();
    assert_eq!(film.pixels[1].color, X * 10.);
    film.pixels[1].direct = X * 10.;
    film.pixels[1].emission = Y;
    film.pixels[1].indirect = Z * 0.1;
    film.pixels[1].color += Y + Z * 0.1;
    let raw = film.pixels.clone();
    film.denoise_indirect();
    let center = film.pixels[1].color;
    assert_eq!((center.0, center.1), (10., 1.));
    assert!(center.2 > 0. && center.2 < 0.1);
    for (p, original) in film.pixels.iter().zip(raw) {
        assert_eq!(
            Pixel {
                color: original.color,
                ..*p
            },
            original
        );
    }
}
