//! Compare a Rust render with a scene-linear reference.
//! Creating the reference is independent of the renderer and this example.
//! Separate jobs with --next to measure several scenes in a single process.
use rust_cycles::{BlendOptions, Device, Image, Pass, Renderer, View, load_blend_with};
use std::{env, path::Path, time::Instant};

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let result = args.split(|s| s == "--next").try_for_each(compare);
    rust_cycles::clear_gpu_cache();
    result
}

fn compare(args: &[String]) -> Result<(), String> {
    let (args, flags) = args.split_at(args.len().min(8));
    let [scene, reference, output, device, w, h, spp, repeats] = args else {
        return Err("expected FILE.blend REFERENCE.exr OUTPUT.exr CPU|GPU:N WIDTH HEIGHT SAMPLES RUNS [--reuse] [--adaptive=X] [--denoise|--denoise-indirect] [--next ...]".into());
    };
    let mut reuse = false;
    let mut filter = None;
    let mut adaptive = None;
    for flag in flags {
        match flag.as_str() {
            "--reuse" if !reuse => reuse = true,
            "--denoise" | "--denoise-indirect" if filter.is_none() => filter = Some(flag.as_str()),
            arg if adaptive.is_none() && arg.starts_with("--adaptive=") => {
                adaptive = Some(
                    arg[11..]
                        .parse::<f32>()
                        .map_err(|_| "invalid adaptive threshold")?,
                )
            }
            _ => return Err(format!("invalid or repeated flag {flag}")),
        }
    }
    println!(
        "job {scene} {device} {spp} spp filter {} adaptive {}",
        filter.unwrap_or("none"),
        adaptive.unwrap_or(0.)
    );
    if !output.ends_with(".exr")
        || reference == output
        || std::fs::canonicalize(reference)
            .is_ok_and(|p| Some(p) == std::fs::canonicalize(output).ok())
    {
        return Err("use a separate .exr output file".into());
    }
    let num = |s: &str| {
        s.parse::<u32>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("expected positive integer, got {s}"))
    };
    let (width, height, samples, runs) = (num(w)?, num(h)?, num(spp)?, num(repeats)?);
    let dev = match device.as_str() {
        "CPU" => Device::Cpu,
        d => Device::Gpu(
            d.strip_prefix("GPU:")
                .and_then(|v| v.parse().ok())
                .ok_or("expected CPU or GPU:N")?,
        ),
    };
    let expected = Image::read(Path::new(reference), true)?;
    if (expected.width, expected.height) != (width as usize, height as usize) {
        return Err("reference dimensions differ".into());
    }
    let start = Instant::now();
    let (scene, mut s, report) = load_blend_with(
        scene,
        BlendOptions {
            width: Some(width),
            height: Some(height),
            ..Default::default()
        },
    )?;
    for warning in report.warnings {
        eprintln!("warning {warning}");
    }
    s.device = dev;
    s.samples = samples;
    s.max_bounces = 6;
    s.volume_bounces = 6;
    s.transparent_bounces = 32;
    s.rr_start = 4;
    s.seed = 0;
    s.adaptive_threshold = adaptive.unwrap_or(0.);
    s.adaptive_min_samples = 16;
    let load_ms = elapsed(start);
    println!("load_ms {load_ms:.3}");
    let mut prepared = None;
    for i in 0..runs {
        let t = Instant::now();
        let prepare = || {
            if filter.is_some() {
                Renderer::new(&scene, &s)
            } else {
                Renderer::combined(&scene, &s)
            }
        };
        let mut film = if reuse {
            if prepared.is_none() {
                prepared = Some(prepare()?);
            }
            prepared.as_mut().unwrap().render(s.seed)?
        } else {
            prepare()?.render(s.seed)?
        };
        match filter {
            Some("--denoise-indirect") => film.denoise_indirect(),
            Some(_) => film.denoise_on(dev)?,
            None => {}
        }
        let render_ms = elapsed(t);
        film.save(output, Pass::Combined, View::Linear, 0.)
            .map_err(|e| e.to_string())?;
        let total = elapsed(t);
        let count = film.total_samples();
        let pixels = u64::from(width) * u64::from(height);
        let max = pixels * u64::from(samples);
        let min = if s.adaptive_threshold > 0. {
            pixels * u64::from(s.adaptive_min_samples.min(samples))
        } else {
            max
        };
        if !(min..=max).contains(&count) {
            return Err("unexpected sample count".into());
        }
        println!("run {i} render_ms {render_ms:.3} total_ms {total:.3} samples {count}");
    }
    drop(prepared);
    let actual = Image::read(Path::new(output), true)?;
    let (mut error, mut norm, mut alpha) = (0f64, 0f64, 0f64);
    for (&(a, x), &(b, y)) in actual.pixels.iter().zip(&expected.pixels) {
        if !a.finite() || !b.finite() || !x.is_finite() || !y.is_finite() {
            return Err("non-finite sample in EXR comparison".into());
        }
        error += (a - b).length() as f64;
        norm += b.length() as f64;
        alpha += (x - y).abs() as f64;
    }
    if norm == 0. {
        return Err("reference has zero RGB energy".into());
    }
    println!(
        "relative_rgb_pct {:.4} alpha_mae {:.6}",
        100. * error / norm,
        alpha / actual.pixels.len() as f64
    );
    Ok(())
}
