//! Compare a fixed-sample Rust render with a scene-linear reference.
//! Creating the reference is independent of the renderer and this example.
use rust_cycles::{BlendOptions, Device, Image, Pass, Renderer, View, load_blend_with};
use std::{env, path::Path, time::Instant};

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn main() -> Result<(), String> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    let reuse = args.last().is_some_and(|s| s == "--reuse");
    if reuse {
        args.pop();
    }
    let [scene, reference, output, device, w, h, spp, repeats] = args.as_slice() else {
        return Err("expected FILE.blend REFERENCE.exr OUTPUT.exr CPU|GPU:N WIDTH HEIGHT SAMPLES RUNS [--reuse]".into());
    };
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
    s.adaptive_threshold = 0.;
    let load_ms = elapsed(start);
    println!("load_ms {load_ms:.3}");
    let mut prepared = None;
    for i in 0..runs {
        let t = Instant::now();
        let film = if reuse {
            if prepared.is_none() {
                prepared = Some(Renderer::combined(&scene, &s)?);
            }
            prepared.as_mut().unwrap().render(s.seed)?
        } else {
            Renderer::combined(&scene, &s)?.render(s.seed)?
        };
        let render_ms = elapsed(t);
        film.save(output, Pass::Combined, View::Linear, 0.)
            .map_err(|e| e.to_string())?;
        let total = elapsed(t);
        let count = film.total_samples();
        if count != u64::from(width) * u64::from(height) * u64::from(samples) {
            return Err("unexpected sample count".into());
        }
        println!("run {i} render_ms {render_ms:.3} total_ms {total:.3} samples {count}");
    }
    drop(prepared);
    rust_cycles::clear_gpu_cache();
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
