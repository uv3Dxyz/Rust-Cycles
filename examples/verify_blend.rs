//! Compare linear CPU and Vulkan output for a directory of user-supplied scenes.
//! cargo run --release --example verify_blend -- path/to/scenes 0
use rust_cycles::*;
use std::path::Path;

fn compare(path: &Path, index: usize) -> Result<f64, String> {
    let (scene, mut s, report) = load_blend(path)?;
    for warning in report.warnings {
        eprintln!("{}: {warning}", report.scene_name);
    }
    s.width = 80;
    s.height = 80;
    s.samples = 4;
    s.device = Device::Cpu;
    let a = render(&scene, &s)?;
    s.device = Device::Gpu(index);
    let b = render(&scene, &s)?;
    let mut sum = 0.;
    let mut energy = 0.;
    for (u, v) in a.pixels().iter().zip(b.pixels()) {
        if !u.color.finite()
            || !v.color.finite()
            || u.samples != s.samples
            || v.samples != s.samples
        {
            return Err("invalid or incomplete render".into());
        }
        sum += f64::from((u.color - v.color).length());
        energy += f64::from(u.color.length());
    }
    Ok(sum / energy.max(1e-8))
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("expected a directory of .blend files and optional adapter index")?;
    let idx = args
        .next()
        .unwrap_or_else(|| "0".into())
        .parse()
        .map_err(|_| "invalid adapter index")?;
    let mut paths = vec![];
    for file in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let path = file.map_err(|e| e.to_string())?.path();
        if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("blend"))
        {
            paths.push(path);
        }
    }
    if paths.is_empty() {
        return Err("no .blend files found".into());
    }
    paths.sort();
    let mut near = 0;
    let mut failed = 0;
    for path in &paths {
        match compare(path, idx) {
            Ok(err) => {
                println!("{} {:.4}%", path.display(), err * 100.);
                if err < 0.01 {
                    near += 1;
                }
            }
            Err(e) => {
                eprintln!("{} failed: {e}", path.display());
                failed += 1;
            }
        }
    }
    println!(
        "{near}/{} scenes below 1% relative error, {failed} failed",
        paths.len()
    );
    if failed > 0 {
        Err("some scenes failed to render".into())
    } else {
        Ok(())
    }
}
