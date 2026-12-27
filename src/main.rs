use rust_cycles::{
    BakePass, BlendOptions, Device, Pass, Renderer, View, adapters, bake, blend_scenes, load,
    load_blend_with, parse_scene,
};
use std::{env, path::PathBuf, process::ExitCode, time::Instant};

const HELP: &str = "cycles [OPTIONS] [SCENE.blend | SCENE.xml]
Without a scene, render the embedded chess scene with filmic display and denoising.

  -o, --output PATH         PNG, PPM, PFM or EXR (default render.png)
  -s, --samples N           Maximum paths per pixel
  -t, --threads N           Number of CPU workers (0 = automatic)
      --list-scenes         List scenes stored in a .blend file and exit
      --scene NAME          Select a Blender scene by name
      --camera NAME         Select a Blender camera object by name
      --width N             Output width
      --height N            Output height
      --bounces N           Maximum scattering events
      --seed N              Random seed
      --adaptive X          Relative error target (0 disables)
      --exposure EV         Display exposure in stops
      --view NAME           standard, filmic, reinhard, linear
      --pass NAME           combined, direct, indirect, emission, environment,
                            normal, albedo, depth, variance, samples, alpha,
                            uv, object, material, all (EXR)
      --transparent         Hide world on camera rays
      --denoise             Filter the combined pass
      --denoise-indirect    Filter indirect illumination only (CPU filter)
      --no-denoise          Leave the combined pass unfiltered
      --batch N             Progress update interval in samples
      --device NAME         AUTO (default), CPU, GPU, GPU:N or GPU:ALL
      --list-devices        Show available Vulkan GPUs
      --compute-only        Use compute traversal even on ray query devices
      --bake NAME           Bake albedo, normal (world), emission or ao in UV space
      --object N            Zero-based object to bake (default 0)
  -h, --help                Show this help
  -V, --version             Show version";

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let mut input = None;
    let (mut scene_name, mut camera_name, mut list_scenes) = (None, None, false);
    let mut output = PathBuf::from("render.png");
    let mut view = None;
    let mut pass = Pass::Combined;
    let (mut transparent, mut denoise) = (false, None);
    let mut indirect = false;
    let mut batch = 16;
    let mut device = Device::Auto;
    let mut hardware = true;
    let mut baking = None;
    let mut object = None;
    let mut overrides = vec![];
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "-V" | "--version" => {
                println!("rust-cycles {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "-o" | "--output" => output = value()?.into(),
            "--transparent" => transparent = true,
            "--scene" => scene_name = Some(value()?),
            "--camera" => camera_name = Some(value()?),
            "--list-scenes" => list_scenes = true,
            "--denoise" | "--denoise-indirect" => {
                denoise = Some(true);
                indirect = arg == "--denoise-indirect";
            }
            "--no-denoise" => denoise = Some(false),
            "--batch" => batch = value()?.parse().map_err(|_| "invalid batch size")?,
            "--compute-only" => hardware = false,
            "--object" => {
                object = Some(
                    value()?
                        .parse::<usize>()
                        .map_err(|_| "invalid bake object index")?,
                )
            }
            "--bake" => {
                baking = Some(match value()?.as_str() {
                    "albedo" => BakePass::Albedo,
                    "normal" => BakePass::Normal,
                    "emission" => BakePass::Emission,
                    "ao" => BakePass::AmbientOcclusion,
                    v => return Err(format!("unknown bake mode '{v}'")),
                })
            }
            "--list-devices" => {
                println!("CPU    Rust CPU path tracer");
                match adapters() {
                    Ok(list) => {
                        for (i, a) in list.iter().enumerate() {
                            println!(
                                "GPU:{i}  {} (Vulkan{})",
                                a.name,
                                if a.ray_query { ", ray queries" } else { "" }
                            );
                        }
                    }
                    Err(e) => eprintln!("{e}"),
                }
                return Ok(());
            }
            "--device" => {
                let name = value()?.to_ascii_lowercase();
                device = match name.as_str() {
                    "auto" => Device::Auto,
                    "cpu" => Device::Cpu,
                    "gpu" | "vulkan" => Device::Gpu(0),
                    "gpu:all" => Device::AllGpus,
                    _ => Device::Gpu(
                        name.strip_prefix("gpu:")
                            .and_then(|v| v.parse().ok())
                            .ok_or("expected CPU, AUTO, GPU, GPU:N or GPU:ALL")?,
                    ),
                };
            }
            "--view" => {
                view = Some(match value()?.as_str() {
                    "linear" => View::Linear,
                    "standard" => View::Standard,
                    "filmic" => View::Filmic,
                    "reinhard" => View::Reinhard,
                    v => return Err(format!("unknown view '{v}'")),
                })
            }
            "--pass" => {
                pass = match value()?.as_str() {
                    "combined" => Pass::Combined,
                    "all" => Pass::All,
                    "direct" => Pass::Direct,
                    "indirect" => Pass::Indirect,
                    "emission" => Pass::Emission,
                    "environment" => Pass::Environment,
                    "albedo" => Pass::Albedo,
                    "normal" => Pass::Normal,
                    "depth" => Pass::Depth,
                    "variance" => Pass::Variance,
                    "samples" => Pass::Samples,
                    "alpha" => Pass::Alpha,
                    "object" => Pass::Object,
                    "material" => Pass::Material,
                    "uv" => Pass::Uv,
                    v => return Err(format!("unknown pass '{v}'")),
                }
            }
            "--width" | "--height" | "-s" | "--samples" | "-t" | "--threads" | "--seed"
            | "--bounces" | "--adaptive" | "--exposure" => overrides.push((arg.clone(), value()?)),
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option '{flag}' (try --help)"));
            }
            _ => {
                if input.replace(PathBuf::from(arg)).is_some() {
                    return Err("expected one scene path".into());
                }
            }
        }
    }
    let is_blend = input
        .as_ref()
        .and_then(|p| p.extension())
        .is_some_and(|s| s.eq_ignore_ascii_case("blend"));
    if !is_blend && (list_scenes || scene_name.is_some() || camera_name.is_some()) {
        return Err("--list-scenes, --scene and --camera require a .blend file".into());
    }
    if list_scenes {
        for name in blend_scenes(input.unwrap())? {
            println!("{name}");
        }
        return Ok(());
    }
    let timer = Instant::now();
    let demo = input.is_none();
    if object.is_some() && baking.is_none() {
        return Err("--object requires --bake".into());
    }
    if baking.is_some() && pass != Pass::Combined {
        return Err("--bake and --pass cannot be combined".into());
    }
    let view = view.unwrap_or(match baking {
        Some(BakePass::Normal | BakePass::AmbientOcclusion) => View::Linear,
        None if demo => View::Filmic,
        _ => View::Standard,
    });
    if pass == Pass::All
        && !output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("exr"))
    {
        return Err("--pass all requires an .exr output".into());
    }
    let read_scene = || {
        if let Some(path) = input {
            if is_blend {
                let dim = |key: &str| {
                    overrides
                        .iter()
                        .rev()
                        .find(|(k, _)| k == key)
                        .map(|(_, v)| v.parse().map_err(|_| format!("invalid {key} '{v}'")))
                        .transpose()
                };
                let opts = BlendOptions {
                    scene: scene_name.as_deref(),
                    camera: camera_name.as_deref(),
                    width: dim("--width")?,
                    height: dim("--height")?,
                };
                let (scene, settings, report) = load_blend_with(path, opts)?;
                eprintln!(
                    "Blender {}.{}, scene '{}'",
                    report.version / 100,
                    report.version % 100,
                    report.scene_name
                );
                for w in report.warnings {
                    eprintln!("Warning: {w}");
                }
                Ok((scene, settings))
            } else {
                load(path)
            }
        } else {
            parse_scene(include_str!("../scenes/chess.xml"), ".")
        }
    };
    // Enumerate adapters while parsing the file and building CPU geometry.
    // A failed probe is retried by normal renderer setup, which handles
    // explicit device errors and automatic CPU fallback. Always join on
    // import errors, before the CLI releases the device pool.
    let (scene, mut s) = std::thread::scope(|scope| {
        if cfg!(feature = "vulkan") && device != Device::Cpu {
            let _ = std::thread::Builder::new().spawn_scoped(scope, adapters);
        }
        read_scene()
    })?;
    for (flag, v) in overrides {
        let invalid = |_| format!("invalid {flag} '{v}'");
        match flag.as_str() {
            "--width" => s.width = v.parse().map_err(invalid)?,
            "--height" => s.height = v.parse().map_err(invalid)?,
            "-s" | "--samples" => s.samples = v.parse().map_err(invalid)?,
            "-t" | "--threads" => s.threads = v.parse().map_err(invalid)?,
            "--seed" => s.seed = v.parse().map_err(invalid)?,
            "--bounces" => s.max_bounces = v.parse().map_err(invalid)?,
            "--adaptive" => {
                s.adaptive_threshold = v.parse().map_err(|_| format!("invalid threshold '{v}'"))?
            }
            "--exposure" => {
                s.exposure = v.parse().map_err(|_| format!("invalid exposure '{v}'"))?
            }
            _ => unreachable!(),
        }
    }
    s.transparent |= transparent;
    s.device = device;
    s.hardware_ray_tracing = hardware;
    let denoise =
        denoise.unwrap_or(demo && baking.is_none()) && matches!(pass, Pass::Combined | Pass::All);
    let mut renderer = if baking.is_none() {
        Some(if pass == Pass::Combined && !denoise {
            Renderer::combined(&scene, &s)?
        } else {
            Renderer::new(&scene, &s)?
        })
    } else {
        None
    };
    let selected = if let Some(r) = &renderer {
        r.adapters().to_vec()
    } else {
        // Baking has a separate UV kernel and device setup.
        match device {
            Device::Cpu => Vec::new(),
            Device::Auto => adapters()
                .unwrap_or_default()
                .into_iter()
                .enumerate()
                .take(1)
                .collect(),
            Device::Gpu(i) => vec![(
                i,
                adapters()?
                    .into_iter()
                    .nth(i)
                    .ok_or_else(|| format!("GPU {i} unavailable. Use --list-devices."))?,
            )],
            Device::AllGpus => adapters()?.into_iter().enumerate().collect(),
        }
    };
    if selected.is_empty() {
        eprintln!("CPU");
    }
    for (i, a) in selected {
        let mode =
            if a.ray_query && hardware && matches!(baking, None | Some(BakePass::AmbientOcclusion))
            {
                ", ray queries supported"
            } else {
                ", compute"
            };
        eprintln!("GPU:{i} {} (Vulkan{mode})", a.name);
    }
    eprintln!(
        "{} objects, {} x {}, {} spp",
        scene.object_count(),
        s.width,
        s.height,
        s.samples
    );
    let mut film = if let Some(mode) = baking {
        bake(&scene, &s, object.unwrap_or(0), mode)?
    } else {
        renderer
            .as_mut()
            .unwrap()
            .render_progressive(s.seed, batch, |_, n| {
                eprintln!(
                    "{n}/{} samples ({:.2}s)",
                    s.samples,
                    timer.elapsed().as_secs_f32()
                );
                true
            })?
    };
    drop(renderer);
    if denoise && indirect {
        film.denoise_indirect();
    } else if denoise {
        film.denoise_on(s.device)?;
    }
    film.save(&output, pass, view, s.exposure)
        .map_err(|e| format!("{}: {e}", output.display()))?;
    eprintln!(
        "Saved {} in {:.2}s ({} paths)",
        output.display(),
        timer.elapsed().as_secs_f32(),
        film.total_samples()
    );
    Ok(())
}
fn main() -> ExitCode {
    let result = run();
    rust_cycles::clear_gpu_cache();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("cycles: {e}");
            ExitCode::FAILURE
        }
    }
}
