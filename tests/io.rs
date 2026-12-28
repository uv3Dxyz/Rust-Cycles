use rust_cycles::*;
use std::{fs, path::PathBuf, process::Command};

fn fixtures(name: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("test-scenes")
        .join(name);
    fs::create_dir_all(&path).unwrap();
    path
}
#[test]
fn exr_rejects_nonfinite_color_and_alpha() {
    let path = fixtures("invalid-exr").join("color.exr");
    let (scene, settings) = parse_scene(
        "<cycles><camera width='1' height='1'/><background color='1'/></cycles>",
        ".",
    )
    .unwrap();
    render(&scene, &settings)
        .unwrap()
        .save(&path, Pass::Combined, View::Linear, 0.)
        .unwrap();
    let data = fs::read(&path).unwrap();
    let start = data.len() - 16;
    for channel in 0..4 {
        let mut bytes = data.clone();
        let p = start + channel * 4;
        bytes[p..p + 4].copy_from_slice(
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN][channel].to_le_bytes(),
        );
        fs::write(&path, bytes).unwrap();
        assert!(
            Image::read(&path, true)
                .err()
                .unwrap()
                .contains("non-finite")
        );
    }
}
#[test]
fn layered_exr_has_named_passes_and_linear_hdr_color() {
    let dir = fixtures("layers");
    let (scene, mut s) = load("scenes/room.xml").unwrap();
    s.width = 32;
    s.height = 32;
    s.samples = 4;
    let film = render(&scene, &s).unwrap();
    let file = dir.join("passes.exr");
    film.save(&file, Pass::All, View::Filmic, 5.).unwrap();
    let bytes = fs::read(&file).unwrap();
    for channel in [
        "Normal.X",
        "Samples.Y",
        "Direct.G",
        "Emission.B",
        "Depth.Z",
        "Variance.Y",
        "UV.U",
        "IndexMA.X",
        "IndexOB.X",
    ] {
        assert!(
            bytes
                .windows(channel.len())
                .any(|x| x == channel.as_bytes())
        );
    }
    assert!(
        film.save(dir.join("invalid.png"), Pass::All, View::Linear, 0.)
            .is_err()
    );
    let (world, settings) = parse_scene(
        "<cycles><camera width='1' height='1'/><background>
        <image_texture name='img' filename='passes.exr' vector='.515625 .515625 0'/>
        <background name='bg'/><connect from='img color' to='bg color'/>
        <connect from='bg background' to='output surface'/></background></cycles>",
        &dir,
    )
    .unwrap();
    let back = render(&world, &settings).unwrap();
    assert_eq!(back.pixels()[0].color, film.pixels()[15 * 32 + 16].color);
    assert!(film.pixels().iter().any(|p| p.emission.peak() > 1.));
}

#[test]
fn written_images_can_be_used_as_textures() {
    let dir = fixtures("roundtrip");
    let (scene, mut s) =
        parse_scene("<cycles><background color='.2 .5 .8'/></cycles>", &dir).unwrap();
    s.width = 161;
    s.height = 130;
    s.samples = 1;
    let film = render(&scene, &s).unwrap();
    for ext in ["png", "ppm", "pfm", "exr"] {
        let path = dir.join(format!("texture.{ext}"));
        film.save(&path, Pass::Combined, View::Standard, 0.)
            .unwrap();
        let xml = format!(
            "<cycles>
            <background>
                <environment_texture name='image' filename='texture.{ext}'/>
                <background name='bg'/>
                <connect from='image color' to='bg color'/>
                <connect from='bg background' to='output surface'/>
            </background>
        </cycles>"
        );
        let (scene, _) = parse_scene(&xml, &dir).unwrap();
        let back = render(
            &scene,
            &Settings {
                width: 7,
                height: 5,
                ..s.clone()
            },
        )
        .unwrap();
        let error = if matches!(ext, "png" | "ppm") {
            0.008
        } else {
            1e-6
        };
        assert!(
            back.pixels()
                .iter()
                .all(|p| (p.color - Vec3(0.2, 0.5, 0.8)).length() < error),
            "{ext}"
        );
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(parse_scene(&xml, &dir).is_err(), "accepted truncated {ext}");
    }
}

#[test]
fn included_obj_uv_normals_and_material_override() {
    let dir = fixtures("relative");
    fs::create_dir_all(dir.join("assets")).unwrap();
    fs::write(
        dir.join("assets/quad.obj"),
        "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0
vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1
f -4/1/1 -3/2/1 -2/3/1 -1/4/1\n",
    )
    .unwrap();
    fs::write(
        dir.join("assets/pattern.ppm"),
        "P3\n# red then green\n2 1\n255\n255 0 0 0 255 0\n",
    )
    .unwrap();
    fs::write(
        dir.join("assets/part.xml"),
        "<cycles>
        <shader name='paint'>
           <image_texture name='map' filename='pattern.ppm'/>
           <emission name='surface'/>
           <connect from='map color' to='surface color'/>
           <connect from='surface emission' to='output surface'/>
        </shader>
        <obj src='quad.obj' shader='paint' name='quad'/>
    </cycles>",
    )
    .unwrap();
    let scene_path = dir.join("scene.xml");
    fs::write(
        &scene_path,
        "<cycles>
        <camera type='orthographic' ortho_scale='2' width='40' height='20'/>
        <shader name='blue'><emission color='0 0 1'/></shader>
        <transform translate='-1 0 3'><include src='assets/part.xml'/></transform>
        <transform translate='1 0 3'><instance ref='quad' shader='blue'/></transform>
    </cycles>",
    )
    .unwrap();
    let (scene, s) = load(&scene_path).unwrap();
    let film = render(&scene, &s).unwrap();
    assert!(film.pixels()[5].color.0 > 0.9);
    assert!(film.pixels()[15].color.1 > 0.9);
    assert_eq!(film.pixels()[34].color, Z);
    assert_eq!(film.pixels()[34].normal, -Z);
}

#[test]
fn standalone_cli_renders_without_search_path_or_scene_files() {
    let dir = fixtures("standalone");
    let exe = env!("CARGO_BIN_EXE_cycles");
    let result = Command::new(exe)
        .env("PATH", "")
        .current_dir(&dir)
        .args([
            "--width",
            "48",
            "--height",
            "32",
            "--samples",
            "2",
            "--threads",
            "2",
            "--output",
            "demo.png",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = fs::read(dir.join("demo.png")).unwrap();
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&bytes[16..24], &[0, 0, 0, 48, 0, 0, 0, 32]);
    let invalid = Command::new(exe)
        .args(["--samples", "0"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!invalid.status.success());
}

#[test]
fn subdivision_and_motion_blur_change_the_silhouette() {
    let xml = "<cycles>
       <camera type='orthographic' ortho_scale='4' width='32' height='32'/>
       <film transparent='true'/>
       <shader name='white'><emission/></shader>
       <mesh shader='white' motion='1 0 0' subdivision='catmull-clark' levels='2'
          P='-1 -1 3  1 -1 3  1 1 3  -1 1 3' verts='0 1 2 3' nverts='4'/>
    </cycles>";
    let (scene, s) = parse_scene(xml, ".").unwrap();
    let film = render(&scene, &s).unwrap();
    let row = &film.pixels()[32 * 16..];
    assert!(row[11].alpha > 0. && row[11].alpha < 1.);
    assert_eq!(row[19].alpha, 1.);
    assert_eq!(film.pixels()[8 * 32 + 8].alpha, 0.);
}

#[test]
fn photon_caustics_add_energy_inside_glass_shadows() {
    let (scene, mut s) = parse_scene(
        "<cycles>
       <camera type='orthographic' position='0 6 0' target='0 0 0' up='0 0 1' ortho_scale='3'/>
       <integrator caustic_photons='60000' caustic_radius='.13'/>
       <shader name='glass'><glass_bsdf color='1' ior='1.5'/></shader>
       <sphere center='0 1.4 0' radius='1' shader='glass' camera_visible='false'/>
       <mesh P='-3 0 -3  -3 0 3  3 0 3  3 0 -3' verts='0 1 2 3' nverts='4'/>
       <light type='point' position='0 5 0' strength='90'/>
    </cycles>",
        ".",
    )
    .unwrap();
    s.width = 16;
    s.height = 16;
    s.samples = 2;
    let film = render(&scene, &s).unwrap();
    let center = film.pixels()[8 * 16 + 8];
    assert!(center.indirect.peak() > 0.03);
    assert_eq!(center.direct, ZERO);
}
