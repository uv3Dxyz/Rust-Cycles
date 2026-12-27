use rust_cycles::*;

const PLANE: &str = r#"<cycles>
<camera type="orthographic" ortho_scale="1" width="13" height="9"/>
<integrator samples="8" max_bounce="2"/>
<shader name="paint" displacement_method="true">
  <value name="height" value=".75"/>
  <displacement name="disp" scale=".4" midlevel=".5"/>
  <connect from="height value" to="disp height"/>
  <connect from="disp displacement" to="output displacement"/>
  <invert name="inv" color=".75 .5 .25"/>
  <diffuse_bsdf name="surface"/>
  <connect from="inv color" to="surface color"/>
  <connect from="surface bsdf" to="output surface"/>
</shader>
<mesh shader="paint" dicing_rate="3" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3"
    verts="0 1 2 3" nverts="4" uv="0 0 0 1 1 1 1 0"/>
<light type="point" position=".25 .25 0" strength="300"/>
</cycles>"#;

const NESTED: &str = r#"<cycles>
<camera width="8" height="5" type="orthographic" ortho_scale=".01"/>
<integrator samples="2"/>
<background color="1"/>
<shader name="outer">
  <absorption_volume name="a" color="0 1 1" density=".5"/>
  <connect from="a volume" to="output volume"/>
</shader>
<shader name="inner">
  <absorption_volume name="a" color="1 0 1" density="1.5"/>
  <connect from="a volume" to="output volume"/>
</shader>
<sphere radius="4" shader="outer"/>
<sphere radius="1" center="0 0 2" shader="inner"/>
</cycles>"#;
fn near(actual: Vec3, want: Vec3, eps: f32) {
    assert!((actual - want).length() < eps, "{actual:?} vs {want:?}");
}
fn nested(device: Device) {
    let (scene, mut s) = parse_scene(NESTED, ".").unwrap();
    s.device = device;
    for p in render(&scene, &s).unwrap().pixels() {
        near(p.color, Vec3((-1f32).exp(), (-3f32).exp(), 1.), 0.0002);
    }
}
#[test]
fn camera_inside_nested_volumes() {
    nested(Device::Cpu);
}
fn brushed(device: Device, angle: f32, distribution: &str) -> Vec3 {
    let (scene,mut s)=parse_scene(&format!(r#"<cycles>
      <camera type="orthographic" ortho_scale=".001" width="1" height="1"/>
      <integrator samples="8" max_bounce="1"/>
      <shader name="brass"><anisotropic_bsdf color="1 .6 .2" roughness=".45" anisotropy=".8" rotation="{angle}" distribution="{distribution}"/></shader>
      <mesh shader="brass" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4" uv="0 0 0 1 1 1 1 0"/>
      <light type="point" position="1.3 0 0" strength="100"/>
    </cycles>"#),".").unwrap();
    s.device = device;
    render(&scene, &s).unwrap().pixels()[0].direct
}
#[test]
fn anisotropy_rotates_highlights() {
    for model in ["ggx", "beckmann"] {
        let aligned = brushed(Device::Cpu, 0., model);
        let perpendicular = brushed(Device::Cpu, 0.25, model);
        assert!(aligned.0 > perpendicular.0 * 3.);
    }
}
#[test]
fn displaced_geometry_and_bake_uvs() {
    let (scene, s) = parse_scene(PLANE, ".").unwrap();
    for p in render(&scene, &s).unwrap().pixels() {
        assert!((p.depth - 2.9).abs() < 0.0001);
        assert!(p.color.peak() > 0.1);
        assert_eq!((p.object, p.material), (1, 2));
        assert!(p.uv.0 > 0. && p.uv.0 < 1. && p.uv.1 > 0. && p.uv.1 < 1.);
    }
    for (mode, want) in [
        (BakePass::Normal, Vec3(0.5, 0.5, 0.)),
        (BakePass::Albedo, Vec3(0.25, 0.5, 0.75)),
        (BakePass::AmbientOcclusion, ONE),
        (BakePass::Emission, ZERO),
    ] {
        for p in bake(&scene, &s, 0, mode).unwrap().pixels() {
            near(p.color, want, 1e-5);
            assert_eq!(p.alpha, 1.);
        }
    }
    assert!(bake(&scene, &s, 1, BakePass::Albedo).is_err());
}
#[test]
fn strand_sets_and_subsurface_walk() {
    let (scene,s)=parse_scene(r#"<cycles>
    <camera width="17" height="11"/>
    <background color=".35"/>
    <integrator samples="8"/>
    <shader name="wax"><subsurface_scattering color=".95 .78 .4" scale=".27"/></shader>
    <sphere shader="wax" center="0 0 3"/>
    <shader name="hair"><principled_hair_bsdf color=".4 .2 .1"/></shader>
    <hair shader="hair" nverts="3 3" P="-.8 -1 2 -.4 0 1.7 -.8 1 2 .8 -1 2 .4 0 1.7 .8 1 2" radius=".15 .02"/>
    </cycles>"#,".").unwrap();
    let film = render(&scene, &s).unwrap();
    assert!(film.pixels().iter().any(|p| p.object == 2));
    assert!(
        film.pixels()
            .iter()
            .any(|p| p.color.0 > p.color.2 && p.color.2 > 0. && p.object == 0)
    );
    for malformed in [
        "<curve P='0 0 0 1 0 0' basis='bezier'/>",
        "<hair P='0 0 0 1 0 0' radius='-1'/>",
        "<curve P='0 0 0 1 1 1' nverts='3'/>",
        "<sphere dicing_rate='0'/>",
    ] {
        assert!(parse_scene(&format!("<cycles>{malformed}</cycles>"), ".").is_err());
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "runs real Vulkan ray query and compute kernels"]
fn device_matches_reference_on_each_adapter() {
    let list = adapters().unwrap();
    assert!(!list.is_empty());
    let (scene, mut s) = parse_scene(PLANE, ".").unwrap();
    let reference = render(&scene, &s).unwrap();
    s.device = Device::AllGpus;
    let tiled = render_progressive(&scene, &s, 3, |_, _| true).unwrap();
    for (p, q) in tiled.pixels().iter().zip(reference.pixels()) {
        near(p.color, q.color, 0.001);
        near(p.uv, q.uv, 0.0001);
        assert_eq!(p.samples, 8);
        assert!((p.variance() - q.variance()).abs() < 1e-4);
    }
    let atlas = bake(&scene, &s, 0, BakePass::Normal).unwrap();
    for p in atlas.pixels() {
        near(p.color, Vec3(0.5, 0.5, 0.), 0.0001);
    }
    for (index, adapter) in list.iter().enumerate() {
        println!("GPU {index} {}", adapter.name);
        let mut filter_settings = s.clone();
        filter_settings.width = 537;
        filter_settings.height = 9;
        filter_settings.device = Device::Cpu;
        let mut expected = render(&scene, &filter_settings).unwrap();
        let mut actual = render(&scene, &filter_settings).unwrap();
        expected.denoise();
        actual.denoise_on(Device::Gpu(index)).unwrap();
        for (p, q) in expected.pixels().iter().zip(actual.pixels()) {
            near(p.color, q.color, 1e-4);
            assert_eq!(p.direct, q.direct);
        }
        s.device = Device::Gpu(index);
        near(
            brushed(s.device, 0., "ggx"),
            brushed(Device::Cpu, 0., "ggx"),
            0.001,
        );
        for hardware in [false, true] {
            if hardware && !adapter.ray_query {
                continue;
            }
            s.hardware_ray_tracing = hardware;
            let mut steps = vec![];
            let film = render_progressive(&scene, &s, 3, |_, n| {
                steps.push(n);
                true
            })
            .unwrap();
            assert_eq!(steps, [3, 6, 8]);
            for (p, q) in film.pixels().iter().zip(reference.pixels()) {
                near(p.color, q.color, 0.001);
                near(p.normal, q.normal, 1e-5);
                near(p.uv, q.uv, 1e-5);
                assert_eq!((p.object, p.material, p.samples), (1, 2, 8));
                assert!((p.depth - q.depth).abs() < 1e-5);
            }
        }
        nested(s.device);
        for (mode, want) in [
            (BakePass::AmbientOcclusion, ONE),
            (BakePass::Albedo, Vec3(0.25, 0.5, 0.75)),
        ] {
            let baked = bake(&scene, &s, 0, mode).unwrap();
            for p in baked.pixels() {
                near(p.color, want, 1e-5);
            }
        }
        let (world, mut ws) = parse_scene(
            "<cycles><camera width='7' height='5'/><background color='.5'/></cycles>",
            ".",
        )
        .unwrap();
        ws.device = s.device;
        ws.samples = 40;
        ws.adaptive_min_samples = 4;
        ws.adaptive_threshold = 0.01;
        let film = render_progressive(&world, &ws, 8, |_, n| n < 16).unwrap();
        for p in film.pixels() {
            near(p.color, ONE * 0.5, 1e-6);
            assert_eq!(p.samples, 4);
        }
    }
}
