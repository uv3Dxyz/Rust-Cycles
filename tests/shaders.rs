use rust_cycles::*;

fn plane(shader: &str, world: &str, device: Device) -> Film {
    let xml = format!(
        r#"<cycles>
        <camera type="orthographic" ortho_scale=".8" width="9" height="9"/>
        <integrator samples="3" max_bounce="2"/>
        <shader name="m">{shader}</shader>
        <mesh shader="m" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4" uv="0 0 0 1 1 1 1 0"/>
        {world}</cycles>"#
    );
    run(&xml, device)
}
fn run(xml: &str, device: Device) -> Film {
    let (scene, mut s) = parse_scene(xml, ".").unwrap();
    s.device = device;
    render(&scene, &s).unwrap()
}
fn near(a: Vec3, b: Vec3, t: f32) {
    assert!((a - b).length() < t, "{a:?} differs from {b:?}");
}
const PATH: &str = r#"<background>
    <light_path name="p"/>
    <combine_xyz name="c"/>
    <connect from="p is_glossy_ray" to="c x"/>
    <connect from="p is_singular_ray" to="c y"/>
    <connect from="p glossy_depth" to="c z"/>
    <background name="emit"/>
    <connect from="c vector" to="emit color"/>
    <connect from="emit background" to="output surface"/>
</background>"#;

const VOLUME: &str = r#"<cycles>
  <camera type="orthographic" ortho_scale=".001" width="5" height="5"/>
  <integrator samples="2"/>
  <shader name="cloud">
    <emission name="glow" color=".5 .25 .125" strength="2"/>
    <absorption_volume name="absorb" color="0 0 0" density=".5"/>
    <add_shader name="combined"/>
    <connect from="glow emission" to="combined closure1"/>
    <connect from="absorb volume" to="combined closure2"/>
    <connect from="combined volume" to="output volume"/>
  </shader>
  <sphere shader="cloud" radius="1" center="0 0 3"/>
</cycles>"#;

const COLOR: &str = r#"
    <texture_coordinate name="p"/>
    <gradient_texture name="g" gradient_type="linear"/>
    <connect from="p generated" to="g vector"/>
    <color_ramp name="r" interpolation="ease" stops="0 .3 .1 .7 1  .5 .1 .9 .3 1  1 .8 .3 .1 1"/>
    <connect from="g fac" to="r fac"/>
    <hue_saturation name="h" hue=".75" saturation=".8"/>
    <connect from="r color" to="h color"/>
    <vector_math name="m" operation="normalize"/>
    <connect from="h color" to="m a"/>
    <white_noise_texture name="w" dimensions="4" vector=".5 .25 1" w="2"/>
    <mix_rgb name="blend" blend_type="overlay" fac=".35"/>
    <connect from="m vector" to="blend color1"/>
    <connect from="w color" to="blend color2"/>
    <emission name="light"/>
    <connect from="blend color" to="light color"/>
    <connect from="light emission" to="output surface"/>"#;

fn transport(device: Device) {
    for p in plane("<glossy_bsdf color='1' roughness='0'/>", PATH, device).pixels() {
        near(p.color, ONE, 0.0001);
    }
    let expected = Vec3(1., 0.5, 0.25) * (2. * (1. - (-1f32).exp()));
    for p in run(VOLUME, device).pixels() {
        near(p.color, expected, 0.0002);
    }
    let mix = VOLUME.replace("<add_shader", "<mix_shader fac='.25'");
    let integrated = Vec3(1., 0.5, 0.25) * (6. * (1. - (-0.25f32).exp()));
    for p in run(&mix, device).pixels() {
        near(p.color, integrated, 0.0002);
    }
    let xml = "<cycles><camera width='3' height='3' type='orthographic' ortho_scale='.01'/><shader name='mask'><holdout/></shader><sphere center='0 0 3' shader='mask'/></cycles>";
    let (scene, mut s) = parse_scene(xml, ".").unwrap();
    s.samples = 1;
    s.transparent = true;
    s.device = device;
    for p in render(&scene, &s).unwrap().pixels() {
        assert_eq!(p.alpha, 0.);
        assert_ne!(p.object, 0);
    }
}
#[test]
fn ray_classification_volume_integral_and_holdout() {
    transport(Device::Cpu);
}
#[test]
fn shared_color_graph_is_spatially_varying() {
    let film = plane(COLOR, "", Device::Cpu);
    assert!((film.pixels()[0].color - film.pixels()[8].color).length() > 0.05);
    assert!(film.pixels().iter().all(|p| p.color.finite()));
}

const TEXTURES: &str = r#"
    <image_texture name="sample" filename="tests/fixtures/swatches.ppm" extension="mirror" interpolation="cubic" vector="1.25 .5 0"/>
    <image_texture name="nearest" filename="tests/fixtures/swatches.ppm" extension="repeat" interpolation="closest" vector="1.25 .5 0"/>
    <image_texture name="clip" filename="tests/fixtures/swatches.ppm" extension="clip" vector="2 .5 0"/>
    <vector_math name="add" operation="add"/>
    <connect from="sample color" to="add a"/>
    <connect from="nearest color" to="add b"/>
    <vector_math name="sum" operation="add"/>
    <connect from="add vector" to="sum a"/>
    <connect from="clip color" to="sum b"/>
    <emission name="light"/>
    <connect from="sum vector" to="light color"/>
    <connect from="light emission" to="output surface"/>"#;

#[test]
fn filtering_obeys_texture_boundaries() {
    for p in plane(TEXTURES, "", Device::Cpu).pixels() {
        near(p.color, Vec3(7. / 6., 5. / 6., 0.), 0.00001);
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn shared_material_programs_keep_distinct_inputs() {
    let noise = |socket: &str, scale: u32| {
        format!(
            r#"
        <noise_texture name="n" dimensions="3" detail="2.25" scale="{scale}" distortion=".35"/>
        <emission name="e"/>
        <connect from="n {socket}" to="e color"/>
        <connect from="e emission" to="output surface"/>"#
        )
    };
    let plastic = |color: &str| {
        format!(
            r#"<principled_bsdf base_color="{color}" emission_color=".3 .5 1" emission_strength="0"/>"#
        )
    };
    for (a, b) in [
        (noise("color", 2), noise("fac", 4)),
        (plastic("1 .2 .3"), plastic(".1 .5 1")),
    ] {
        let xml = format!(
            r#"<cycles>
          <camera type="orthographic" ortho_scale="2" width="12" height="12"/>
          <integrator samples="4" max_bounce="2"/>
          <background color="1"/>
          <shader name="a">{a}</shader><shader name="b">{b}</shader>
          <mesh shader="a" P="-1 -1 3 -1 1 3 0 1 3 0 -1 3" verts="0 1 2 3" nverts="4"/>
          <mesh shader="b" P="0 -1 3 0 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4"/>
        </cycles>"#
        );
        let cpu = run(&xml, Device::Cpu);
        assert_ne!(cpu.pixels()[0].color, cpu.pixels()[11].color);
        for index in 0..adapters().unwrap().len() {
            let gpu = run(&xml, Device::Gpu(index));
            for (p, q) in cpu.pixels().iter().zip(gpu.pixels()) {
                near(p.color, q.color, 0.001);
                assert_eq!(p.alpha, q.alpha);
            }
        }
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn extended_nodes_on_each_adapter() {
    let list = adapters().unwrap();
    assert!(!list.is_empty());
    let light = "<light type='point' position='2 0 1' strength='120'/>";
    let materials = [
        (COLOR, ""),
        (TEXTURES, ""),
        ("<toon_bsdf size='.8' smooth='.1'/>", light),
        (
            "<metallic_bsdf base_color='.8 .4 .1' roughness='.55'/>",
            light,
        ),
        ("<sheen_bsdf roughness='.85'/>", light),
    ];
    for index in 0..list.len() {
        let device = Device::Gpu(index);
        transport(device);
        for (mat, world) in materials {
            let cpu = plane(mat, world, Device::Cpu);
            let gpu = plane(mat, world, device);
            assert!(cpu.pixels()[40].color.peak() > 0.);
            for (p, q) in cpu.pixels().iter().zip(gpu.pixels()) {
                near(p.color, q.color, 0.001);
            }
        }
    }
}
