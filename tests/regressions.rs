use rust_cycles::*;

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn parallel_rays_on_a_mesh_bound() {
    let (mut scene, mut s) = parse_scene(
        r#"<cycles>
          <camera type="orthographic" ortho_scale="1e-9" width="3" height="3"/>
          <integrator samples="4"/>
          <shader name="m"><emission color=".5 .2 1"/></shader>
          <mesh shader="m" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4"/>
        </cycles>"#,
        ".",
    )
    .unwrap();
    s.hardware_ray_tracing = false;
    for x in [-1., 1., 1.001] {
        scene.camera.transform.t = Vec3(x, 0., 0.);
        s.device = Device::Cpu;
        let cpu = render(&scene, &s).unwrap();
        let expected = if x <= 1. { Vec3(0.5, 0.2, 1.) } else { ZERO };
        assert_eq!(cpu.pixels()[4].color, expected);
        for i in 0..adapters().unwrap().len() {
            s.device = Device::Gpu(i);
            let gpu = render(&scene, &s).unwrap();
            assert!(
                gpu.pixels()
                    .iter()
                    .all(|p| (p.color - expected).length() < 1e-5)
            );
        }
    }
}

fn nested_from_camera(device: Device) {
    // At the camera, the inner medium should win until z=1. From there
    // through z=4 the outer medium absorbs red. File order is irrelevant.
    let inner = "<sphere radius='1' shader='inner'/>";
    let outer = "<sphere radius='4' shader='outer'/>";
    for order in [[inner, outer], [outer, inner]] {
        let xml = format!(
            r#"<cycles>
            <camera type="orthographic" ortho_scale=".001" width="3" height="3"/>
            <integrator samples="2"/>
            <background color="1"/>
            <shader name="outer">
              <absorption_volume name="a" color="0 1 1" density=".5"/>
              <connect from="a volume" to="output volume"/>
            </shader>
            <shader name="inner">
              <absorption_volume name="a" color="1 0 1" density="1"/>
              <connect from="a volume" to="output volume"/>
            </shader>
            {}{}</cycles>"#,
            order[0], order[1]
        );
        let (scene, mut s) = parse_scene(&xml, ".").unwrap();
        s.device = device;
        let expected = Vec3((-1.5f32).exp(), (-1f32).exp(), 1.);
        for p in render(&scene, &s).unwrap().pixels() {
            assert!(
                (p.color - expected).length() < 0.0002,
                "{device:?} {:?}",
                p.color
            );
        }
    }
}

#[test]
fn nested_media_are_independent_of_scene_order() {
    nested_from_camera(Device::Cpu);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn nested_media_on_device() {
    for i in 0..adapters().unwrap().len() {
        nested_from_camera(Device::Gpu(i));
    }
}

fn scaled_bump(device: Device) {
    for (coord, distance) in [("generated", 4), ("object", 2)] {
        let xml = format!(
            r#"<cycles>
        <camera type="orthographic" ortho_scale=".8" width="4" height="4"/>
        <integrator samples="1"/>
        <shader name="m">
          <texture_coordinate name="p"/>
          <separate_xyz name="axis"/>
          <connect from="p {coord}" to="axis vector"/>
          <bump name="b" distance="{distance}" invert="true"/>
          <connect from="axis x" to="b height"/>
          <emission name="e"/>
          <connect from="b normal" to="e color"/>
          <connect from="e emission" to="output surface"/>
        </shader>
        <transform scale="2 1 1">
          <mesh shader="m" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4" uv="0 0 0 1 1 1 1 0"/>
        </transform></cycles>"#
        );
        let (scene, mut s) = parse_scene(&xml, ".").unwrap();
        s.device = device;
        for p in render(&scene, &s).unwrap().pixels() {
            // The plane spans four world units, two object units and one
            // generated unit. With the chosen distances both slopes are one.
            assert!(
                (p.color.0 - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.001,
                "{device:?} {coord} {:?}",
                p.color
            );
        }
    }
}

fn zero_bounce_volume(device: Device) {
    let (scene, mut s) = parse_scene(
        r#"<cycles>
        <camera type="orthographic" ortho_scale=".01" width="3" height="3"/>
        <integrator samples="1" max_bounce="0"/>
        <shader name="fog">
          <scatter_volume name="v" color=".4" density="100"/>
          <connect from="v volume" to="output volume"/>
        </shader>
        <sphere shader="fog" radius="4"/>
    </cycles>"#,
        ".",
    )
    .unwrap();
    s.device = device;
    for p in render(&scene, &s).unwrap().pixels() {
        assert_eq!(p.depth, 0.);
        assert_eq!(p.albedo, Vec3(0., 0., 0.));
    }
}

#[test]
fn shading_regressions() {
    scaled_bump(Device::Cpu);
    zero_bounce_volume(Device::Cpu);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn shading_regressions_on_device() {
    for i in 0..adapters().unwrap().len() {
        scaled_bump(Device::Gpu(i));
        zero_bounce_volume(Device::Gpu(i));
    }
}

#[test]
fn invalid_camera_and_motion_are_rejected() {
    assert!(
        parse_scene(
            r#"<cycles><camera type="orthographic" ortho_scale="0"/></cycles>"#,
            "."
        )
        .is_err()
    );
    let mut b = SceneBuilder::default();
    let mut t = Transform::default();
    t.t.0 = f32::NAN;
    assert!(t.inverse().is_err());
    assert!(
        b.instance(Geometry::unit_sphere(), Transform::default(), 0, t.t)
            .is_err()
    );
    b.camera.far = f32::NAN;
    assert!(render(&b.build(), &Settings::default()).is_err());
}

fn signed_power(device: Device) {
    // The light path input keeps this dynamic on both backends. Square
    // negative bases, discard non-real powers, and guard zero in a reciprocal.
    let xml = r#"<cycles>
        <camera width="4" height="4"/>
        <integrator samples="1"/>
        <background>
           <light_path name="path"/>
           <math name="base" operation="multiply" b="-2"/>
           <connect from="path is_camera_ray" to="base a"/>
           <math name="even" operation="power" b="2"/>
           <connect from="base value" to="even a"/>
           <math name="odd" operation="power" b="3"/>
           <connect from="base value" to="odd a"/>
           <math name="offset" operation="add" b="9"/>
           <connect from="odd value" to="offset a"/>
           <math name="fractional" operation="power" a="-2" b=".5"/>
           <math name="singular" operation="power" a="0" b="-1"/>
           <math name="sum" operation="add"/>
           <connect from="fractional value" to="sum a"/>
           <connect from="singular value" to="sum b"/>
           <combine_xyz name="c"/>
           <connect from="even value" to="c x"/>
           <connect from="offset value" to="c y"/>
           <connect from="sum value" to="c z"/>
           <background name="emit"/>
           <connect from="c vector" to="emit color"/>
           <connect from="emit background" to="output surface"/>
        </background></cycles>"#;
    let (scene, mut s) = parse_scene(xml, ".").unwrap();
    s.device = device;
    for p in render(&scene, &s).unwrap().pixels() {
        assert!(
            (p.color - Vec3(4., 1., 0.)).length() < 0.0001,
            "{device:?} {:?}",
            p.color
        );
    }
}

fn adaptive_budget(device: Device) {
    let (scene, mut s) = parse_scene(
        r#"<cycles><camera width="12" height="10"/><background color=".5"/></cycles>"#,
        ".",
    )
    .unwrap();
    s.device = device;
    s.samples = 4096;
    s.adaptive_min_samples = 4;
    s.adaptive_threshold = 0.01;
    let mut calls = 0;
    let film = render_progressive(&scene, &s, 16, |_, _| {
        calls += 1;
        true
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert!(film.pixels().iter().all(|p| p.samples == 4));
    let full = render(&scene, &s).unwrap();
    assert_eq!(film.pixels(), full.pixels());
}

#[test]
fn arithmetic_and_adaptive_sampling() {
    signed_power(Device::Cpu);
    adaptive_budget(Device::Cpu);
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn arithmetic_and_adaptive_sampling_on_device() {
    for i in 0..adapters().unwrap().len() {
        signed_power(Device::Gpu(i));
        adaptive_budget(Device::Gpu(i));
    }
}

fn check_reuse(device: Device) {
    let (scene, mut s) = parse_scene(
        r#"<cycles><camera width="43" height="27"/>
        <integrator samples="9"/>
        <background color=".125"/>
        <shader name="m"><emission color=".5 .2 1"/></shader>
        <mesh shader="m" P="-1 -.5 2 -.4 .45 2 .65 -.35 2" verts="0 1 2" nverts="3"/>
    </cycles>"#,
        ".",
    )
    .unwrap();
    s.device = device;
    let mut prepared = Renderer::new(&scene, &s).unwrap();
    let partial = prepared.render_progressive(1, 3, |_, _| false).unwrap();
    assert!(partial.pixels().iter().all(|p| p.samples == 3));
    let first = prepared.render(7).unwrap();
    let second = prepared.render_progressive(8, 4, |_, _| true).unwrap();
    assert_ne!(first.pixels(), second.pixels());
    assert_eq!(prepared.render(7).unwrap().pixels(), first.pixels());
    s.seed = 8;
    assert_eq!(render(&scene, &s).unwrap().pixels(), second.pixels());
}

#[test]
fn fresh_film_after_cancellation() {
    check_reuse(Device::Cpu);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn reusable_vulkan_pipeline_changes_seed_and_resets_film() {
    for index in 0..adapters().unwrap().len() {
        check_reuse(Device::Gpu(index));
    }
}

fn compact_matches_full(device: Device) {
    let (scene, mut s) = load("scenes/room.xml").unwrap();
    s.width = 57;
    s.height = 35;
    s.samples = 21;
    s.adaptive_min_samples = 4;
    s.adaptive_threshold = 0.075;
    s.device = device;
    s.transparent = true;
    let full = render(&scene, &s).unwrap();
    let mut compact = Renderer::combined(&scene, &s).unwrap();
    let first = compact.render_progressive(s.seed, 5, |_, _| true).unwrap();
    let second = compact.render(s.seed).unwrap();
    assert_eq!(first.pixels(), second.pixels());
    for (x, y) in first.pixels().iter().zip(full.pixels()) {
        assert_eq!(x.samples, y.samples);
        assert!(
            (x.color - y.color).length() < 2e-5 * (1. + y.color.length()),
            "{device:?} {:?} {:?}",
            x.color,
            y.color
        );
        assert_eq!(x.alpha, y.alpha);
        assert!((x.variance() - y.variance()).abs() < 2e-5 * (1. + y.variance()));
        assert_eq!(x.normal, Vec3(0., 0., 0.));
    }
}

#[test]
fn compact_film_matches_full_film() {
    compact_matches_full(Device::Cpu);
}

#[test]
fn unlit_camera_preserves_coordinates_and_frame_dependent_shaders() {
    for coord in ["generated", "uv", "normal"] {
        let xml = format!(
            r#"<cycles>
          <camera width="41" height="33"/>
          <integrator samples="13"/>
          <shader name="m">
            <texture_coordinate name="p"/>
            <brick_texture name="b" color1="1 .25 .3" color2="0 1 .5"/>
            <connect from="p {coord}" to="b vector"/>
            <emission name="e" strength="1.5"/>
            <connect from="b color" to="e color"/>
            <connect from="e emission" to="output surface"/>
          </shader>
          <transform scale="1.6 .8 1" rotate="20 0 1 0">
            <mesh shader="m" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4" uv="0 0 0 1 1 1 1 0"/>
          </transform>
        </cycles>"#
        );
        let (scene, mut s) = parse_scene(&xml, ".").unwrap();
        s.transparent = true;
        s.adaptive_min_samples = 4;
        s.adaptive_threshold = 0.005;
        let full = render(&scene, &s).unwrap();
        assert!(full.pixels().iter().any(|p| p.alpha > 0. && p.alpha < 1.));
        let combined = Renderer::combined(&scene, &s)
            .unwrap()
            .render_progressive(s.seed, 5, |_, _| true)
            .unwrap();
        for (x, y) in full.pixels().iter().zip(combined.pixels()) {
            assert_eq!(
                (x.color, x.alpha, x.variance(), x.samples),
                (y.color, y.alpha, y.variance(), y.samples),
                "{coord}"
            );
        }
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn compact_film_on_device() {
    let (scene, mut s) = parse_scene(
        r#"<cycles>
    <camera width="8" height="8" type="orthographic" ortho_scale="1"/>
    <shader name="m"><emission color="-.5 .3 .7"/></shader>
    <mesh shader="m" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4"/>
    </cycles>"#,
        ".",
    )
    .unwrap();
    s.samples = 5;
    let reference = render(&scene, &s).unwrap();
    assert!(reference.pixels()[0].color.0 < 0.);
    for index in 0..adapters().unwrap().len() {
        compact_matches_full(Device::Gpu(index));
        s.device = Device::Gpu(index);
        let film = Renderer::combined(&scene, &s)
            .unwrap()
            .render(s.seed)
            .unwrap();
        for (x, y) in film.pixels().iter().zip(reference.pixels()) {
            assert!((x.color - y.color).length() < 1e-5);
        }
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn procedural_noise_and_active_renderers_survive_cache_clear() {
    for dimensions in 1..=4 {
        let xml = format!(
            r#"<cycles>
            <camera width="12" height="12" type="orthographic" ortho_scale="1"/>
            <integrator samples="3"/>
            <shader name="m">
              <texture_coordinate name="p"/>
              <noise_texture name="n" dimensions="{dimensions}" w="0.147" scale="2.3" detail="2.25" roughness="0.64" lacunarity="2.1" distortion="0.3"/>
              <connect from="p uv" to="n vector"/>
              <emission name="e"/>
              <connect from="n color" to="e color"/>
              <connect from="e emission" to="output surface"/>
            </shader>
            <mesh shader="m" P="-1 -1 3 -1 1 3 1 1 3 1 -1 3" verts="0 1 2 3" nverts="4" uv="0 0 0 1 1 1 1 0"/>
        </cycles>"#
        );
        let (scene, mut s) = parse_scene(&xml, ".").unwrap();
        let expected = render(&scene, &s).unwrap();
        for index in 0..adapters().unwrap().len() {
            s.device = Device::Gpu(index);
            let mut active = Renderer::combined(&scene, &s).unwrap();
            let a = active.render(s.seed).unwrap();
            if dimensions == 1 {
                rust_cycles::clear_gpu_cache();
            }
            let b = active.render(s.seed).unwrap();
            for ((x, y), z) in a.pixels().iter().zip(b.pixels()).zip(expected.pixels()) {
                assert_eq!(x.color, y.color);
                assert!(
                    (x.color - z.color).length() < 0.001,
                    "{dimensions}D {:?} vs {:?}",
                    x.color,
                    z.color
                );
            }
        }
    }
}
