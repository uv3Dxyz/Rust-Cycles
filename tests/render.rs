use rust_cycles::*;
use std::f32::consts::PI;

fn small() -> Settings {
    Settings {
        width: 8,
        height: 6,
        threads: 2,
        samples: 8,
        ..Default::default()
    }
}

fn close(a: Vec3, b: Vec3, tol: f32) {
    assert!((a - b).length() < tol, "{a:?} differs from {b:?}");
}

#[test]
fn threading_and_progressive_batches_are_reproducible() {
    let (scene, _) = parse_scene(include_str!("../scenes/chess.xml"), ".").unwrap();
    let mut s = Settings {
        width: 48,
        height: 30,
        threads: 1,
        ..small()
    };
    let one = render(&scene, &s).unwrap();
    s.threads = 4;
    let mut steps = vec![];
    let many = render_progressive(&scene, &s, 3, |f, n| {
        assert_eq!(f.total_samples(), (s.width * s.height * n) as u64);
        steps.push(n);
        true
    })
    .unwrap();
    assert_eq!(steps, [3, 6, 8]);
    assert_eq!(one.pixels(), many.pixels());
    let mut lit = 0;
    for p in one.pixels() {
        assert!(p.color.finite() && p.depth.is_finite());
        close(
            p.color,
            p.direct + p.indirect + p.emission + p.environment,
            0.0001,
        );
        if p.color.peak() > 0.1 {
            lit += 1;
        }
    }
    assert!(lit > 100);
    let stopped = render_progressive(&scene, &s, 2, |_, _| false).unwrap();
    assert!(stopped.pixels().iter().all(|p| p.samples == 2));
}

#[test]
fn adaptive_stops_on_constant_world_and_transparency_preserves_foreground() {
    let (scene, _) = parse_scene("<cycles><background color='1 .25 .5'/></cycles>", ".").unwrap();
    let s = Settings {
        adaptive_threshold: 0.02,
        adaptive_min_samples: 8,
        samples: 64,
        ..small()
    };
    let film = render(&scene, &s).unwrap();
    for p in film.pixels() {
        assert_eq!(p.color, Vec3(1., 0.25, 0.5));
        assert_eq!(p.samples, 8);
        assert_eq!(p.variance(), 0.);
    }
    let (scene,_) = parse_scene("<cycles><background color='3'/><shader name='a'><emission color='.5'/></shader><sphere center='0 0 4' shader='a'/></cycles>",".").unwrap();
    let film = render(
        &scene,
        &Settings {
            transparent: true,
            ..small()
        },
    )
    .unwrap();
    assert_eq!(film.pixels()[0].alpha, 0.);
    assert_eq!(film.pixels()[0].color, ZERO);
    assert_eq!(film.pixels()[28].alpha, 1.);
    assert_eq!(film.pixels()[28].emission, ONE * 0.5);
}

fn plane(albedo: Vec3) -> SceneBuilder {
    let mut b = SceneBuilder::default();
    let id = b.material(Shader::diffuse(albedo));
    b.camera.projection = Projection::Orthographic;
    b.camera.ortho_scale = 0.001;
    b.instance(
        Geometry::quad([-X - Y, -X + Y, X + Y, X - Y]).unwrap(),
        Transform::translation(Z * 2.),
        id,
        ZERO,
    )
    .unwrap();
    b
}

#[test]
fn point_light_obeys_inverse_square_and_lambert_law() {
    let color = Vec3(0.9, 0.5, 0.3);
    for distance in [1., 2., 4.] {
        let mut b = plane(color);
        b.lights.push(Light::Point {
            position: Z * (2. - distance),
            power: ONE * (4. * PI * PI),
        });
        let film = render(&b.build(), &small()).unwrap();
        for p in film.pixels() {
            close(p.direct, color / (distance * distance), 1e-5);
            assert_eq!(p.indirect, ZERO);
            assert_eq!(p.normal, -Z);
            assert_eq!(p.depth, 2.);
        }
    }
}

#[test]
fn diffuse_furnace_conserves_energy_with_mis() {
    let albedo = Vec3(0.3, 0.55, 0.8);
    let mut b = plane(albedo);
    b.world = Shader::emission(ONE);
    let s = Settings {
        samples: 2048,
        ..small()
    };
    let film = render(&b.build(), &s).unwrap();
    let mean = film.pixels().iter().fold(ZERO, |a, p| a + p.color) / film.pixels().len() as f32;
    close(mean, albedo, 0.008);
}

#[test]
fn transparent_medium_obeys_beer_lambert_from_inside_and_out() {
    for (eye, length) in [(-3., 2.), (0., 1.)] {
        let xml = format!(
            "<cycles>
            <camera type='orthographic' ortho_scale='0.001' position='0 0 {eye}'/>
            <background color='1'/>
            <shader name='v'>
              <absorption_volume name='a' density='2' color='0 .5 1'/>
              <connect from='a volume' to='output volume'/>
            </shader><sphere shader='v'/></cycles>"
        );
        let (scene, _) = parse_scene(&xml, ".").unwrap();
        let film = render(&scene, &small()).unwrap();
        for p in film.pixels() {
            close(
                p.color,
                Vec3(-2. * length, -length, 0.).map(f32::exp),
                0.0001,
            );
        }
    }
}

#[test]
fn infinite_world_scattering_produces_finite_light() {
    let (scene, _) = parse_scene(
        "<cycles>
        <background><scatter_volume name='f' density='.4' color='.9'/>
        <connect from='f volume' to='output volume'/></background>
        <light type='point' co='2 1 0' strength='60'/></cycles>",
        ".",
    )
    .unwrap();
    let film = render(
        &scene,
        &Settings {
            volume_bounces: 0,
            ..small()
        },
    )
    .unwrap();
    assert!(
        film.pixels()
            .iter()
            .all(|p| p.color.peak() > 0. && p.depth.is_finite() && p.color.finite())
    );
}

#[test]
fn spatial_volume_integrates_density_in_local_coordinates() {
    let (scene, _) = parse_scene(
        "<cycles>
       <camera type='orthographic' ortho_scale='.0001' position='0 0 -4'/>
       <background color='1'/>
       <shader name='fog'>
          <checker_texture name='tex' scale='2'/>
          <math name='density' type='multiply' value2='3'/>
          <absorption_volume name='abs' color='0'/>
          <connect from='tex fac' to='density value1'/>
          <connect from='density value' to='abs density'/>
          <connect from='abs volume' to='output volume'/>
       </shader><sphere shader='fog'/></cycles>",
        ".",
    )
    .unwrap();
    let film = render(
        &scene,
        &Settings {
            volume_step: 0.005,
            ..small()
        },
    )
    .unwrap();
    for p in film.pixels() {
        close(p.color, ONE * (-3f32).exp(), 0.002);
    }
}

#[test]
fn malformed_scenes_are_errors() {
    for text in [
        "<cycles><mesh P='0' verts='' nverts=''/></cycles>",
        "<cycles><mesh P='0 0 0' verts='0 1 2' nverts='3'/></cycles>",
        "<cycles><state shader='missing'/></cycles>",
        "<cycles><camera fov='NaN'/></cycles>",
        "<cycles><object></cycles>",
        "<cycles><transform scale='0 1 1'/></cycles>",
        "<cycles><shader name='x'><osl_shader name='a'/></shader></cycles>",
        "<cycles><shader name='x'><math name='m'/><diffuse_bsdf name='d'/><connect from='m value' to='m value1'/><connect from='m value' to='d color'/><connect from='d bsdf' to='output surface'/></shader></cycles>",
    ] {
        assert!(parse_scene(text, ".").is_err(), "accepted {text}");
    }
    let scene = SceneBuilder::default().build();
    assert!(
        render(
            &scene,
            &Settings {
                width: 0,
                ..small()
            }
        )
        .is_err()
    );
    assert!(
        render(
            &scene,
            &Settings {
                samples: 0,
                ..small()
            }
        )
        .is_err()
    );
}
