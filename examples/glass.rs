//! Build and render an entire scene through the Rust API.
use rust_cycles::*;

fn main() -> Result<(), String> {
    let mut scene = SceneBuilder::default();
    scene.camera.look_at(Vec3(1.6, 1.6, -5.), Y * 0.9, Y)?;
    scene.world = Shader::emission(Vec3(0.034, 0.053, 0.089));
    scene.caustic_photons = 600_000;
    scene.caustic_radius = 0.055;
    scene.lights.push(Light::Point {
        position: Vec3(-2.2, 4.2, -1.),
        power: Vec3(380., 330., 260.),
    });
    let panel = scene.material(Shader::emission(ONE * 7.));
    let strip = Geometry::quad([-Y - Z, -Y + Z, Y + Z, Y - Z])?;
    for (x, z) in [(-4.3, -1.7), (3.2, 0.)] {
        let frame = Transform::translation(Vec3(x, 2.4, z)) * Transform::scale(Vec3(1., 1.7, 0.5));
        scene.instance(strip.clone(), frame, panel, ZERO)?;
    }
    let ground = scene.material(Shader::diffuse(Vec3(0.4, 0.34, 0.28)));
    let floor = Geometry::quad([-X - Z, -X + Z, X + Z, X - Z])?;
    scene.instance(floor, Transform::scale(ONE * 80.), ground, ZERO)?;

    let mut glass = Shader::glass(ONE, 1.52, 0.);
    glass.medium.absorption = Vec3(1.5, 0.33, 0.13);
    let blue = scene.material(glass);
    let silver = scene.material(Shader::glossy(Vec3(0.9, 0.92, 0.98), 0.17));
    let sphere = Geometry::unit_sphere();
    scene.instance(
        sphere.clone(),
        Transform::translation(Vec3(-0.54, 1., 0.)),
        blue,
        ZERO,
    )?;
    let small = Transform::translation(Vec3(1.1, 0.58, -0.1)) * Transform::scale(ONE * 0.58);
    scene.instance(sphere, small, silver, ZERO)?;

    let settings = Settings {
        samples: 96,
        max_bounces: 14,
        ..Default::default()
    };
    let mut film = render(&scene.build(), &settings)?;
    film.denoise();
    film.save("glass.png", Pass::Combined, View::Filmic, 0.)
        .map_err(|e| e.to_string())
}
