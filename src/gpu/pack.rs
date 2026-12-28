//! Shared absolute word addresses. Address zero is a zero-filled sentinel for
//! an empty tree, a sphere's missing triangle, and the absence of a hit.
use crate::{
    math::*,
    scene::{Emitter, Light, Scene},
};
use std::{collections::HashMap, f32::consts::PI, sync::Arc};

pub const SKY_W: u32 = crate::scene::W as u32;
pub const SKY_H: u32 = crate::scene::H as u32;
pub const TRIANGLE_WORDS: u32 = 36;
#[derive(Default)]
pub(super) struct Acceleration {
    pub vertices: Vec<Vec<u32>>,
    pub instances: Vec<(usize, Transform, bool)>,
    pub lookup: Option<u32>,
}
pub struct Packed {
    pub(super) rt: Acceleration,
    pub data: Vec<u32>,
    pub root: u32,
    pub lights: u32,
    pub direct: u32,
    pub light_count: u32,
    pub sky: u32,
    pub sky_probability: f32,
    pub photons: (u32, f32),
    pub geometry: Vec<(u32, u32)>,
}
pub fn vector(data: &mut Vec<u32>, v: Vec3) {
    data.extend([v.0, v.1, v.2].map(f32::to_bits));
}

fn transform(data: &mut Vec<u32>, m: Transform) {
    for v in [m.x, m.y, m.z, m.t] {
        vector(data, v);
    }
}

fn cdf(data: &mut Vec<u32>, items: &[(f32, u32)]) -> u32 {
    let start = data.len() as u32;
    let mut total = 0f64;
    for &(weight, p) in items {
        total += weight as f64;
        data.extend([(total as f32).to_bits(), p]);
    }
    if !items.is_empty() {
        let n = data.len();
        data[n - 2] = 1f32.to_bits();
    }
    start
}
fn sky(scene: &Scene, data: &mut Vec<u32>) -> u32 {
    // Only the importance distribution is tabulated. Radiance is evaluated
    // at the actual direction, including for sharp environment textures.
    let mut distribution = vec![];
    for i in 0..SKY_W * SKY_H {
        let probability = scene.sky_probability(i as usize);
        distribution.push((probability, data.len() as u32));
        data.push((probability * (SKY_W * SKY_H) as f32 / (4. * PI)).to_bits());
    }
    cdf(data, &distribution)
}

impl Packed {
    pub fn new(scene: &Scene, hardware: bool) -> Result<Self, String> {
        let mut rt = Acceleration::default();
        let mut rt_meshes = HashMap::new();
        let mut rt_map = vec![];
        let mut remaining = vec![];
        let mut boxes = vec![];
        let mut data = vec![0; 64];
        let mut meshes = HashMap::new();
        let mut objects = vec![];
        let mut geometry = vec![];
        for (i, obj) in scene.objects.iter().enumerate() {
            let key = Arc::as_ptr(&obj.geometry);
            let accelerated = hardware
                && obj.motion == ZERO
                && rt.instances.len() < 0x00ff_ffff
                && (rt_meshes.contains_key(&key) || rt_meshes.len() < 128);
            let record = meshes.entry(key).or_insert_with(|| {
                let Some(mesh) = &obj.geometry.mesh else {
                    return (0, 0);
                };
                let first = data.len() as u32;
                data.reserve(mesh.tris.len() * TRIANGLE_WORDS as usize);
                for t in &mesh.tris {
                    let [a, b, c] = t.v;
                    for v in [
                        a.position,
                        b.position - a.position,
                        c.position - a.position,
                        a.normal,
                        b.normal,
                        c.normal,
                        a.uv,
                        b.uv,
                        c.uv,
                        t.tangent[0],
                        t.tangent[1],
                        t.tangent[2],
                    ] {
                        vector(&mut data, v);
                    }
                }
                (0, first)
            });
            // Hardware hits index the triangle array directly. Only stage
            // a software tree if some instance needs fallback traversal or
            // the volume stack needs to intersect this particular object.
            if record.0 == 0
                && (!accelerated || scene.shader(i).has_medium())
                && let Some(mesh) = &obj.geometry.mesh
            {
                let triangles: Vec<_> = (0..mesh.tris.len() as u32)
                    .map(|t| record.1 + t * TRIANGLE_WORDS)
                    .collect();
                record.0 = mesh.tree.pack(&mut data, &triangles);
            }
            let (root, first) = *record;
            if accelerated && let Some(mesh) = &obj.geometry.mesh {
                let index = *rt_meshes.entry(key).or_insert_with(|| {
                    let mut vertices = Vec::with_capacity(mesh.tris.len() * 9);
                    for t in &mesh.tris {
                        for v in t.v {
                            vector(&mut vertices, v.position);
                        }
                    }
                    rt.vertices.push(vertices);
                    rt.vertices.len() - 1
                });
                rt_map.extend([data.len() as u32, first]);
                rt.instances
                    .push((index, obj.transform, obj.camera_visible));
            } else {
                remaining.push(data.len() as u32);
                boxes.push(obj.bounds());
            }
            objects.push(data.len() as u32);
            geometry.push((data.len() as u32, first));
            transform(&mut data, obj.inverse);
            vector(&mut data, obj.motion);
            let prob = scene.lookup[i].map_or(0., |j| scene.weights.probability(j));
            let density = prob / (obj.geometry.area() * obj.transform.determinant().abs());
            data.extend([
                obj.shader as u32,
                root,
                obj.camera_visible as u32,
                obj.one_sided as u32,
                density.to_bits(),
                i as u32,
            ]);
            transform(&mut data, obj.transform);
            data.extend([
                scene.shader(i).has_medium() as u32,
                scene.shader(i).heterogeneous() as u32,
            ]);
            let (origin, scale) = obj.geometry.texture_space();
            vector(&mut data, origin);
            vector(&mut data, scale);
            if let Some(exposure) = &scene.exposed_sky {
                data.push(first);
                data.extend(exposure.faces[i].iter().map(|&v| v as u32));
            }
        }
        let root = if rt_map.is_empty() {
            scene.tree.pack(&mut data, &objects)
        } else {
            rt.lookup = Some(data.len() as u32);
            data.extend(rt_map);
            crate::bvh::Bvh::new(&boxes).pack(&mut data, &remaining)
        };
        let mut sky_probability = 0.;
        let mut distribution = vec![];
        // Each entry contains type, probability, six vectors, angular parameters
        // and the instance address. Mesh sampling is uniform in local area.
        for (i, light) in scene.emitters.iter().enumerate() {
            let probability = scene.weights.probability(i);
            let mut add = |kind: u32,
                           prob: f32,
                           fields: [Vec3; 6],
                           angle: f32,
                           blend: f32,
                           (obj, tri): (u32, u32)| {
                if prob <= 0. {
                    return;
                }
                distribution.push((prob, data.len() as u32));
                data.extend([kind, prob.to_bits()]);
                for v in fields {
                    vector(&mut data, v);
                }
                data.extend([angle.to_bits(), blend.to_bits(), obj, tri]);
            };
            match *light {
                Emitter::World => {
                    sky_probability = probability;
                    add(0, probability, [ZERO; 6], 0., 0., (0, 0));
                }
                Emitter::Analytic(Light::Point { position, power }) => add(
                    1,
                    probability,
                    [position, ZERO, ZERO, ZERO, power, ZERO],
                    0.,
                    0.,
                    (0, 0),
                ),
                Emitter::Analytic(Light::Sphere {
                    position,
                    power,
                    radius,
                }) => add(
                    6,
                    probability,
                    [position, ZERO, ZERO, ZERO, power, ZERO],
                    radius,
                    0.,
                    (0, 0),
                ),
                Emitter::Analytic(Light::Spot {
                    position,
                    direction,
                    power,
                    angle,
                    blend,
                }) => add(
                    2,
                    probability,
                    [position, ZERO, ZERO, direction.unit(), power, ZERO],
                    angle,
                    blend,
                    (0, 0),
                ),
                Emitter::Analytic(Light::Sun {
                    irradiance,
                    direction,
                    angle,
                }) => add(
                    3,
                    probability,
                    [ZERO, ZERO, ZERO, direction.unit(), irradiance, ZERO],
                    angle,
                    0.,
                    (0, 0),
                ),
                Emitter::Shape(j) => {
                    let obj = &scene.objects[j];
                    let m = obj.transform;
                    if let Some(mesh) = &obj.geometry.mesh {
                        for (id, t) in mesh.tris.iter().enumerate() {
                            let [a, b, c] = t.v;
                            let (e, f) = (b.position - a.position, c.position - a.position);
                            let normal = obj.inverse.transpose_vector(e.cross(f).unit()).unit();
                            let prob =
                                probability * 0.5 * e.cross(f).length() / obj.geometry.area();
                            add(
                                4,
                                prob,
                                [
                                    m.point(a.position),
                                    m.vector(e),
                                    m.vector(f),
                                    normal,
                                    ZERO,
                                    obj.motion,
                                ],
                                0.,
                                0.,
                                (objects[j], geometry[j].1 + TRIANGLE_WORDS * id as u32),
                            );
                        }
                    } else {
                        add(
                            5,
                            probability,
                            [m.t, m.x, m.y, m.z, ZERO, obj.motion],
                            0.,
                            0.,
                            (objects[j], 0),
                        );
                    }
                }
            }
        }
        let lights = cdf(&mut data, &distribution);
        // Uniform skies select a cell arithmetically. Zero is reserved for
        // this case and for scenes without an environment light.
        let sky = if sky_probability == 0. || scene.world.constant_emission().is_some() {
            0
        } else {
            sky(scene, &mut data)
        };
        let photons = scene.photons.pack(&mut data);
        let direct = data.len() as u32;
        data.extend_from_slice(crate::sampling::DIRECT.as_flattened());
        if data.len() > u32::MAX as usize / 4 {
            return Err("GPU scene exceeds 4 GiB".into());
        }
        Ok(Self {
            rt,
            data,
            root,
            lights,
            direct,
            light_count: distribution.len() as u32,
            sky,
            sky_probability,
            photons,
            geometry,
        })
    }
}

#[test]
fn shared_mesh_builds_a_software_tree_only_when_needed() {
    let mesh = crate::Geometry::quad([ZERO, X, X + Y, Y]).unwrap();
    let mut scene = crate::SceneBuilder::default();
    for motion in [ZERO, Z, Z] {
        scene
            .instance(mesh.clone(), Transform::default(), 0, motion)
            .unwrap();
    }
    let scene = scene.build();
    let packed = Packed::new(&scene, true).unwrap();
    assert_eq!(packed.rt.instances.len(), 1);
    let root = |i: usize| packed.data[packed.geometry[i].0 as usize + 16];
    assert_eq!(root(0), 0);
    assert_ne!(root(1), 0);
    assert_eq!(root(1), root(2));
    assert_eq!(packed.geometry[0].1, packed.geometry[1].1);
    let software = Packed::new(&scene, false).unwrap();
    assert!(software.rt.instances.is_empty());
    assert_ne!(software.data[software.geometry[0].0 as usize + 16], 0);
}
