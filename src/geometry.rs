use crate::{
    bvh::{Bounds, Bvh},
    math::*,
    sampling::*,
};
use std::{
    f32::consts::{PI, TAU},
    sync::{Arc, OnceLock},
};

#[derive(Clone, Copy, Debug, Default)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: Vec3,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Surface<'a> {
    /// Object-space inverse and generated-coordinate scale for bump differentials.
    pub space: Option<(&'a Transform, Vec3)>,
    pub generated: Vec3,
    pub p: Vec3,
    pub local: Vec3,
    pub normal: Vec3,
    pub geometric: Vec3,
    pub uv: Vec3,
    pub tangent: Vec3,
    pub area_pdf: f32,
}

pub(crate) struct Triangle {
    pub v: [Vertex; 3],
    pub(crate) ng: Vec3,
    pub tangent: [Vec3; 3],
}
impl Triangle {
    fn new(v: [Vertex; 3]) -> Self {
        let [a, b, c] = v;
        let (e, f) = (b.position - a.position, c.position - a.position);
        let ng = e.cross(f);
        let (x, y) = (b.uv - a.uv, c.uv - a.uv);
        let mut tangent = (e * y.1 - f * x.1).unit() * (x.0 * y.1 - x.1 * y.0).signum();
        if tangent == ZERO {
            tangent = e.unit();
        }
        Self {
            v,
            ng,
            tangent: [tangent; 3],
        }
    }
    fn coordinates(&self, u: f32, v: f32) -> (Vec3, Vec3) {
        let [a, b, c] = self.v;
        let w = 1. - u - v;
        let local = a.position * w + b.position * u + c.position * v;
        (local, a.uv * w + b.uv * u + c.uv * v)
    }
    pub(crate) fn surface(&self, u: f32, v: f32) -> Surface<'static> {
        let [a, b, c] = self.v;
        let w = 1. - u - v;
        let (local, uv) = self.coordinates(u, v);
        let geometric = self.ng;
        let mut normal = (a.normal * w + b.normal * u + c.normal * v).unit();
        if normal == ZERO {
            normal = geometric;
        }
        if normal.dot(geometric) < 0. {
            normal = -normal;
        }
        Surface {
            p: local,
            generated: local,
            local,
            geometric,
            normal,
            tangent: self.tangent[0] * w + self.tangent[1] * u + self.tangent[2] * v,
            uv,
            area_pdf: 0.,
            space: None,
        }
    }
    #[inline]
    pub(crate) fn hit(&self, ray: Ray, end: f32) -> Option<(f32, (f32, f32))> {
        let [a, b, c] = self.v;
        let e = b.position - a.position;
        let f = c.position - a.position;
        let p = ray.d.cross(f);
        let det = e.dot(p);
        if det == 0. {
            return None;
        }
        let s = ray.o - a.position;
        let u = s.dot(p) / det;
        if !(0. ..=1.).contains(&u) {
            return None;
        }
        let q = s.cross(e);
        let v = ray.d.dot(q) / det;
        if v < 0. || v + u > 1. {
            return None;
        }
        let t = f.dot(q) / det;
        (t > ray.min && t < end).then_some((t, (u, v)))
    }
}

pub(crate) struct Mesh {
    pub tris: Vec<Triangle>,
    pub tree: Bvh,
    areas: Distribution,
    texture_space: (Vec3, Vec3),
    support: Vec<OnceLock<f32>>,
}
impl Mesh {
    // A ray starting beyond every vertex along a face normal and moving
    // farther away cannot hit this mesh. Test the actual offset ray, even
    // for concave geometry. Cache one upper bound per queried face.
    fn outside(&self, face: usize, ray: Ray) -> bool {
        let n = self.tris[face].ng;
        let distance =
            |v: Vec3| n.dot(v) - 8. * f32::EPSILON * n.map(f32::abs).dot(v.map(f32::abs));
        if distance(ray.d) <= 0. {
            return false;
        }
        let bound = self.support[face].get_or_init(|| {
            let mut max = f32::NEG_INFINITY;
            for t in &self.tris {
                for v in &t.v {
                    let upper = -distance(-v.position);
                    if !upper.is_finite() {
                        return f32::INFINITY;
                    }
                    max = max.max(upper);
                }
            }
            max
        });
        distance(ray.o) > *bound
    }
}
// Accumulate corner-angle weighted tangents on smooth UV islands. Corners
// across a normal split, mirrored chart or UV seam must stay independent.
fn smooth_tangents(triangles: &mut [Triangle]) {
    let mut tangents = std::collections::HashMap::new();
    let orientation = |t: &Triangle| {
        let a = t.v[1].uv - t.v[0].uv;
        let b = t.v[2].uv - t.v[0].uv;
        a.0 * b.1 - a.1 * b.0
    };
    let key = |v: Vertex, det: f32| {
        let bits = |p: Vec3| [p.0.to_bits(), p.1.to_bits(), p.2.to_bits()];
        (bits(v.position), bits(v.normal), bits(v.uv), det < 0.)
    };
    for tri in triangles.iter() {
        let det = orientation(tri);
        if det == 0. {
            continue;
        }
        for (i, &v) in tri.v.iter().enumerate() {
            if v.normal == ZERO {
                continue;
            }
            let project = |x: Vec3| (x - v.normal * x.dot(v.normal)).unit();
            let a = project(tri.v[(i + 1) % 3].position - v.position);
            let b = project(tri.v[(i + 2) % 3].position - v.position);
            let angle = a.dot(b).clamp(-1., 1.).acos();
            *tangents.entry(key(v, det)).or_insert(ZERO) += project(tri.tangent[i]) * angle;
        }
    }
    if tangents.is_empty() {
        return;
    }
    for tri in triangles {
        let det = orientation(tri);
        if det == 0. {
            continue;
        }
        for (i, &v) in tri.v.iter().enumerate() {
            if let Some(t) = tangents.get(&key(v, det))
                && *t != ZERO
            {
                tri.tangent[i] = t.unit();
            }
        }
    }
}

/// Local-space geometry shared by any number of instances.
pub struct Geometry {
    pub(crate) mesh: Option<Mesh>,
}
impl Geometry {
    pub fn unit_sphere() -> Arc<Self> {
        Arc::new(Self { mesh: None })
    }
    pub fn triangles(input: impl IntoIterator<Item = [Vertex; 3]>) -> Result<Arc<Self>, String> {
        Self::triangles_with_bounds(input, None)
    }
    pub(crate) fn triangles_with_bounds(
        input: impl IntoIterator<Item = [Vertex; 3]>,
        texture_bounds: Option<Bounds>,
    ) -> Result<Arc<Self>, String> {
        let mut areas = Distribution::default();
        let input = input.into_iter();
        let capacity = input.size_hint().0.min(1_000_000);
        let mut boxes = Vec::with_capacity(capacity);
        let mut tris = Vec::with_capacity(capacity);
        for vertices in input {
            if vertices
                .iter()
                .any(|v| !v.position.finite() || !v.normal.finite() || !v.uv.finite())
            {
                return Err("non-finite vertex data".into());
            }
            let mut tri = Triangle::new(vertices);
            let area = tri.ng.length() * 0.5;
            if !area.is_finite() {
                return Err("non-finite triangle area".into());
            }
            if area == 0. {
                continue;
            }
            let mut bounds = Bounds::default();
            for v in vertices {
                bounds.grow(v.position);
            }
            boxes.push(bounds);
            tri.ng = tri.ng / (area * 2.);
            areas.push(area);
            tris.push(tri);
        }
        if tris.is_empty() {
            return Err("mesh contains no non-degenerate triangles".into());
        }
        if texture_bounds.is_some() {
            smooth_tangents(&mut tris);
        }
        let tree = Bvh::new(&boxes);
        let b = texture_bounds.unwrap_or_else(|| tree.bounds());
        let texture_space = (
            b.lo,
            (b.hi - b.lo).map(|w| if w > 1e-10 { 1. / w } else { 0. }),
        );
        Ok(Arc::new(Self {
            mesh: Some(Mesh {
                // Cap the worst-case cost of scanning vertices. Small
                // meshes are already cheap to traverse directly.
                support: if (8..=2048).contains(&tris.len()) {
                    vec![OnceLock::new(); tris.len()]
                } else {
                    vec![]
                },
                tris,
                tree,
                texture_space,
                areas,
            }),
        }))
    }
    pub fn quad(corners: [Vec3; 4]) -> Result<Arc<Self>, String> {
        let [a, b, c, d] = std::array::from_fn(|i| Vertex {
            position: corners[i],
            normal: ZERO,
            uv: [ZERO, X, X + Y, Y][i],
        });
        Self::triangles([[a, b, c], [a, c, d]])
    }
    pub(crate) fn texture_space(&self) -> (Vec3, Vec3) {
        self.mesh
            .as_ref()
            .map_or((-ONE, ONE * 0.5), |m| m.texture_space)
    }
    pub(crate) fn generated(&self, local: Vec3) -> Vec3 {
        let (offset, scale) = self.texture_space();
        (local - offset) * scale
    }
    fn bounds(&self) -> Bounds {
        self.mesh
            .as_ref()
            .map_or(Bounds { lo: -ONE, hi: ONE }, |m| m.tree.bounds())
    }
    pub(crate) fn area(&self) -> f32 {
        self.mesh.as_ref().map_or(4. * PI, |m| m.areas.total())
    }
    pub(crate) fn sphere(p: Vec3) -> Surface<'static> {
        let n = p.unit();
        let uv = Vec3(
            0.5 + n.2.atan2(n.0) / TAU,
            0.5 + n.1.clamp(-1., 1.).asin() / PI,
            0.,
        );
        Surface {
            p,
            local: p,
            generated: (p + ONE) * 0.5,
            normal: n,
            geometric: n,
            uv,
            tangent: Vec3(-n.2, 0., n.0).unit(),
            area_pdf: 0.,
            space: None,
        }
    }
    fn sample(&self, s: &mut Sampler) -> Surface<'static> {
        if let Some(m) = &self.mesh {
            let r = s.uniform().sqrt();
            m.tris[m.areas.pick(s.uniform())].surface(1. - r, r * s.uniform())
        } else {
            Self::sphere(s.sphere())
        }
    }
    fn sphere_distance(ray: Ray, end: f32) -> Option<f32> {
        let a = ray.d.dot(ray.d);
        let center = -ray.o.dot(ray.d) / a;
        let near = ray.at(center);
        let disc = 1. - near.dot(near);
        if disc < 0. {
            return None;
        }
        let delta = (disc / a).sqrt();
        let t = if center - delta > ray.min {
            center - delta
        } else {
            center + delta
        };
        (t > ray.min && t < end).then_some(t)
    }
}

// Delay interpolation, UV projection, tangent frame construction and PDF
// computation until both acceleration structures have selected a winner.
pub(crate) enum LocalHit {
    Triangle(usize, f32, f32),
    Sphere(Vec3),
}

pub(crate) struct Instance {
    area_scale: f32,
    pub geometry: Arc<Geometry>,
    pub transform: Transform,
    pub inverse: Transform,
    pub motion: Vec3,
    pub shader: usize,
    pub camera_visible: bool,
    pub one_sided: bool,
    pub caustics_caster: bool,
    pub caustics_receiver: bool,
}
impl Instance {
    pub fn new(
        geometry: Arc<Geometry>,
        transform: Transform,
        shader: usize,
    ) -> Result<Self, String> {
        let inverse = transform.inverse()?;
        Ok(Self {
            area_scale: geometry.area() * transform.determinant().abs(),
            geometry,
            transform,
            inverse,
            shader,
            motion: ZERO,
            camera_visible: true,
            one_sided: false,
            caustics_caster: false,
            caustics_receiver: false,
        })
    }
    pub fn bounds(&self) -> Bounds {
        self.geometry
            .bounds()
            .transform(self.transform, self.motion)
    }
    pub fn local_point(&self, p: Vec3, time: f32) -> Vec3 {
        self.inverse.point(p - self.motion * time)
    }
    pub(crate) fn to_world<'a>(&'a self, mut h: Surface<'a>, time: f32) -> Surface<'a> {
        h.space = Some((&self.inverse, self.geometry.texture_space().1));
        h.generated = self.geometry.generated(h.local);
        h.p = self.transform.point(h.local) + self.motion * time;
        let flat = h.geometric == h.normal;
        let n = self.inverse.transpose_vector(h.geometric);
        // dA_world = |det M| * |M^-T n| * dA_local, including for ellipsoids.
        h.area_pdf = 1. / (self.area_scale * n.length());
        h.geometric = n.unit();
        h.normal = if flat {
            h.geometric
        } else {
            self.inverse.transpose_vector(h.normal).unit()
        };
        let tangent = self.transform.vector(h.tangent);
        h.tangent = (tangent - h.normal * h.normal.dot(tangent)).unit();
        if h.tangent == ZERO {
            h.tangent = h.normal.tangent();
        }
        h
    }
    pub fn sample(&self, s: &mut Sampler, time: f32) -> Surface<'_> {
        self.to_world(self.geometry.sample(s), time)
    }
    pub(crate) fn local_ray(&self, ray: Ray) -> Ray {
        // Preserve world distance by keeping the transformed direction unnormalized.
        Ray {
            o: self.local_point(ray.o, ray.time),
            d: self.inverse.vector(ray.d),
            ..ray
        }
    }
    pub fn occludes(&self, ray: Ray, end: f32) -> bool {
        let r = self.local_ray(ray);
        if let Some(m) = &self.geometry.mesh {
            return m.tree.any(r, end, |i| m.tris[i].hit(r, end).is_some());
        }
        Geometry::sphere_distance(r, end).is_some()
    }
    pub fn escapes(&self, face: usize, ray: Ray) -> bool {
        self.geometry.mesh.as_ref().is_some_and(|mesh| {
            face < mesh.support.len() && mesh.outside(face, self.local_ray(ray))
        })
    }
    pub fn intersect(&self, ray: Ray, end: f32) -> Option<(f32, LocalHit)> {
        let r = self.local_ray(ray);
        if let Some(m) = &self.geometry.mesh {
            return m.tree.closest(r, end, |i, limit| {
                let (t, (u, v)) = m.tris[i].hit(r, limit)?;
                Some((t, LocalHit::Triangle(i, u, v)))
            });
        }
        Geometry::sphere_distance(r, end).map(|t| (t, LocalHit::Sphere(r.at(t))))
    }
    pub(crate) fn coordinates(&self, i: usize, u: f32, v: f32) -> Surface<'_> {
        let (local, uv) = self.geometry.mesh.as_ref().unwrap().tris[i].coordinates(u, v);
        Surface {
            local,
            uv,
            p: self.transform.point(local),
            generated: self.geometry.generated(local),
            ..Surface::default()
        }
    }
    pub fn surface(&self, h: LocalHit, time: f32) -> Surface<'_> {
        let local = match h {
            LocalHit::Triangle(i, u, v) => {
                self.geometry.mesh.as_ref().unwrap().tris[i].surface(u, v)
            }
            LocalHit::Sphere(p) => Geometry::sphere(p),
        };
        self.to_world(local, time)
    }
    pub fn hit(&self, ray: Ray, end: f32) -> Option<(f32, Surface<'_>)> {
        self.intersect(ray, end)
            .map(|(t, h)| (t, self.surface(h, ray.time)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn outward_rays_must_clear_the_entire_mesh() {
        let flat = |z| {
            [Vec3(-1., -1., z), Vec3(1., -1., z), Vec3(0., 1., z)].map(|position| Vertex {
                position,
                ..Default::default()
            })
        };
        let ray = Ray::spawn(ZERO, Z, Z, 0.);
        for overlap in [false, true] {
            let mut tris = vec![flat(0.); 32];
            if overlap {
                tris.push(flat(0.5));
            }
            let obj =
                Instance::new(Geometry::triangles(tris).unwrap(), Transform::default(), 0).unwrap();
            assert_eq!(obj.escapes(0, ray), !overlap);
            assert_eq!(obj.occludes(ray, 1.), overlap);
            assert!(!obj.escapes(0, Ray { d: -Z, ..ray }));
            assert!(!obj.escapes(0, Ray { o: ZERO, ..ray }));
        }
    }
    #[test]
    fn motion_and_nonuniform_scale_preserve_distance() {
        let mut sphere = Instance::new(
            Geometry::unit_sphere(),
            Transform::scale(Vec3(1., 2., 3.)),
            0,
        )
        .unwrap();
        sphere.motion = X * 6.;
        let ray = Ray {
            o: Vec3(3., 0., -5.),
            d: Z,
            time: 0.5,
            min: 0.,
        };
        let (t, h) = sphere.hit(ray, 10.).unwrap();
        assert!((t - 2.).abs() < 1e-5 && (h.area_pdf * 8. * PI - 1.).abs() < 1e-5);
        assert!(sphere.hit(Ray { time: 0., ..ray }, 10.).is_none());
    }
    #[test]
    fn bvh_matches_brute_force() {
        let mut rng = Sampler::new(233, 4, 0);
        let objects: Vec<_> = (0..92)
            .map(|_| {
                Instance::new(
                    Geometry::unit_sphere(),
                    Transform::translation(rng.sphere() * 9.),
                    0,
                )
                .unwrap()
            })
            .collect();
        let tree = Bvh::new(&objects.iter().map(Instance::bounds).collect::<Vec<_>>());
        for _ in 0..2000 {
            let r = Ray {
                o: ZERO,
                d: rng.sphere(),
                time: 0.,
                min: 0.,
            };
            let brute = objects
                .iter()
                .filter_map(|o| o.hit(r, 99.).map(|h| h.0))
                .min_by(f32::total_cmp);
            assert_eq!(
                brute,
                tree.closest(r, 99., |i, t| objects[i].hit(r, t))
                    .map(|h| h.0)
            );
        }
    }
}
