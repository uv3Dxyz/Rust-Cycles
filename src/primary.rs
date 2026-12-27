//! Conservative screen-space bins for coherent primary rays. The bin only
//! replaces the BVH candidate search. Exact local intersections, clipping,
//! shading and sample positions are shared with normal path traversal.
use crate::{Projection, Scene, Settings, geometry::LocalHit, math::*, scene::Hit};

const MAX: usize = 12;
#[derive(Clone, Copy, Default)]
struct Candidate {
    object: u32,
    triangle: u32,
}
#[derive(Clone, Default)]
struct Bin {
    count: usize,
    items: [Candidate; MAX],
}
pub(crate) struct Primary {
    cols: u32,
    shift: u32,
    bins: Vec<Bin>,
}

impl Primary {
    pub fn build(scene: &Scene, s: &Settings) -> Option<Self> {
        let c = &scene.camera;
        let (w, h) = (s.width, s.height);
        // Smaller bins limit overdraw on dense meshes in low-resolution previews.
        let shift = if w * h <= 128 * 1024 { 1 } else { 2 };
        let side = 1 << shift;
        let cols = w.div_ceil(side);
        let rows = h.div_ceil(side);
        let count = (cols * rows) as usize;
        if s.samples < 4
            || count > 512 * 1024
            || c.motion != ZERO
            || c.aperture != 0.
            || !matches!(
                c.projection,
                Projection::Perspective | Projection::Orthographic
            )
        {
            return None;
        }
        let to_eye = c.transform.inverse().ok()?;
        let half = w.min(h) as f32 * 0.5;
        let center = Vec3(
            (0.5 - c.shift_x) * w as f32,
            (0.5 + c.shift_y) * h as f32,
            0.,
        );
        let perspective = matches!(c.projection, Projection::Perspective);
        let scale = if perspective {
            half / (0.5 * c.fov).tan()
        } else {
            2. * half / c.ortho_scale
        };
        let mut bins = vec![Bin::default(); count];
        // Bound both allocation and construction work for dense scenes.
        let mut budget = count * 96 + 1024;
        for (id, obj) in scene.objects.iter().enumerate() {
            if !obj.camera_visible {
                continue;
            }
            if obj.motion != ZERO {
                return None;
            }
            let mesh = obj.geometry.mesh.as_ref()?;
            budget = budget.checked_sub(mesh.tris.len())?;
            let transform = to_eye * obj.transform;
            for (face, tri) in mesh.tris.iter().enumerate() {
                let mut lo = ONE * f32::INFINITY;
                let mut hi = -lo;
                // Project in homogeneous coordinates. Even when a triangle
                // crosses the eye plane, each visible point is a positive
                // combination of the projected vertices before division.
                let mut projected = [[0f64; 3]; 3];
                let mut crosses = false;
                for (vertex, q) in tri.v.iter().zip(&mut projected) {
                    let p = transform.point(vertex.position);
                    let z = if perspective { p.2 } else { 1. };
                    let x = p.0 as f64 * scale as f64 + center.0 as f64 * z as f64;
                    let y = -p.1 as f64 * scale as f64 + center.1 as f64 * z as f64;
                    if !p.finite() || !x.is_finite() || !y.is_finite() {
                        return None;
                    }
                    *q = [x, y, z as f64];
                    if z <= 1e-5 {
                        crosses = true;
                        continue;
                    }
                    let screen = Vec3((x / z as f64) as f32, (y / z as f64) as f32, 0.);
                    lo = lo.min(screen);
                    hi = hi.max(screen);
                }
                if crosses {
                    if projected.iter().all(|q| q[2] < -1e-5) {
                        continue;
                    }
                    lo = ZERO;
                    hi = Vec3(w as f32, h as f32, 0.);
                }
                // Pad both sides for projection roundoff at shared edges.
                let first = |v: f32| ((v - 0.25).floor() as u32) / side;
                let past = |v: f32| ((v + 0.25).ceil() as u32).div_ceil(side);
                let (x0, y0) = (first(lo.0).min(cols), first(lo.1).min(rows));
                let (x1, y1) = (past(hi.0).min(cols), past(hi.1).min(rows));
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }
                budget = budget.checked_sub(((x1 - x0) * (y1 - y0)) as usize)?;
                // For each edge, find the corner of a padded bin furthest
                // inside its half-plane. If even that corner is outside,
                // all primary samples in the bin must miss this triangle.
                let edges = [0, 1, 2].map(|i| {
                    let [ax, ay, az] = projected[i];
                    let [bx, by, bz] = projected[(i + 1) % 3];
                    let [cx, cy, cz] = projected[(i + 2) % 3];
                    let a = ay * bz - az * by;
                    let b = az * bx - ax * bz;
                    let c = ax * by - ay * bx;
                    let sign = (a * cx + b * cy + c * cz).signum();
                    let half = side as f64 * 0.5;
                    let pad = (a.abs() + b.abs()) * (half + 0.25);
                    [a * sign, b * sign, c * sign + pad]
                });
                for y in y0..y1 {
                    let cy = (y as f64 + 0.5) * side as f64;
                    let row = &mut bins[(y * cols + x0) as usize..(y * cols + x1) as usize];
                    for (offset, bin) in row.iter_mut().enumerate() {
                        let cx = ((x0 as usize + offset) as f64 + 0.5) * side as f64;
                        if edges.iter().any(|&[a, b, c]| a * cx + b * cy + c < 0.) {
                            continue;
                        }
                        if bin.count < MAX {
                            bin.items[bin.count] = Candidate {
                                object: id as u32,
                                triangle: face as u32,
                            };
                            bin.count += 1;
                        } else {
                            bin.count = MAX + 1;
                        }
                    }
                }
            }
        }
        Some(Self { cols, bins, shift })
    }

    pub fn empty(&self, x: u32, y: u32) -> bool {
        self.bins[((y >> self.shift) * self.cols + (x >> self.shift)) as usize].count == 0
    }

    pub fn intersect<'a>(
        &self,
        scene: &'a Scene,
        x: u32,
        y: u32,
        ray: Ray,
        end: f32,
    ) -> Option<Hit<'a>> {
        self.traverse::<false>(scene, x, y, ray, end)
    }

    pub fn emission(&self, scene: &Scene, x: u32, y: u32, ray: Ray) -> Option<Vec3> {
        let h = self.traverse::<true>(scene, x, y, ray, scene.camera.far)?;
        Some(scene.shader(h.id).camera_emission(h.surface))
    }

    fn traverse<'a, const COORDINATES_ONLY: bool>(
        &self,
        scene: &'a Scene,
        x: u32,
        y: u32,
        ray: Ray,
        end: f32,
    ) -> Option<Hit<'a>> {
        let bin = &self.bins[((y >> self.shift) * self.cols + (x >> self.shift)) as usize];
        if bin.count > MAX {
            return scene.intersect(ray, end, true);
        }
        let mut best = end;
        let mut hit = None;
        let mut last = u32::MAX;
        let mut local = ray;
        for &Candidate { object, triangle } in &bin.items[..bin.count] {
            let obj = &scene.objects[object as usize];
            if object != last {
                local = obj.local_ray(ray);
                last = object;
            }
            let tri = &obj.geometry.mesh.as_ref().unwrap().tris[triangle as usize];
            if let Some((t, (u, v))) = tri.hit(local, best.next_up()) {
                if t == best {
                    // Match BVH ordering for coplanar faces and exact ties.
                    return scene.intersect(ray, end, true);
                }
                best = t;
                hit = Some((object as usize, triangle as usize, u, v));
            }
        }
        hit.map(|(id, i, u, v)| Hit {
            id,
            face: i,
            distance: best,
            surface: if COORDINATES_ONLY {
                scene.objects[id].coordinates(i, u, v)
            } else {
                scene.objects[id].surface(LocalHit::Triangle(i, u, v), ray.time)
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse_scene, sampling::Sampler};
    #[test]
    fn primary_matches_full_traversal() {
        for kind in ["perspective", "orthographic"] {
            let (mut scene,mut s)=parse_scene(&format!(r#"<cycles>
            <camera type="{kind}" width="73" height="51" shift_x=".063" shift_y="-.09" ortho_scale="3" fov_degrees="53"/>
            <integrator samples="8"/>
            <transform translate=".3 .15 3" scale="-1.1 .7 1" rotate="30 0 1 0">
              <mesh P="-1 -1 0 -1 1 0 1 1 0 1 -1 0" verts="0 1 2 3" nverts="4"/>
            </transform>
            <mesh P="-.2 -.1 -1 .8 -.7 2 .3 .1 2" verts="0 1 2" nverts="3"/>
            <mesh P="-.8 -.5 2 -.3 .5 2 .3 -.5 2" verts="0 1 2" nverts="3"/>
            </cycles>"#),".").unwrap();
            let bins = Primary::build(&scene, &s).unwrap();
            for y in 0..s.height {
                for x in 0..s.width {
                    for i in 0..s.samples {
                        let ray = scene
                            .camera
                            .ray(
                                x,
                                y,
                                s.width,
                                s.height,
                                &mut Sampler::new(37, y * s.width + x, i),
                            )
                            .unwrap();
                        let result = |h: Hit| (h.id, h.distance, h.surface.uv, h.surface.normal);
                        assert_eq!(
                            bins.intersect(&scene, x, y, ray, scene.camera.far)
                                .map(result),
                            scene.intersect(ray, scene.camera.far, true).map(result)
                        );
                    }
                }
            }
            s.samples = 1;
            assert!(Primary::build(&scene, &s).is_none());
            s.samples = 8;
            scene.camera.aperture = 0.1;
            assert!(Primary::build(&scene, &s).is_none());
            scene.camera.aperture = 0.;
            scene.objects[0].motion = X;
            assert!(Primary::build(&scene, &s).is_none());
        }
    }
}
