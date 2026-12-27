//! Camera-dependent edge subdivision before acceleration structure construction.
use super::*;
use crate::geometry::Surface;
type Face = [Vertex; 3];

fn sphere_base() -> Vec<Face> {
    let point = |i: usize, j: usize| {
        let uv = Vec3(i as f32 / 16., j as f32 / 8., 0.);
        let (s, c) = ((uv.0 - 0.5) * 2. * PI).sin_cos();
        let (y, r) = ((uv.1 - 0.5) * PI).sin_cos();
        let p = match j {
            0 => -Y,
            8 => Y,
            _ if i == 16 || i == 0 => Vec3(-r, y, 0.),
            _ => Vec3(c * r, y, s * r),
        };
        Vertex {
            position: p,
            normal: p,
            uv,
        }
    };
    let mut faces = vec![];
    for i in 0..16 {
        for j in 0..8 {
            let (a, b, c, d) = (
                point(i, j),
                point(i, j + 1),
                point(i + 1, j + 1),
                point(i + 1, j),
            );
            if j < 7 {
                faces.push([a, b, c]);
            }
            if j > 0 {
                faces.push([a, c, d]);
            }
        }
    }
    faces
}

fn midpoint(a: Vertex, b: Vertex, sphere: bool) -> Vertex {
    let p = (a.position + b.position) * 0.5;
    let mut uv = (a.uv + b.uv) * 0.5;
    if sphere {
        let n = p.unit();
        let actual = Geometry::sphere(n).uv;
        if n.2 != 0. || n.0 > 0. {
            uv.0 = actual.0;
        }
        uv.1 = actual.1;
        Vertex {
            position: n,
            normal: n,
            uv,
        }
    } else {
        Vertex {
            position: p,
            normal: (a.normal + b.normal).unit(),
            uv,
        }
    }
}

// Adjacent faces make the same split decision from the two endpoints alone.
// Rotate the vertex order to reduce the eight masks to four winding cases.
fn subdivide(mut face: Face, split: [bool; 3], sphere: bool, out: &mut Vec<Face>) {
    let n = split.iter().filter(|&&b| b).count();
    match n {
        0 => {
            out.push(face);
            return;
        }
        1 => face.rotate_left(split.iter().position(|&b| b).unwrap()),
        2 => face.rotate_left((split.iter().position(|&b| !b).unwrap() + 1) % 3),
        _ => (),
    }
    let [a, b, c] = face;
    let ab = midpoint(a, b, sphere);
    if n == 1 {
        out.extend([[a, ab, c], [ab, b, c]]);
        return;
    }
    let bc = midpoint(b, c, sphere);
    out.push([ab, b, bc]);
    if n == 2 {
        out.extend([[a, ab, bc], [a, bc, c]]);
    } else {
        let ca = midpoint(c, a, sphere);
        out.extend([[a, ab, ca], [ca, bc, c], [ca, ab, bc]]);
    }
}

fn key(p: Vec3) -> [u32; 3] {
    [p.0, p.1, p.2].map(|x| if x == 0. { 0 } else { x.to_bits() })
}
fn cross([a, b, c]: Face) -> Vec3 {
    (b.position - a.position).cross(c.position - a.position)
}

pub(super) fn dice(
    geometry: &Geometry,
    shader: &Shader,
    state: &State,
    camera: &Camera,
    s: &Settings,
) -> Result<Arc<Geometry>, String> {
    let (rate, levels) = state.dicing.unwrap_or((8., 7));
    let sphere = geometry.mesh.is_none();
    let mut faces = geometry
        .mesh
        .as_ref()
        .map_or_else(sphere_base, |m| m.tris.iter().map(|t| t.v).collect());
    let to_eye = camera.transform.inverse()? * state.transform;
    let size = s.width.min(s.height) as f32;
    let split = |a: Vertex, b: Vertex| {
        let (p, q) = (to_eye.point(a.position), to_eye.point(b.position));
        let mid = (p + q) * 0.5;
        let footprint = match camera.projection {
            Projection::Perspective => 2. * mid.2.abs().max(camera.near) * (camera.fov * 0.5).tan(),
            Projection::Orthographic => camera.ortho_scale,
            Projection::Equirectangular => mid.length() * PI,
            Projection::Fisheye => mid.length() * camera.fov,
        };
        (p - q).length() * size > rate * footprint
    };
    for _ in 0..levels {
        let mut next = Vec::with_capacity(faces.len());
        let before = faces.len();
        for [a, b, c] in faces {
            subdivide(
                [a, b, c],
                [split(a, b), split(b, c), split(c, a)],
                sphere,
                &mut next,
            );
            if next.len() > 1_000_000 {
                return Err("mesh exceeds one million diced triangles, increase dicing_rate or lower max_dicing_level".into());
            }
        }
        faces = next;
        if faces.len() == before {
            break;
        }
    }
    let mut normals = HashMap::<_, Vec3>::new();
    if faces.iter().flatten().any(|v| v.normal == ZERO) {
        for face in &faces {
            let ng = cross(*face);
            for v in face {
                *normals.entry(key(v.position)).or_default() += ng;
            }
        }
        for n in normals.values_mut() {
            *n = n.unit();
        }
    }
    let inv = state.transform.inverse()?;
    let smooth = sphere || state.smooth;
    // Heights depend only on the original mesh. Keep normal reductions in
    // face order so scheduling cannot change the geometry.
    crate::film::parallel_chunks(&mut faces, s.threads, 256, |_, part| {
        for v in part.iter_mut().flatten() {
            let local = v.position;
            let n = if v.normal == ZERO {
                normals[&key(local)]
            } else {
                v.normal
            };
            let normal = inv.transpose_vector(n).unit();
            let h = shader.height(Surface {
                space: Some((&inv, geometry.texture_space().1)),
                generated: geometry.generated(local),
                p: state.transform.point(local),
                local,
                normal,
                geometric: normal,
                uv: v.uv,
                tangent: normal.tangent(),
                area_pdf: 0.,
            });

            v.position += n * h;
            v.normal = ZERO;
        }
    });
    if faces.iter().flatten().any(|v| !v.position.finite()) {
        return Err("non-finite displaced position".into());
    }
    if smooth {
        let mut displaced = HashMap::<_, Vec3>::new();
        for face in &faces {
            let ng = cross(*face);
            for v in face {
                *displaced.entry(key(v.position)).or_default() += ng;
            }
        }
        for n in displaced.values_mut() {
            *n = n.unit();
        }
        for v in faces.iter_mut().flatten() {
            v.normal = displaced[&key(v.position)];
        }
    }
    Geometry::triangles(faces)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_masks_preserve_winding_and_area() {
        let face = [ZERO, X, Y].map(|position| Vertex {
            position,
            normal: Z,
            uv: position,
        });
        for mask in 0..8u32 {
            let mut out = vec![];
            subdivide(face, [1, 2, 4].map(|i| mask & i != 0), false, &mut out);
            assert_eq!(out.len(), 1 + mask.count_ones() as usize);
            assert!(out.iter().all(|f| cross(*f).2 > 0.));
            assert_eq!(out.into_iter().map(|f| cross(f).2).sum::<f32>(), 1.);
        }
    }
}
