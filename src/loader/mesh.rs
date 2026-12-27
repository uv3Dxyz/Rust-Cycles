use crate::{geometry::*, math::*, xml::*};
use std::{collections::BTreeMap, f32::consts::TAU, path::Path, sync::Arc};
type Creases = std::collections::BTreeSet<(usize, usize)>;

fn triples(s: &str) -> Result<Vec<Vec3>, String> {
    let v = floats(s)?;
    if !v.len().is_multiple_of(3) {
        return Err("expected triples".into());
    }
    Ok(v.as_chunks::<3>()
        .0
        .iter()
        .map(|p| Vec3(p[0], p[1], p[2]))
        .collect())
}
#[derive(Clone, Copy, Default)]
struct Corner {
    id: usize,
    uv: Vec3,
    normal: Vec3,
}
struct Polygons {
    points: Vec<Vec3>,
    faces: Vec<Vec<Corner>>,
}

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
pub(crate) struct Subdivision {
    pub smooth: bool,
    pub corners: bool,
    pub smooth_uv: bool,
    pub limit: bool,
}

/// Subdivide the entire mesh before splitting by material. The children of a
/// face retain its material and shading flags, including across UV seams.
pub(crate) fn refine<T: Copy>(
    points: &mut Vec<Vec3>,
    corners: &mut Vec<(usize, Vec3)>,
    faces: &mut Vec<(usize, usize, T)>,
    mode: Subdivision,
    creases: &mut Creases,
) -> Result<(), String> {
    let mut polys = Polygons {
        points: std::mem::take(points),
        faces: faces
            .iter()
            .map(|&(start, end, _)| {
                corners[start..end]
                    .iter()
                    .map(|&(id, uv)| Corner {
                        id,
                        uv,
                        normal: ZERO,
                    })
                    .collect()
            })
            .collect(),
    };
    // UV seams form their own boundaries. Keep the face ordering identical
    // while refining that topology independently of the position indices.
    let uv = if mode.smooth && mode.smooth_uv && corners.iter().any(|c| c.1 != ZERO) {
        let mut unique = BTreeMap::new();
        let mut points = Vec::new();
        let faces = polys
            .faces
            .iter()
            .map(|face| {
                face.iter()
                    .map(|c| {
                        let key = (c.id, c.uv.0.to_bits(), c.uv.1.to_bits());
                        let id = *unique.entry(key).or_insert_with(|| {
                            points.push(c.uv);
                            points.len() - 1
                        });
                        Corner {
                            id,
                            ..Default::default()
                        }
                    })
                    .collect()
            })
            .collect();
        Some(Polygons { points, faces }.subdivide(true, true, mode.limit, &mut Creases::new())?)
    } else {
        None
    };
    polys = polys.subdivide(mode.smooth, mode.corners, mode.limit, creases)?;
    if let Some(uv) = uv {
        for (face, tex) in polys.faces.iter_mut().zip(uv.faces) {
            for (p, t) in face.iter_mut().zip(tex) {
                p.uv = uv.points[t.id];
            }
        }
    }
    *points = polys.points;
    corners.clear();
    let parents = std::mem::take(faces);
    let tags = parents
        .into_iter()
        .flat_map(|(start, end, tag)| std::iter::repeat_n(tag, end - start));
    for (face, tag) in polys.faces.into_iter().zip(tags) {
        let start = corners.len();
        corners.extend(face.into_iter().map(|c| (c.id, c.uv)));
        faces.push((start, corners.len(), tag));
    }
    Ok(())
}
impl Polygons {
    fn read(e: &Element) -> Result<Self, String> {
        let points = triples(e.req("p")?)?;
        let ids = numbers::<usize>(e.req("verts")?)?;
        let counts = numbers::<usize>(e.req("nverts")?)?;
        let uv = floats(e.get("uv").or(e.get("std_uv")).unwrap_or(""))?;
        let normals = triples(
            e.get("n")
                .or(e.get("vn"))
                .or(e.get("std_vertex_normal"))
                .unwrap_or(""),
        )?;
        if !normals.is_empty() && normals.len() != points.len() {
            return Err("normal count differs from vertex count".into());
        }
        if !uv.is_empty() && uv.len() != ids.len() * 2 && uv.len() != points.len() * 2 {
            return Err("expected UV pairs per corner or vertex".into());
        }
        let mut faces = vec![];
        let mut i = 0;
        for count in counts {
            if count < 3 || count > ids.len() - i {
                return Err("invalid polygon size".into());
            }
            let mut face = vec![];
            for _ in 0..count {
                let id = ids[i];
                if id >= points.len() {
                    return Err(format!("mesh vertex {id} is out of range"));
                }
                let j = if uv.len() == ids.len() * 2 {
                    i * 2
                } else {
                    id * 2
                };
                let uv = if uv.is_empty() {
                    ZERO
                } else {
                    Vec3(uv[j], uv[j + 1], 0.)
                };
                face.push(Corner {
                    id,
                    uv,
                    normal: normals.get(id).copied().unwrap_or(ZERO),
                });
                i += 1;
            }
            faces.push(face);
        }
        if i != ids.len() {
            return Err("nverts does not sum to the number of corners".into());
        }
        Ok(Self { points, faces })
    }
    fn obj(path: &Path) -> Result<Self, String> {
        fn index(s: &str, len: usize) -> Result<usize, String> {
            let i = s
                .parse::<isize>()
                .map_err(|_| format!("invalid OBJ index '{s}'"))?;
            let n = if i < 0 { len as isize + i } else { i - 1 };
            if n < 0 || n as usize >= len {
                return Err(format!("OBJ index {s} out of range"));
            }
            Ok(n as usize)
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (mut points, mut normals, mut tex, mut faces) = (vec![], vec![], vec![], vec![]);
        for line in text.lines() {
            let line = line.split('#').next().unwrap().trim();
            let Some((tag, rest)) = line.split_once(char::is_whitespace) else {
                continue;
            };
            match tag {
                "v" | "vn" | "vt" => {
                    let c = floats(rest)?;
                    if c.len() < if tag == "vt" { 2 } else { 3 } {
                        return Err("incomplete OBJ vertex".into());
                    }
                    let v = Vec3(c[0], c[1], c.get(2).copied().unwrap_or(0.));
                    match tag {
                        "v" => points.push(v),
                        "vn" => normals.push(v),
                        _ => tex.push(v),
                    }
                }
                "f" => {
                    let mut face = vec![];
                    for word in rest.split_whitespace() {
                        let mut parts = word.split('/');
                        let id = index(parts.next().unwrap(), points.len())?;
                        let mut corner = Corner {
                            id,
                            ..Corner::default()
                        };
                        if let Some(t) = parts.next().filter(|s| !s.is_empty()) {
                            corner.uv = tex[index(t, tex.len())?];
                        }
                        if let Some(t) = parts.next().filter(|s| !s.is_empty()) {
                            corner.normal = normals[index(t, normals.len())?];
                        }
                        face.push(corner);
                    }
                    if face.len() < 3 {
                        return Err("invalid OBJ face".into());
                    }
                    faces.push(face);
                }
                _ => (),
            }
        }
        Ok(Self { points, faces })
    }

    fn subdivide(
        self,
        smooth: bool,
        corners: bool,
        limit: bool,
        creases: &mut Creases,
    ) -> Result<Self, String> {
        #[derive(Default)]
        struct Edge {
            index: usize,
            count: usize,
            sum: Vec3,
        }
        let key = |a: usize, b: usize| (a.min(b), a.max(b));
        let n = self.points.len();
        let mut points = self.points.clone();
        let mut edges = BTreeMap::<(usize, usize), Edge>::new();
        let mut adjacent = vec![(ZERO, ZERO, ZERO, 0usize, 0usize); n];
        if self.faces.iter().map(Vec::len).sum::<usize>() > 2_000_000 {
            return Err("subdivision would exceed 2 million faces".into());
        }
        for face in &self.faces {
            let center = face.iter().fold(ZERO, |a, v| a + self.points[v.id]) / face.len() as f32;
            points.push(center);
            for (i, c) in face.iter().enumerate() {
                let e = edges
                    .entry(key(c.id, face[(i + 1) % face.len()].id))
                    .or_default();
                e.count += 1;
                e.sum += center;
                adjacent[c.id].0 += center;
            }
        }
        let parent = std::mem::take(creases);
        let mut sharp = vec![0usize; n];
        for (&(a, b), e) in &mut edges {
            let sum = self.points[a] + self.points[b];
            e.index = points.len();
            let hard = parent.contains(&(a, b));
            if hard {
                creases.insert((a, e.index));
                creases.insert((b, e.index));
                sharp[a] += 1;
                sharp[b] += 1;
            }
            points.push(if smooth && !hard && e.count == 2 {
                (sum + e.sum) * 0.25
            } else {
                sum * 0.5
            });
            for (i, j) in [(a, b), (b, a)] {
                let (_, r, boundary, count, n_bound) = &mut adjacent[i];
                *count += 1;
                *r += sum * 0.5;
                if e.count == 1 || hard {
                    *boundary += self.points[j];
                    *n_bound += 1;
                }
            }
        }
        if smooth {
            for (i, (f, r, b, valence, borders)) in adjacent.into_iter().enumerate() {
                let p = self.points[i];
                let k = valence as f32;
                points[i] = match borders {
                    2 if (corners || sharp[i] == 2) && valence == 2 => p,
                    2 => (p * 6. + b) * 0.125,
                    0 | 1 if valence >= 3 => ((f + r * 2.) / k + p * (k - 3.)) / k,
                    _ => p,
                };
            }
        }
        let mut faces = vec![];
        for (face_id, face) in self.faces.iter().enumerate() {
            let len = face.len();
            let uv = face.iter().fold(ZERO, |a, c| a + c.uv) / len as f32;
            for (i, c) in face.iter().enumerate() {
                let edge = |v: Corner| Corner {
                    id: edges[&key(c.id, v.id)].index,
                    uv: (c.uv + v.uv) * 0.5,
                    normal: ZERO,
                };
                faces.push(vec![
                    Corner { normal: ZERO, ..*c },
                    edge(face[(i + 1) % len]),
                    Corner {
                        id: n + face_id,
                        uv,
                        normal: ZERO,
                    },
                    edge(face[(i + len - 1) % len]),
                ]);
            }
        }
        let mut mesh = Self { points, faces };
        if limit {
            mesh.project_limit(corners, creases);
        }
        Ok(mesh)
    }

    // All refined faces are quads. The Catmull-Clark limit stencil has
    // weights n² at the center, 4 per first neighbor and 1 per diagonal.
    fn project_limit(&mut self, corners: bool, creases: &Creases) {
        #[derive(Default, Clone)]
        struct Ring {
            faces: usize,
            neighbors: Vec3,
            diagonal: Vec3,
            boundary: Vec3,
            borders: usize,
            sharp: usize,
        }
        let mut rings = vec![Ring::default(); self.points.len()];
        let mut edges = BTreeMap::new();
        for face in &self.faces {
            for i in 0..4 {
                let a = face[i].id;
                let b = face[(i + 1) % 4].id;
                *edges.entry((a.min(b), a.max(b))).or_insert(0usize) += 1;
                rings[a].faces += 1;
                rings[a].neighbors += self.points[b];
                rings[a].diagonal += self.points[face[(i + 2) % 4].id];
            }
        }
        for ((a, b), count) in edges {
            let hard = creases.contains(&(a, b));
            if hard {
                rings[a].sharp += 1;
                rings[b].sharp += 1;
            }
            if count == 1 || hard {
                rings[a].boundary += self.points[b];
                rings[b].boundary += self.points[a];
                rings[a].borders += 1;
                rings[b].borders += 1;
            }
        }
        for (p, ring) in self.points.iter_mut().zip(rings) {
            let n = ring.faces as f32;
            *p = match ring.borders {
                2 if (corners || ring.sharp == 2) && ring.faces == 1 => *p,
                2 => (*p * 4. + ring.boundary) / 6.,
                0 if ring.faces >= 3 => {
                    (*p * (n * n) + ring.neighbors * 4. + ring.diagonal) / (n * (n + 5.))
                }
                _ => *p,
            }
        }
    }

    fn finish(self, smooth: bool) -> Result<Arc<Geometry>, String> {
        let mut normals = vec![ZERO; self.points.len()];
        if smooth {
            for face in &self.faces {
                let p = self.points[face[0].id];
                let n = face[1..].windows(2).fold(ZERO, |n, w| {
                    n + (self.points[w[0].id] - p).cross(self.points[w[1].id] - p)
                });
                for c in face {
                    normals[c.id] += n;
                }
            }
            for n in &mut normals {
                *n = n.unit();
            }
        }
        let vertex = |c: Corner| Vertex {
            position: self.points[c.id],
            uv: c.uv,
            normal: if c.normal == ZERO {
                normals[c.id]
            } else {
                c.normal
            },
        };
        Geometry::triangles(self.faces.iter().flat_map(|f| {
            f[1..]
                .windows(2)
                .map(move |pair| [vertex(f[0]), vertex(pair[0]), vertex(pair[1])])
        }))
    }
}
pub(super) fn read(e: &Element, base: &Path, smooth: bool) -> Result<Arc<Geometry>, String> {
    let mut polys = if let Some(file) = e.get("src") {
        Polygons::obj(&base.join(file))?
    } else {
        Polygons::read(e)?
    };
    let cc = match e.get("subdivision").unwrap_or("none") {
        "catmull-clark" => true,
        "linear" => false,
        "none" => return polys.finish(smooth),
        s => return Err(format!("unknown subdivision '{s}'")),
    };
    let levels = e.int("levels", 2)?;
    if levels > 6 {
        return Err("subdivision level exceeds 6".into());
    }
    for _ in 0..levels {
        polys = polys.subdivide(cc, false, false, &mut Creases::new())?;
    }
    polys.finish(smooth)
}

// Revolve an ordered radius/height profile around local Y, with a UV seam.
pub(super) fn lathe(e: &Element) -> Result<Arc<Geometry>, String> {
    let profile = floats(e.req("profile")?)?;
    let n = e.int("segments", 96)? as usize;
    let len = profile.len() / 2;
    if !profile.len().is_multiple_of(2)
        || len < 2
        || !(3..=4096).contains(&n)
        || len * n > 2_000_000
    {
        return Err("invalid lathe profile or segment count".into());
    }
    let point = |i: usize| Vec3(profile[i * 2], profile[i * 2 + 1], 0.);
    let vertex = |i: usize, j: usize| {
        let u = j as f32 / n as f32;
        let (s, c) = (TAU * ((j % n) as f32 / n as f32)).sin_cos();
        let radial = Vec3(c, 0., s);
        let direction = (point((i + 1).min(len - 1)) - point(i)).unit()
            + (point(i) - point(i.saturating_sub(1))).unit();
        let normal = (radial * direction.1 - Y * direction.0).unit();
        Vertex {
            position: radial * point(i).0 + Y * point(i).1,
            normal,
            uv: Vec3(u, i as f32 / (len - 1) as f32, 0.),
        }
    };
    Geometry::triangles((0..len - 1).flat_map(|i| {
        (0..n).flat_map(move |j| {
            let (a, b, c, d) = (
                vertex(i, j),
                vertex(i + 1, j),
                vertex(i + 1, j + 1),
                vertex(i, j + 1),
            );
            [[a, b, c], [a, c, d]]
        })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sharp_edges_propagate_and_pin_boundary_corner() {
        let mut p = vec![ZERO, X, X + Y, Y];
        let mut c: Vec<_> = (0..4).map(|i| (i, ZERO)).collect();
        let mut f = vec![(0, 4, 0)];
        let mut edges = Creases::from([(0, 1), (0, 3)]);
        for level in 0..2 {
            refine(
                &mut p,
                &mut c,
                &mut f,
                Subdivision {
                    smooth: true,
                    corners: false,
                    smooth_uv: false,
                    limit: level == 1,
                },
                &mut edges,
            )
            .unwrap();
        }
        assert_eq!(edges.len(), 8);
        assert_eq!(p[0], ZERO);
        assert!(p[2].0 < 1. && p[2].1 < 1.);
    }
    #[test]
    fn smooth_uv_follows_limit_surface_and_keeps_corners() {
        let mut p = vec![ZERO, X, X * 4., Y, X + Y, X * 4. + Y];
        let mut c: Vec<_> = [0, 1, 4, 3, 1, 2, 5, 4].map(|i| (i, p[i])).into();
        let mut f = vec![(0, 4, 1), (4, 8, 2)];
        refine(
            &mut p,
            &mut c,
            &mut f,
            Subdivision {
                smooth: true,
                corners: true,
                smooth_uv: true,
                limit: true,
            },
            &mut Creases::new(),
        )
        .unwrap();
        assert_eq!(p[0], ZERO);
        assert!((p[1].0 - 4. / 3.).abs() < 1e-6);
        for (i, uv) in c {
            assert_eq!(p[i], uv);
        }
        assert_eq!(
            f.iter().map(|t| t.2).collect::<Vec<_>>(),
            [1, 1, 1, 1, 2, 2, 2, 2]
        );
    }
}
