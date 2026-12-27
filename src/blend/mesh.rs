//! Mesh storage evolved from MVert/MLoop/MPoly to CustomData and then
//! AttributeStorage. Resolve attributes by domain and name in the file.
use super::{Record, Res};
use crate::*;
use std::{collections::BTreeMap, sync::Arc};

pub(super) type Parts = Vec<(usize, Arc<Geometry>)>;
// AttributeSingle shares one value over an entire domain. Keep the
// distinction explicit so a truncated array is never interpreted as a scalar.
#[derive(Clone, Copy)]
struct Attribute<'a> {
    values: Record<'a>,
    single: bool,
}
impl Attribute<'_> {
    fn index(self, i: usize) -> usize {
        if self.single { 0 } else { i }
    }
}
#[derive(Default)]
struct Layers<'a> {
    positions: Option<Attribute<'a>>,
    indices: Option<Attribute<'a>>,
    uv: Option<Attribute<'a>>,
    material: Option<Attribute<'a>>,
    sharp: Option<Attribute<'a>>,
    edges: Option<Attribute<'a>>,
    crease: Option<Attribute<'a>>,
    verts: Option<Record<'a>>,
    loops: Option<Record<'a>>,
    faces: Option<Record<'a>>,
}
fn layers<'a>(m: Record<'a>) -> Layers<'a> {
    let mut out = Layers {
        verts: m.link("mvert"),
        loops: m.link("mloop"),
        faces: m.link("mpoly"),
        ..Default::default()
    };
    let selected = m.text("active_uv_map_attribute");
    let mut add = |name: &str, domain: i32, ty: i32, block: Record<'a>, single: bool| {
        let attr = Some(Attribute {
            values: block,
            single,
        });
        match (domain, name, ty) {
            (0, "position", _) => out.positions = attr,
            (0, _, 0) => out.verts = Some(block),
            (1, ".edge_verts", _) | (1, _, 3) => out.edges = attr,
            (1, "crease_edge", _) => out.crease = attr,
            (2, "material_index", _) => out.material = attr,
            (2, "sharp_face", _) => out.sharp = attr,
            (2, _, 25) => out.faces = Some(block),
            (3, ".corner_vert", _) => out.indices = attr,
            (3, _, 26) => out.loops = Some(block),
            (3, _, 16 | 49) if out.uv.is_none() || name == selected => out.uv = attr,
            _ => (),
        }
    };
    for (domain, keys) in [
        (0, ["vert_data", "vdata"]),
        (1, ["edge_data", "edata"]),
        (2, ["face_data", "pdata"]),
        (3, ["corner_data", "ldata"]),
    ] {
        let Some(list) = keys
            .iter()
            .find_map(|k| m.sub(k).and_then(|d| d.link("layers")))
        else {
            continue;
        };
        for i in 0..list.len() {
            let Some(l) = list.at(i) else { continue };
            if let Some(data) = l.link("data") {
                add(
                    &l.text("name"),
                    domain,
                    l.int("type").unwrap_or(-1),
                    data,
                    false,
                );
            }
        }
    }
    if let Some(attrs) = m
        .sub("attribute_storage")
        .and_then(|s| s.link("dna_attributes"))
    {
        for i in 0..attrs.len() {
            let Some(a) = attrs.at(i) else { continue };
            if let Some(storage) = a.link("data")
                && let Some(data) = storage.link("data")
            {
                let single =
                    storage.kind() == "AttributeSingle" || storage.int("is_single") == Some(1);
                let ty = if a.int("data_type") == Some(6) {
                    49
                } else {
                    -1
                };
                add(
                    &a.text("name"),
                    a.int("domain").unwrap_or(-1),
                    ty,
                    data,
                    single,
                );
            }
        }
    }
    out
}
fn count(m: Record, names: &[&str]) -> Res<usize> {
    let n = names.iter().find_map(|key| m.int(key)).unwrap_or(0);
    if !(0..=50_000_000).contains(&n) {
        return Err("invalid mesh count".into());
    }
    Ok(n as usize)
}
pub(super) fn read(m: Record, subdivision: &[crate::loader::Subdivision]) -> Res<Parts> {
    let nv = count(m, &["totvert", "verts_num"])?;
    let nf = count(m, &["totpoly", "faces_num"])?;
    let nc = count(m, &["totloop", "corners_num"])?;
    if nf == 0 || nv == 0 {
        return Ok(vec![]);
    }
    let data = layers(m);
    let doc = m.doc;
    let offsets = m
        .link("poly_offset_indices")
        .or_else(|| m.link("face_offset_indices"));
    let mut points = vec![];
    // Generated coordinates belong to the entire undeformed mesh. Splitting
    // faces by material must not rescale the texture on each part.
    let mut texture_bounds = crate::bvh::Bounds::default();
    for i in 0..nv {
        let p = if let Some(b) = data.positions {
            let get = |j| {
                doc.float_at(b.values.bytes, 3 * b.index(i) + j)
                    .ok_or("invalid mesh position")
            };
            Vec3(get(0)?, get(1)?, get(2)?)
        } else {
            let [x, y, z] = data
                .verts
                .and_then(|r| r.at(i)?.array("co"))
                .ok_or("missing MVert or position attribute")?;
            Vec3(x, y, z)
        };
        texture_bounds.grow(p);
        points.push(p);
    }
    let mut faces = vec![];
    let mut corners = vec![];
    for i in 0..nf {
        let poly = data.faces.and_then(|r| r.at(i));
        let (start, end) = if let Some(b) = offsets {
            let get = |i| doc.int_at(b.bytes, i).ok_or("missing face offsets");
            (get(i)?, get(i + 1)?)
        } else {
            let r = poly.ok_or("missing MPoly and face offsets")?;
            let a = r.int("loopstart").ok_or("missing polygon start")?;
            let len = r.int("totloop").ok_or("missing polygon size")?;
            (a, a.checked_add(len).ok_or("face overflow")?)
        };
        if start < 0
            || start as usize != corners.len()
            || end < start
            || end as usize > nc
            || end - start < 3
        {
            return Err(format!("invalid corner range on face {i}"));
        }
        let (start, end) = (start as usize, end as usize);
        let slot = data
            .material
            .and_then(|b| doc.int_at(b.values.bytes, b.index(i)))
            .or_else(|| poly?.int("mat_nr"))
            .unwrap_or(0);
        let smooth = data
            .sharp
            .and_then(|b| b.values.bytes.get(b.index(i)))
            .map(|&v| v == 0)
            .or_else(|| Some(poly?.int("flag")? & 1 != 0))
            .unwrap_or(true);
        for j in start..end {
            let index = data
                .indices
                .and_then(|b| doc.int_at(b.values.bytes, b.index(j)))
                .or_else(|| data.loops?.at(j)?.int("v"))
                .ok_or("missing corner vertex attribute")? as usize;
            if index >= nv {
                return Err("vertex index out of bounds".into());
            }
            let uv = if let Some(attr) = data.uv {
                let j = attr.index(j);
                let b = attr.values;
                let [u, v] = if b.kind() == "MLoopUV" {
                    b.at(j)
                        .and_then(|r| r.array("uv"))
                        .ok_or("invalid MLoopUV")?
                } else {
                    [
                        doc.float_at(b.bytes, 2 * j).ok_or("invalid u")?,
                        doc.float_at(b.bytes, 2 * j + 1).ok_or("invalid v")?,
                    ]
                };
                Vec3(u, v, 0.)
            } else {
                ZERO
            };
            corners.push((index, uv));
        }
        faces.push((start, end, (slot.max(0) as usize, smooth)));
    }
    let mut creases = std::collections::BTreeSet::new();
    if !subdivision.is_empty()
        && let Some(edges) = data.edges
    {
        for i in 0..count(m, &["totedge", "edges_num"])? {
            let j = edges.index(i);
            let edge = edges.values.at(j);
            let hard = if let Some(attr) = data.crease {
                doc.float_at(attr.values.bytes, attr.index(i))
                    .is_some_and(|x| x >= 1.)
            } else {
                edge.and_then(|e| e.int("crease")) == Some(255)
            };
            if !hard {
                continue;
            }
            let endpoint = |index: usize| {
                if edges.values.kind() == "MEdge" {
                    edge.and_then(|e| e.int(["v1", "v2"][index]))
                } else {
                    doc.int_at(edges.values.bytes, 2 * j + index)
                }
            };
            let a = endpoint(0).ok_or("missing crease vertex")? as usize;
            let b = endpoint(1).ok_or("missing crease vertex")? as usize;
            if a >= nv || b >= nv {
                return Err("invalid crease vertex".into());
            }
            creases.insert((a.min(b), a.max(b)));
        }
    }
    for &mode in subdivision {
        crate::loader::refine(&mut points, &mut corners, &mut faces, mode, &mut creases)?;
    }
    let mut normals = vec![ZERO; points.len()];
    let mut face_normals = Vec::with_capacity(faces.len());
    for &(start, end, (_, smooth)) in &faces {
        let face = &corners[start..end];
        let p = points[face[0].0];
        let normal = face[1..].windows(2).fold(ZERO, |n, w| {
            n + (points[w[0].0] - p).cross(points[w[1].0] - p)
        });
        if smooth {
            let unit = normal.unit();
            for (i, &(id, _)) in face.iter().enumerate() {
                let edge = |j: usize| (points[face[j % face.len()].0] - points[id]).unit();
                let angle = edge(i + face.len() - 1)
                    .dot(edge(i + 1))
                    .clamp(-1., 1.)
                    .acos();
                normals[id] += unit * angle;
            }
        }
        face_normals.push(normal);
    }
    for n in &mut normals {
        *n = n.unit();
    }
    let mut batches = BTreeMap::<usize, Vec<[Vertex; 3]>>::new();
    for ((start, end, (slot, smooth)), normal) in faces.into_iter().zip(face_normals) {
        if normal == ZERO {
            continue;
        }
        let vertices: Vec<_> = corners[start..end]
            .iter()
            .map(|&(i, uv)| Vertex {
                position: points[i],
                normal: if smooth { normals[i] } else { ZERO },
                uv,
            })
            .collect();
        triangulate(&vertices, normal, batches.entry(slot).or_default())?;
    }
    batches
        .into_iter()
        .map(|(slot, tris)| {
            Ok((
                slot,
                Geometry::triangles_with_bounds(tris, Some(texture_bounds))?,
            ))
        })
        .collect()
}

// Ear clipping preserves face winding and the UV at every loop corner.
fn triangulate(v: &[Vertex], normal: Vec3, out: &mut Vec<[Vertex; 3]>) -> Res<()> {
    let n = v.len();
    let turn = |a: usize, b: usize, c: usize| {
        (v[b].position - v[a].position)
            .cross(v[c].position - v[a].position)
            .dot(normal)
    };
    if (0..n).all(|i| turn(i, (i + 1) % n, (i + 2) % n) >= 0.) {
        for i in 1..n - 1 {
            out.push([v[0], v[i], v[i + 1]]);
        }
        return Ok(());
    }
    if n > 4096 {
        return Err("concave polygon exceeds 4096 corners".into());
    }
    let mut ids: Vec<_> = (0..n).collect();
    while ids.len() > 3 {
        let n = ids.len();
        let mut found = false;
        for i in 0..n {
            let (a, b, c) = (ids[(i + n - 1) % n], ids[i], ids[(i + 1) % n]);
            if turn(a, b, c) <= 0. {
                continue;
            }
            if ids.iter().any(|&j| {
                j != a
                    && j != b
                    && j != c
                    && turn(a, b, j) >= 0.
                    && turn(b, c, j) >= 0.
                    && turn(c, a, j) >= 0.
            }) {
                continue;
            }
            out.push([v[a], v[b], v[c]]);
            ids.remove(i);
            found = true;
            break;
        }
        if !found {
            return Err("unable to triangulate a degenerate or self-intersecting face".into());
        }
    }
    out.push([v[ids[0]], v[ids[1]], v[ids[2]]]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn concave_face_preserves_area() {
        let poly = [ZERO, X * 2., X * 2. + Y * 2., X + Y, Y * 2.].map(|position| Vertex {
            position,
            uv: position,
            normal: Z,
        });
        let mut tris = vec![];
        triangulate(&poly, Z, &mut tris).unwrap();
        assert_eq!(tris.len(), 3);
        let area: f32 = tris
            .iter()
            .map(|[a, b, c]| (b.position - a.position).cross(c.position - a.position).2 * 0.5)
            .sum();
        assert_eq!(area, 3.);
    }
}
