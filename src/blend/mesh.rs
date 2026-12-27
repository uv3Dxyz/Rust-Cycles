//! Mesh storage evolved from MVert/MLoop/MPoly to CustomData and then
//! AttributeStorage. Resolve attributes by domain and name in the file.
use super::{Record, Res};
use crate::*;
use std::{collections::BTreeMap, sync::Arc};

pub(super) type Parts = Vec<(usize, Arc<Geometry>)>;
#[derive(Default)]
struct Layers<'a> {
    positions: Option<Record<'a>>,
    indices: Option<Record<'a>>,
    uv: Option<Record<'a>>,
    material: Option<Record<'a>>,
    sharp: Option<Record<'a>>,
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
    let mut add = |name: &str, domain: i32, ty: i32, block: Record<'a>| match (domain, name, ty) {
        (0, "position", _) => out.positions = Some(block),
        (0, _, 0) => out.verts = Some(block),
        (2, "material_index", _) => out.material = Some(block),
        (2, "sharp_face", _) => out.sharp = Some(block),
        (2, _, 25) => out.faces = Some(block),
        (3, ".corner_vert", _) => out.indices = Some(block),
        (3, _, 26) => out.loops = Some(block),
        (3, _, 16 | 49) if out.uv.is_none() || name == selected => out.uv = Some(block),
        _ => (),
    };
    for (domain, keys) in [
        (0, ["vert_data", "vdata"]),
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
                add(&l.text("name"), domain, l.int("type").unwrap_or(-1), data);
            }
        }
    }
    if let Some(attrs) = m
        .sub("attribute_storage")
        .and_then(|s| s.link("dna_attributes"))
    {
        for i in 0..attrs.len() {
            let Some(a) = attrs.at(i) else { continue };
            if let Some(data) = a.link("data").and_then(|r| r.link("data")) {
                let ty = if a.int("data_type") == Some(6) {
                    49
                } else {
                    -1
                };
                add(&a.text("name"), a.int("domain").unwrap_or(-1), ty, data);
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
pub(super) fn read(m: Record, subdivision: &[bool]) -> Res<Parts> {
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
    for i in 0..nv {
        let p = if let Some(b) = data.positions {
            let get = |j| {
                doc.float_at(b.bytes, 3 * i + j)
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
            .and_then(|b| doc.int_at(b.bytes, i))
            .or_else(|| poly?.int("mat_nr"))
            .unwrap_or(0);
        let smooth = data
            .sharp
            .and_then(|b| b.bytes.get(i))
            .map(|&v| v == 0)
            .or_else(|| Some(poly?.int("flag")? & 1 != 0))
            .unwrap_or(true);
        for j in start..end {
            let index = data
                .indices
                .and_then(|b| doc.int_at(b.bytes, j))
                .or_else(|| data.loops?.at(j)?.int("v"))
                .ok_or("missing corner vertex attribute")? as usize;
            if index >= nv {
                return Err("vertex index out of bounds".into());
            }
            let uv = if let Some(b) = data.uv {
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
    for &mode in subdivision {
        crate::loader::refine(&mut points, &mut corners, &mut faces, mode)?;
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
            for &(id, _) in face {
                normals[id] += normal;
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
        .map(|(slot, tris)| Ok((slot, Geometry::triangles(tris)?)))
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
