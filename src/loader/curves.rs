//! Tessellate variable-radius strands with a parallel-transport frame.
//! The seam is shared geometrically, with separate UVs at u=0 and u=1.
use crate::{
    xml::{Element, floats, numbers},
    *,
};
use std::{f32::consts::TAU, sync::Arc};

#[derive(Clone, Copy)]
struct Point {
    p: Vec3,
    r: f32,
}

fn interpolate(control: &[Point], basis: &str, steps: usize) -> Result<Vec<Point>, String> {
    let n = control.len();
    let spans = match basis {
        "linear" => return Ok(control.to_vec()),
        "catmull-rom" => n - 1,
        "bezier" if (n - 1).is_multiple_of(3) => (n - 1) / 3,
        "bezier" => return Err("cubic Bezier curves need 3n + 1 control points".into()),
        _ => return Err(format!("unknown curve basis '{basis}'")),
    };
    let mut result = vec![];
    for i in 0..spans {
        for j in 0..steps {
            let t = j as f32 / steps as f32;
            let u = 1. - t;
            let (ids, w) = if basis == "bezier" {
                let b = 3 * i;
                (
                    [b, b + 1, b + 2, b + 3],
                    [u * u * u, 3. * u * u * t, 3. * u * t * t, t * t * t],
                )
            } else {
                let (t2, t3) = (t * t, t * t * t);
                (
                    [i.saturating_sub(1), i, i + 1, (i + 2).min(n - 1)],
                    [
                        (-t + 2. * t2 - t3) * 0.5,
                        1. - 2.5 * t2 + 1.5 * t3,
                        (t + 4. * t2 - 3. * t3) * 0.5,
                        (t3 - t2) * 0.5,
                    ],
                )
            };
            let mut p = ZERO;
            let mut r = 0.;
            for j in 0..4 {
                p += control[ids[j]].p * w[j];
                r += control[ids[j]].r * w[j];
            }
            result.push(Point { p, r: r.max(0.) });
        }
    }
    result.push(control[n - 1]);
    Ok(result)
}

fn strand(
    points: &[Point],
    sides: usize,
    caps: bool,
    out: &mut Vec<[Vertex; 3]>,
) -> Result<(), String> {
    let mut last = vec![];
    let mut x = ZERO;
    let mut prev = ZERO;
    let mut distance = 0.;
    let length = points
        .windows(2)
        .map(|p| (p[1].p - p[0].p).length())
        .sum::<f32>();
    for (i, &point) in points.iter().enumerate() {
        let a = points[i.saturating_sub(1)];
        let b = points[(i + 1).min(points.len() - 1)];
        let t = (b.p - a.p).unit();
        if t == ZERO {
            return Err("curve has coincident or reversing control points".into());
        }
        distance += (point.p - a.p).length();
        if i == 0 {
            x = t.tangent();
        } else {
            // Minimal rotation taking the previous tangent to this one.
            let v = prev.cross(t);
            x = (x + v.cross(x) + v.cross(v.cross(x)) / (1. + prev.dot(t)).max(1e-6)).unit();
            x = (x - t * t.dot(x)).unit();
            if x == ZERO {
                x = t.tangent();
            }
        }
        let y = t.cross(x);
        let slope = (b.r - a.r) / (b.p - a.p).length();
        let ring: Vec<_> = (0..=sides)
            .map(|j| {
                let (s, c) = (TAU * (j % sides) as f32 / sides as f32).sin_cos();
                let radial = x * c + y * s;
                Vertex {
                    position: point.p + radial * point.r,
                    normal: (radial - t * slope).unit(),
                    uv: Vec3(j as f32 / sides as f32, distance / length, 0.),
                }
            })
            .collect();
        if caps && (i == 0 || i + 1 == points.len()) && point.r > 0. {
            let normal = if i == 0 { -t } else { t };
            for j in 0..sides {
                let mut tri = [
                    Vertex {
                        position: point.p,
                        normal,
                        uv: ZERO,
                    },
                    Vertex { normal, ..ring[j] },
                    Vertex {
                        normal,
                        ..ring[j + 1]
                    },
                ];
                if i == 0 {
                    tri.swap(1, 2);
                }
                out.push(tri);
            }
        }
        if i > 0 {
            for j in 0..sides {
                out.push([last[j], last[j + 1], ring[j]]);
                out.push([ring[j], last[j + 1], ring[j + 1]]);
            }
        }
        prev = t;
        last = ring;
    }
    Ok(())
}

pub(super) fn read(e: &Element) -> Result<Arc<Geometry>, String> {
    let p = floats(e.req("p")?)?;
    let n = p.len() / 3;
    if n < 2 || !p.len().is_multiple_of(3) {
        return Err("curve P requires at least two triples".into());
    }
    let counts = e
        .get("nverts")
        .map(numbers::<usize>)
        .transpose()?
        .unwrap_or_else(|| vec![n]);
    let radii = floats(e.get("radius").unwrap_or("0.015"))?;
    if !matches!(radii.len(), 1 | 2) && radii.len() != n || radii.iter().any(|r| *r < 0.) {
        return Err("curve radius must be constant, root/tip, or one per point".into());
    }
    let steps = e.int("steps", 6)? as usize;
    let sides = e.int("sides", 8)? as usize;
    let caps = e.flag("caps", true)?;
    let basis = e.get("basis").unwrap_or("catmull-rom");
    if !(1..=64).contains(&steps) || !(3..=128).contains(&sides) {
        return Err("curve steps or sides outside supported range".into());
    }
    let mut first = 0;
    let mut triangles = vec![];
    for count in counts {
        if count < 2
            || count > n - first
            || count * sides * steps > 1_000_000
            || triangles.len() > 2_000_000
        {
            return Err("invalid or excessive strand size".into());
        }
        let control: Vec<_> = (0..count)
            .map(|i| {
                let a = (first + i) * 3;
                let t = i as f32 / (count - 1) as f32;
                let r = match radii.len() {
                    1 => radii[0],
                    2 => radii[0] * (1. - t) + radii[1] * t,
                    _ => radii[first + i],
                };
                Point {
                    p: Vec3(p[a], p[a + 1], p[a + 2]),
                    r,
                }
            })
            .collect();
        let path = interpolate(&control, basis, steps)?;
        strand(&path, sides, caps, &mut triangles)?;
        first += count;
    }
    if first != n {
        return Err("curve nverts does not sum to point count".into());
    }
    Geometry::triangles(triangles)
}
