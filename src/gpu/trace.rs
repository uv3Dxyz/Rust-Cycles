use super::ir::*;
use crate::Y;
#[derive(Clone, Copy)]
pub struct Ray<'a> {
    pub p: E<'a>,
    pub d: E<'a>,
    pub time: E<'a>,
    pub min: E<'a>,
}
#[derive(Clone, Copy)]
pub struct Intersection<'a> {
    pub t: E<'a>,
    pub obj: E<'a>,
    pub tri: E<'a>,
    pub u: E<'a>,
    pub v: E<'a>,
}
#[derive(Clone, Copy)]
pub struct Hit<'a> {
    pub object: Option<E<'a>>,
    pub generated: E<'a>,
    pub p: E<'a>,
    pub local: E<'a>,
    pub uv: E<'a>,
    pub n: E<'a>,
    pub ng: E<'a>,
    pub tangent: E<'a>,
    pub front: E<'a>,
    pub pdf_area: E<'a>,
}
pub fn transform<'a>(obj: E<'a>, v: E<'a>) -> E<'a> {
    obj.vec(0) * v.x() + obj.vec(3) * v.y() + obj.vec(6) * v.z()
}
pub fn normal<'a>(obj: E<'a>, v: E<'a>) -> E<'a> {
    obj.k
        .xyz(obj.vec(0).dot(v), obj.vec(3).dot(v), obj.vec(6).dot(v))
}
pub fn offset<'a>(p: E<'a>, n: E<'a>, d: E<'a>) -> E<'a> {
    let k = p.k;
    let scale = k.f(2e-5) + k.f(2e-6) * p.abs().peak();
    p + n * n.dot(d).lt(k.f(0.)).select(-scale, scale)
}

// Traversal advances to the first child or follows the precomputed escape
// address. The same loop works at the instance and triangle levels.
fn traverse<'a>(
    root: E<'a>,
    ray: Ray<'a>,
    end: Var<'a>,
    first_hit: bool,
    mut leaf: impl FnMut(E<'a>),
) {
    // In a scene fully covered by hardware ray queries there is no
    // software tree. Do not emit either traversal loop into the shader.
    if root.is_zero_address() {
        return;
    }
    let k = root.k;
    let node = root.var();
    let stop = root.word(6);
    // Bvh::pack widens bounds to cover the substitute direction, including
    // parallel rays exactly on the high face of a slab.
    let safe = |v: E<'a>| v.abs().lt(k.f(1e-37)).select(k.f(1e-37), v);
    let inv = k.f(1.) / k.xyz(safe(ray.d.x()), safe(ray.d.y()), safe(ray.d.z()));
    // Shadow rays set the distance to -1 when any primitive is hit.
    let pending = |more: E<'a>| {
        if first_hit {
            more.and(end.get().ge(k.f(0.)))
        } else {
            more
        }
    };
    k.repeat(
        || pending(node.get().lt(stop)),
        || {
            let addr = node.get();
            let a = (addr.vec(0) - ray.p) * inv;
            let b = (addr.vec(3) - ray.p) * inv;
            let lo = a.min(b).peak().max(ray.min);
            let hi = (-((-a.max(b)).peak())).min(end.get());
            let next = addr.word(6);
            let count = addr.word(7);
            let pass = lo.le(hi);
            let first = addr + k.u(8);
            node.set(pass.and(count.eq(k.u(0))).select(first, next));
            let i = first.var();
            let limit = pass.select(first + count, first);
            k.repeat(
                || pending(i.get().lt(limit)),
                || {
                    leaf(i.get().word(0));
                    i.add(k.u(1));
                },
            );
        },
    );
}

pub fn gather<'a>((root, radius): (u32, f32), obj: E<'a>, p: E<'a>, n: E<'a>) -> E<'a> {
    use std::f32::consts::PI;
    let k = p.k;
    let flux = k.v(crate::ZERO).var();
    let r2 = k.f(radius * radius);
    // A ray of length zero reduces the slab test to a point-in-box test.
    let ray = Ray {
        p,
        d: k.v(crate::ONE),
        time: k.f(0.),
        min: k.f(0.),
    };
    let id = obj.word(20);
    traverse(k.u(root), ray, k.f(0.).var(), false, |photon| {
        let diff = p - photon.vec(1);
        let d2 = diff.dot(diff);
        k.when(
            id.eq(photon.word(0))
                .and(d2.lt(r2))
                .and(n.dot(photon.vec(4)).gt(k.f(0.))),
            || {
                flux.add(photon.vec(7) * (k.f(1.) - d2 / r2));
            },
        );
    });
    flux.get() * (k.f(2. / (PI * PI)) / r2)
}

pub fn intersect<'a>(root: E<'a>, ray: Ray<'a>, limit: E<'a>, camera: E<'a>) -> Intersection<'a> {
    closest(root, ray, limit, camera, false, false)
}
pub fn occluded<'a>(root: E<'a>, ray: Ray<'a>, limit: E<'a>) -> E<'a> {
    let k = root.k;
    closest(root, ray, limit, k.u(0).eq(k.u(1)), false, true)
        .obj
        .gt(k.u(0))
}
pub fn intersect_object<'a>(obj: E<'a>, ray: Ray<'a>) -> Intersection<'a> {
    let k = obj.k;
    closest(obj, ray, k.f(1e30), k.u(1).eq(k.u(0)), true, false)
}
fn closest<'a>(
    root: E<'a>,
    ray: Ray<'a>,
    limit: E<'a>,
    camera: E<'a>,
    single: bool,
    first: bool,
) -> Intersection<'a> {
    let k = root.k;
    let (t, obj, tri, u, v) = (
        limit.var(),
        k.u(0).var(),
        k.u(0).var(),
        k.f(0.).var(),
        k.f(0.).var(),
    );
    if !single {
        k.ray_query(ray, limit, camera, first, |dist, o, face, x, y| {
            t.set(if first { k.f(-1.) } else { dist });
            obj.set(o);
            tri.set(face);
            u.set(x);
            v.set(y);
        });
    }
    let visit = |o: E<'a>| {
        k.when(camera.not().or(o.word(17).eq(k.u(1))), || {
            let p = transform(o, ray.p - o.vec(12) * ray.time) + o.vec(9);
            let d = transform(o, ray.d);
            let mesh = o.word(16);
            let sphere = || {
                let a = d.dot(d);
                let center = -p.dot(d) / a;
                let near = p + d * center;
                let disc = k.f(1.) - near.dot(near);
                let delta = (disc.max(k.f(0.)) / a).sqrt();
                let dist = (center - delta)
                    .gt(ray.min)
                    .select(center - delta, center + delta);
                k.when(
                    disc.ge(k.f(0.)).and(dist.gt(ray.min)).and(dist.lt(t.get())),
                    || {
                        t.set(if first { k.f(-1.) } else { dist });
                        obj.set(o);
                        tri.set(k.u(0));
                    },
                );
            };
            let triangles = || {
                traverse(mesh, Ray { p, d, ..ray }, t, first, |face| {
                    let (e, f) = (face.vec(3), face.vec(6));
                    let h = d.cross(f);
                    let det = e.dot(h);
                    let s = p - face.vec(0);
                    let x = s.dot(h) / det;
                    let q = s.cross(e);
                    let y = d.dot(q) / det;
                    let dist = f.dot(q) / det;
                    let valid = x
                        .ge(k.f(0.))
                        .and(y.ge(k.f(0.)))
                        .and((x + y).le(k.f(1.)))
                        .and(det.abs().gt(k.f(0.)))
                        .and(dist.gt(ray.min))
                        .and(dist.lt(t.get()));
                    k.when(valid, || {
                        t.set(if first { k.f(-1.) } else { dist });
                        obj.set(o);
                        tri.set(face);
                        u.set(x);
                        v.set(y);
                    });
                });
            };
            if !k.has_spheres {
                triangles();
            } else if !k.has_meshes {
                sphere();
            } else {
                k.branch(mesh.eq(k.u(0)), sphere, triangles);
            }
        });
    };
    if single {
        visit(root);
    } else {
        traverse(root, ray, t, first, visit);
    }
    Intersection {
        t: t.get(),
        obj: obj.get(),
        tri: tri.get(),
        u: u.get(),
        v: v.get(),
    }
}
impl<'a> Intersection<'a> {
    pub fn surface(self, ray: Ray<'a>) -> Hit<'a> {
        let Self { t, obj, tri, u, v } = self;
        let k = t.k;
        let p = ray.p + ray.d * t;
        let local = transform(obj, p - obj.vec(12) * ray.time) + obj.vec(9);
        let sphere = if !k.has_spheres {
            k.u(0).eq(k.u(1))
        } else if !k.has_meshes {
            k.u(0).eq(k.u(0))
        } else {
            tri.eq(k.u(0))
        };
        // Barycentrics keep a planar coordinate exactly constant. Reconstructing
        // it from t alone can randomly cross a checker boundary at zero.
        let local = sphere.select(local, tri.vec(0) + tri.vec(3) * u + tri.vec(6) * v);
        let p = transform(obj + k.u(21), local) + obj.vec(30) + obj.vec(12) * ray.time;
        let interpolate =
            |off| tri.vec(off) * (k.f(1.) - u - v) + tri.vec(off + 3) * u + tri.vec(off + 6) * v;
        let g = sphere.select(local, tri.vec(3).cross(tri.vec(6))).unit();
        let ns = interpolate(9).unit();
        let ns = sphere
            .or(ns.dot(ns).lt(k.f(0.01)))
            .select(g, ns.dot(g).lt(k.f(0.)).select(-ns, ns));
        let w = normal(obj, g);
        let ng = w.unit();
        let front = ng.dot(ray.d).lt(k.f(0.));
        let n = normal(obj, ns).unit();
        let n = front.select(n, -n);
        let n = n.dot(ray.d).lt(k.f(0.)).select(n, front.select(ng, -ng));
        let tangent = sphere.select(local.cross(k.v(Y)), interpolate(27));
        let tangent = transform(obj + k.u(21), tangent);
        let tangent = (tangent - n * tangent.dot(n)).unit();
        let uv = sphere.select(
            k.xyz(
                k.f(0.5) + g.z().atan2(g.x()) * k.f(1. / std::f32::consts::TAU),
                k.f(0.5) + g.y().clamp(-1., 1.).asin() * k.f(1. / std::f32::consts::PI),
                k.f(0.),
            ),
            interpolate(18),
        );
        Hit {
            object: Some(obj),
            p,
            local,
            generated: (local - obj.vec(35)) * obj.vec(38),
            uv,
            n,
            ng,
            tangent,
            front,
            pdf_area: obj.read(19) / w.length().max(k.f(1e-20)),
        }
    }
}
