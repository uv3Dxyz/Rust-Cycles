use super::{ir::*, trace::Ray};
use crate::{Camera, Projection, Settings, Y, Z, ZERO};
use std::f32::consts::{PI, TAU};
fn scramble(x: E) -> E {
    let k = x.k;
    let x = x.xor(x.shr(k.u(16))) * k.u(0x7feb352d);
    let x = x.xor(x.shr(k.u(15))) * k.u(0x846ca68b);
    x.xor(x.shr(k.u(16)))
}
fn uniform(x: E) -> E {
    x.shr(x.k.u(8)).float() * x.k.f(1. / 16777216.)
}

pub fn polar<'a>(cos: E<'a>, phi: E<'a>) -> E<'a> {
    let k = cos.k;
    let r = (k.f(1.) - cos.sq()).max(k.f(0.)).sqrt();
    k.xyz(r * phi.cos(), r * phi.sin(), cos)
}
pub fn frame(n: E) -> (E, E) {
    let k = n.k;
    let x = n
        .z()
        .abs()
        .lt(k.f(0.95))
        .select(k.v(Z), k.v(Y))
        .cross(n)
        .unit();
    (x, n.cross(x))
}
pub fn rotate<'a>(v: E<'a>, n: E<'a>) -> E<'a> {
    let (x, y) = frame(n);
    x * v.x() + y * v.y() + n * v.z()
}
pub struct Rng<'a> {
    state: Var<'a>,
    key: E<'a>,
    index: E<'a>,
}
impl<'a> Rng<'a> {
    pub fn new(seed: u32, pixel: E<'a>, sample: E<'a>) -> Self {
        let k = pixel.k;
        let key = scramble(pixel.xor(scramble(k.u(seed))));
        let state = scramble(key.xor(sample * k.u(0x9e3779b9))).var();
        Self {
            state,
            key,
            index: sample,
        }
    }
    pub fn camera(
        camera: &Camera,
        settings: &Settings,
        pixel: E<'a>,
        sample: E<'a>,
    ) -> (Self, Ray<'a>, E<'a>) {
        let k = pixel.k;
        let key = scramble(pixel.xor(scramble(k.param(3))));
        let rng = Self {
            key,
            index: sample,
            state: scramble(key.xor(sample * k.u(0x9e3779b9))).var(),
        };
        let folded = |x: E<'a>| x.xor((k.u(0) - x.shr(k.u(31))).shr(k.u(4)));
        let jx = uniform(folded(sample.reverse()).xor(key));
        let mut y = sample;
        for (shift, mask) in crate::sampling::SOBOL_STAGES {
            y = y.xor(y.shr(k.u(shift)).bitand(k.u(mask)));
        }
        let jy = uniform(folded(y.reverse()).xor(scramble(key.xor(k.u(931)))));
        let (w, h) = (settings.width, settings.height);
        let x = (pixel.modulo(k.u(w)).float() + jx) / k.f(w as f32);
        let y = ((pixel / k.u(w)).float() + jy) / k.f(h as f32);
        let px = ((x + k.f(camera.shift_x)) * k.f(2.) - k.f(1.)) * k.f(w as f32 / w.min(h) as f32);
        let py = (k.f(1.) - (y - k.f(camera.shift_y)) * k.f(2.)) * k.f(h as f32 / w.min(h) as f32);
        let time = rng.next();
        let mut o = k.v(ZERO);
        let mut valid = k.u(1).eq(k.u(1));
        let mut d = match camera.projection {
            Projection::Perspective => {
                let t = k.f((camera.fov * 0.5).tan());
                k.xyz(px * t, py * t, k.f(1.))
            }
            Projection::Orthographic => {
                o = k.xyz(px, py, k.f(0.)) * k.f(camera.ortho_scale * 0.5);
                k.v(Z)
            }
            Projection::Equirectangular => {
                let a = (x - k.f(0.5)) * k.f(TAU);
                let b = (k.f(0.5) - y) * k.f(PI);
                k.xyz(a.sin() * b.cos(), b.sin(), a.cos() * b.cos())
            }
            Projection::Fisheye => {
                let r = (px.sq() + py.sq()).sqrt();
                valid = r.le(k.f(1.));
                polar((r * k.f(camera.fov * 0.5)).cos(), py.atan2(px))
            }
        };
        if camera.aperture > 0.
            && matches!(
                camera.projection,
                Projection::Perspective | Projection::Orthographic
            )
        {
            let (a, b) = rng.disk();
            let offset = k.xyz(a, b, k.f(0.)) * k.f(camera.aperture);
            o = o + offset;
            d = d * k.f(camera.focus_distance) - offset;
        }
        let m = camera.transform;
        let vec = |v: E<'a>| k.v(m.x) * v.x() + k.v(m.y) * v.y() + k.v(m.z) * v.z();
        (
            rng,
            Ray {
                p: vec(o) + k.v(m.t) + k.v(camera.motion) * time,
                d: vec(d).unit(),
                time,
                min: k.f(camera.near),
            },
            valid,
        )
    }
    pub fn direct(&self, base: u32, depth: E<'a>, dim: usize) -> E<'a> {
        let k = depth.k;
        let n = k.u(crate::sampling::DIRECT.len() as u32);
        let row = k.u(base) + self.index.modulo(n) * k.u(crate::sampling::SHIFTS.len() as u32);
        let shift = scramble(self.key.xor(k.u(crate::sampling::SHIFTS[dim])));
        let value = uniform(row.word(dim as u32).xor(shift));
        depth
            .eq(k.u(0))
            .and(self.index.lt(n))
            .select(value, self.next())
    }
    pub fn next(&self) -> E<'a> {
        let state = self.state.get();
        let k = state.k;
        let state = state * k.u(747796405) + k.u(2891336453);
        self.state.set(state);
        let x = state.shr(state.shr(k.u(28)) + k.u(4)).xor(state) * k.u(277803737);
        uniform(x.shr(k.u(22)).xor(x))
    }
    pub fn disk(&self) -> (E<'a>, E<'a>) {
        let r = self.next().sqrt();
        let phi = self.next() * r.k.f(TAU);
        (r * phi.cos(), r * phi.sin())
    }
}
