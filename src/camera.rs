use crate::{math::*, sampling::*};
use std::f32::consts::{PI, TAU};
#[derive(Clone, Copy, Debug, Default)]
pub enum Projection {
    #[default]
    Perspective,
    Orthographic,
    Equirectangular,
    Fisheye,
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub transform: Transform,
    pub projection: Projection,
    /// Field of view across the shorter image dimension, in radians.
    pub fov: f32,
    pub ortho_scale: f32,
    pub aperture: f32,
    pub focus_distance: f32,
    pub near: f32,
    pub far: f32,
    pub shift_x: f32,
    pub shift_y: f32,
    pub motion: Vec3,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            transform: Transform::default(),
            projection: Projection::Perspective,
            fov: PI / 4.,
            ortho_scale: 2.,
            aperture: 0.,
            focus_distance: 10.,
            near: 1e-4,
            far: f32::INFINITY,
            shift_x: 0.,
            shift_y: 0.,
            motion: ZERO,
        }
    }
}
impl Camera {
    pub(crate) fn validate(&self) -> Result<(), String> {
        self.transform.inverse()?;
        if !self.motion.finite()
            || ![
                self.fov,
                self.ortho_scale,
                self.aperture,
                self.focus_distance,
                self.near,
                self.shift_x,
                self.shift_y,
            ]
            .into_iter()
            .all(f32::is_finite)
            || self.far.is_nan()
            || self.near < 0.
            || self.far <= self.near
            || self.aperture < 0.
            || self.focus_distance <= 0.
            || self.fov <= 0.
            || (matches!(self.projection, Projection::Orthographic) && self.ortho_scale <= 0.)
            || (matches!(self.projection, Projection::Perspective) && self.fov >= PI)
        {
            return Err("invalid camera parameters (fov is in radians)".into());
        }
        Ok(())
    }
    pub fn look_at(&mut self, eye: Vec3, target: Vec3, up: Vec3) -> Result<(), String> {
        let z = (target - eye).unit();
        let x = up.cross(z).unit();
        if x == ZERO || !x.finite() || !z.finite() || !eye.finite() {
            return Err("invalid camera target or up vector".into());
        }
        self.transform = Transform {
            x,
            y: z.cross(x),
            z,
            t: eye,
        };
        self.focus_distance = (target - eye).length();
        Ok(())
    }
    pub(crate) fn rays(
        &self,
        w: u32,
        h: u32,
    ) -> impl Fn(u32, u32, &mut Sampler) -> Option<Ray> + '_ {
        let focal = if matches!(self.projection, Projection::Perspective) {
            (self.fov * 0.5).tan()
        } else {
            0.
        };
        let k = w.min(h) as f32;
        move |x, y, s| {
            let time = s.uniform();
            let u = (x as f32 + s.jitter.0) / w as f32;
            let v = (y as f32 + s.jitter.1) / h as f32;
            let px = (2. * (u + self.shift_x) - 1.) * w as f32 / k;
            let py = (1. - 2. * (v - self.shift_y)) * h as f32 / k;
            let mut o = ZERO;
            let mut d = match self.projection {
                Projection::Perspective => Vec3(px * focal, py * focal, 1.),
                Projection::Orthographic => {
                    o = Vec3(px, py, 0.) * (self.ortho_scale * 0.5);
                    Z
                }
                Projection::Equirectangular => {
                    let (s, c) = ((u - 0.5) * TAU).sin_cos();
                    let (a, b) = ((0.5 - v) * PI).sin_cos();
                    Vec3(s * b, a, c * b)
                }
                Projection::Fisheye => {
                    let r = px.hypot(py);
                    if r > 1. {
                        return None;
                    }
                    polar(r.mul_add(self.fov * 0.5, 0.).cos(), py.atan2(px))
                }
            };
            if self.aperture > 0.
                && matches!(
                    self.projection,
                    Projection::Perspective | Projection::Orthographic
                )
            {
                let (a, b) = s.disk();
                let offset = Vec3(a, b, 0.) * self.aperture;
                o += offset;
                d = d * self.focus_distance - offset;
            }
            Some(Ray {
                o: self.transform.point(o) + self.motion * time,
                d: self.transform.vector(d).unit(),
                time,
                min: self.near,
            })
        }
    }
}
