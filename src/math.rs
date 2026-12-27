use std::ops::{Add, AddAssign, Div, Index, Mul, MulAssign, Neg, Sub};

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Vec3(pub f32, pub f32, pub f32);
pub const ZERO: Vec3 = Vec3::splat(0.);
pub const ONE: Vec3 = Vec3::splat(1.);
pub const X: Vec3 = Vec3(1., 0., 0.);
pub const Y: Vec3 = Vec3(0., 1., 0.);
pub const Z: Vec3 = Vec3(0., 0., 1.);

impl Vec3 {
    pub const fn splat(v: f32) -> Self {
        Self(v, v, v)
    }
    pub fn map(self, f: impl Fn(f32) -> f32) -> Self {
        Self(f(self.0), f(self.1), f(self.2))
    }
    pub fn dot(self, b: Self) -> f32 {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }
    pub fn cross(self, b: Self) -> Self {
        Self(
            self.1 * b.2 - self.2 * b.1,
            self.2 * b.0 - self.0 * b.2,
            self.0 * b.1 - self.1 * b.0,
        )
    }
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn unit(self) -> Self {
        let d = self.length();
        if d > 0. && d.is_finite() {
            self / d
        } else {
            ZERO
        }
    }
    pub fn min(self, b: Self) -> Self {
        Self(self.0.min(b.0), self.1.min(b.1), self.2.min(b.2))
    }
    pub fn max(self, b: Self) -> Self {
        Self(self.0.max(b.0), self.1.max(b.1), self.2.max(b.2))
    }
    pub fn peak(self) -> f32 {
        self.0.max(self.1).max(self.2)
    }
    pub fn luminance(self) -> f32 {
        self.dot(Self(0.2126, 0.7152, 0.0722))
    }
    pub fn mix(self, b: Self, t: f32) -> Self {
        self * (1. - t) + b * t
    }
    pub fn finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite() && self.2.is_finite()
    }
    pub fn tangent(self) -> Self {
        (if self.2.abs() < 0.95 { Z } else { Y }).cross(self).unit()
    }
    pub fn local_to_world(self, n: Self) -> Self {
        let x = n.tangent();
        x * self.0 + n.cross(x) * self.1 + n * self.2
    }
}
impl Index<usize> for Vec3 {
    type Output = f32;
    fn index(&self, i: usize) -> &f32 {
        match i {
            0 => &self.0,
            1 => &self.1,
            2 => &self.2,
            _ => panic!("invalid axis"),
        }
    }
}
impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0, -self.1, -self.2)
    }
}
impl Add for Vec3 {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1, self.2 - b.2)
    }
}
impl Mul for Vec3 {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0, self.1 * b.1, self.2 * b.2)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, b: f32) -> Self {
        Self(self.0 * b, self.1 * b, self.2 * b)
    }
}
impl Div<f32> for Vec3 {
    type Output = Self;
    fn div(self, b: f32) -> Self {
        self * (1. / b)
    }
}
impl MulAssign for Vec3 {
    fn mul_assign(&mut self, b: Self) {
        *self = *self * b;
    }
}
impl AddAssign for Vec3 {
    fn add_assign(&mut self, b: Self) {
        *self = *self + b;
    }
}

/// Column-major affine transform. Products apply the right operand first.
#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub x: Vec3,
    pub y: Vec3,
    pub z: Vec3,
    pub t: Vec3,
}
impl Default for Transform {
    fn default() -> Self {
        Self {
            x: X,
            y: Y,
            z: Z,
            t: ZERO,
        }
    }
}
impl Transform {
    pub fn translation(t: Vec3) -> Self {
        Self {
            t,
            ..Self::default()
        }
    }
    pub fn scale(s: Vec3) -> Self {
        Self {
            x: X * s.0,
            y: Y * s.1,
            z: Z * s.2,
            t: ZERO,
        }
    }
    pub fn rotation(axis: Vec3, radians: f32) -> Self {
        let a = axis.unit();
        let (s, c) = radians.sin_cos();
        let rotate = |v: Vec3| v * c + a.cross(v) * s + a * (a.dot(v) * (1. - c));
        Self {
            x: rotate(X),
            y: rotate(Y),
            z: rotate(Z),
            t: ZERO,
        }
    }
    pub fn vector(self, p: Vec3) -> Vec3 {
        self.x * p.0 + self.y * p.1 + self.z * p.2
    }
    pub fn transpose_vector(self, p: Vec3) -> Vec3 {
        Vec3(self.x.dot(p), self.y.dot(p), self.z.dot(p))
    }
    pub fn point(self, p: Vec3) -> Vec3 {
        self.t + self.vector(p)
    }
    pub fn determinant(self) -> f32 {
        self.x.dot(self.y.cross(self.z))
    }
    pub fn inverse(self) -> Result<Self, String> {
        let d = self.determinant();
        if !d.is_finite() || d.abs() < 1e-20 {
            return Err("singular transform".into());
        }
        let a = self.y.cross(self.z) / d;
        let b = self.z.cross(self.x) / d;
        let c = self.x.cross(self.y) / d;
        let mut m = Self {
            x: Vec3(a.0, b.0, c.0),
            y: Vec3(a.1, b.1, c.1),
            z: Vec3(a.2, b.2, c.2),
            t: ZERO,
        };
        m.t = m.vector(-self.t);
        if !m.t.finite() || !m.x.finite() || !m.y.finite() || !m.z.finite() {
            return Err("non-finite inverse transform".into());
        }
        Ok(m)
    }
}
impl Mul for Transform {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self {
            x: self.vector(b.x),
            y: self.vector(b.y),
            z: self.vector(b.z),
            t: self.point(b.t),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ray {
    pub o: Vec3,
    pub d: Vec3,
    pub time: f32,
    pub min: f32,
}
impl Ray {
    pub fn at(self, t: f32) -> Vec3 {
        self.o + self.d * t
    }
    pub fn spawn(p: Vec3, n: Vec3, d: Vec3, time: f32) -> Self {
        let scale = 2e-5 + 2e-6 * p.map(f32::abs).peak();
        let sign = if n.dot(d) < 0. { -1. } else { 1. };
        Self {
            o: p + n * (sign * scale),
            d,
            time,
            min: 0.,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn affine_normals_and_inverse() {
        let m = Transform::translation(Y)
            * Transform::rotation(X + Y, 1.3)
            * Transform::scale(Vec3(2., -3., 0.4));
        let inv = m.inverse().unwrap();
        assert!((inv.point(m.point(ONE)) - ONE).length() < 1e-5);
        assert!(inv.transpose_vector(X - Y).dot(m.vector(X + Y)).abs() < 1e-5);
        assert!(Transform::scale(X).inverse().is_err());
    }
}
