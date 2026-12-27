//! Shared scalar expressions. Running with f32 evaluates them immediately.
//! Running with GPU expressions emits the equivalent SPIR-V, including selects.
use crate::Vec3;
use std::{
    array::from_fn,
    f32::consts::{PI, TAU},
    ops::{Add, Div, Mul, Neg, Sub},
};

// lookup3's integer avalanche on float bits. Keep wraparound explicit so
// debug builds, release builds and SPIR-V have identical random values.
pub(super) trait Word: Copy {
    fn times(self, b: Self) -> Self;
    fn low31(self) -> Self;
    fn shift13(self) -> Self;
    fn plus(self, b: Self) -> Self;
    fn minus(self, b: Self) -> Self;
    fn xor(self, b: Self) -> Self;
    fn rot(self, n: u32) -> Self;
}
impl Word for u32 {
    fn times(self, b: Self) -> Self {
        self.wrapping_mul(b)
    }
    fn low31(self) -> Self {
        self & 0x7fff_ffff
    }
    fn shift13(self) -> Self {
        self >> 13
    }
    fn plus(self, b: Self) -> Self {
        self.wrapping_add(b)
    }
    fn minus(self, b: Self) -> Self {
        self.wrapping_sub(b)
    }
    fn xor(self, b: Self) -> Self {
        self ^ b
    }
    fn rot(self, n: u32) -> Self {
        self.rotate_left(n)
    }
}
#[cfg(feature = "vulkan")]
impl Word for crate::gpu::ir::E<'_> {
    fn times(self, b: Self) -> Self {
        self * b
    }
    fn low31(self) -> Self {
        self.modulo(self.k.u(1 << 31))
    }
    fn shift13(self) -> Self {
        self.shr(self.k.u(13))
    }
    fn plus(self, b: Self) -> Self {
        self + b
    }
    fn minus(self, b: Self) -> Self {
        self - b
    }
    fn xor(self, b: Self) -> Self {
        self.xor(b)
    }
    fn rot(self, n: u32) -> Self {
        self.rotate_left(n)
    }
}
// Match the lattice tint in Cycles kernel/svm/brick.h (Blender Foundation,
// Apache-2.0). Both backends use unsigned arithmetic modulo 2^32.
fn brick_tint<W: Word>(key: W, num: impl Fn(u32) -> W) -> W {
    let seed = key.plus(num(1013)).low31();
    let x = seed.xor(seed.shift13());
    let polynomial = x.times(x).times(num(60493)).plus(num(19990303));
    polynomial.times(x).plus(num(1376312589)).low31()
}
#[inline(always)]
pub(super) fn avalanche<W: Word>(input: &[W], num: impl Fn(u32) -> W) -> W {
    let init = num(0xdeadbeef + 4 * input.len() as u32 + 13);
    let [mut a, mut b, mut c] = [init; 3];
    for key in input.chunks(3) {
        a = a.plus(key[0]);
        if key.len() > 1 {
            b = b.plus(key[1]);
        }
        if key.len() > 2 {
            c = c.plus(key[2]);
        }
        if input.len() > 3 && key.len() == 3 {
            for n in [4, 6, 8, 16, 19, 4] {
                a = a.minus(c).xor(c.rot(n));
                c = c.plus(b);
                (a, b, c) = (b, c, a);
            }
        }
    }
    for n in [14, 11, 25, 16, 4, 14, 24] {
        c = c.xor(b).minus(b.rot(n));
        (a, b, c) = (b, c, a);
    }
    b
}
pub(super) trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn num(self, n: f32) -> Self;
    #[cfg(any(test, feature = "vulkan"))]
    fn gradient_index(input: &[Self], mask: u32) -> Self;
    fn white(input: &[Self]) -> Self;
    fn brick(row: Self, col: Self) -> Self;
    fn below(self, b: Self, yes: Self, no: Self) -> Self;
    fn equal(self, b: Self, yes: Self, no: Self) -> Self;
    fn abs(self) -> Self;
    fn floor(self) -> Self;
    fn sqrt(self) -> Self;
    fn pow(self, b: Self) -> Self;
    fn unary(self, op: Unary) -> Self;
    fn atan2(self, b: Self) -> Self;
    fn minimum(self, b: Self) -> Self {
        self.below(b, self, b)
    }
    fn maximum(self, b: Self) -> Self {
        self.below(b, b, self)
    }
    fn sat(self) -> Self {
        self.maximum(self.num(0.)).minimum(self.num(1.))
    }
    fn fraction(self) -> Self {
        self - self.floor()
    }
    // GLSL Pow is undefined for negative bases and for 0^x at x <= 0.
    // Evaluate a positive base and handle signs and singular cases explicitly.
    fn safe_power(self, exponent: Self) -> Self {
        let zero = self.num(0.);
        let one = self.num(1.);
        let magnitude = self.equal(zero, one, self.abs()).pow(exponent);
        let odd = (exponent * self.num(0.5)).fraction();
        let signed = exponent.equal(
            exponent.floor(),
            odd.equal(zero, magnitude, -magnitude),
            zero,
        );
        self.equal(
            zero,
            exponent.equal(zero, one, zero),
            self.below(zero, signed, magnitude),
        )
    }
    fn div0(self, b: Self) -> Self {
        let zero = self.num(0.);
        b.equal(zero, zero, self / b.equal(zero, self.num(1.), b))
    }
    fn lerp(self, b: Self, t: Self) -> Self {
        self + (b - self) * t
    }
}
macro_rules! builtins{
    ($($name:ident:$method:ident),*)=>{
        #[derive(Clone,Copy)]
        pub(super) enum Unary{$($name),*}
        impl Scalar for f32{
            fn num(self,n:f32)->Self{n}
            #[cfg(any(test,feature="vulkan"))]
            fn gradient_index(input:&[Self],mask:u32)->Self{
                let mut words=[0;4];
                for (i,&v) in input.iter().enumerate(){words[i]=v as i32 as u32;}
                (avalanche(&words[..input.len()], |v| v)&mask) as f32
            }
            fn brick(row:Self,col:Self)->Self{
                let key=(row as i64 as u32)<<16 | (col as i64 as u32 & 0xffff);
                brick_tint(key,|v| v) as f32 * (1. / 2147483648.)
            }
            fn white(input:&[Self])->Self{
                let mut bits=[0;5];
                for (b,x) in bits.iter_mut().zip(input){*b=x.to_bits();}
                avalanche(&bits[..input.len()],|n|n) as f32 / u32::MAX as f32
            }
            fn below(self,b:Self,yes:Self,no:Self)->Self{if self<b{yes}else{no}}
            fn equal(self,b:Self,yes:Self,no:Self)->Self{if self==b{yes}else{no}}
            fn abs(self)->Self{self.abs()}
            fn floor(self)->Self{self.floor()}
            fn sqrt(self)->Self{self.sqrt()}
            fn pow(self,b:Self)->Self{self.powf(b)}
            fn atan2(self,b:Self)->Self{self.atan2(b)}
            fn unary(self,op:Unary)->Self{match op{$(Unary::$name=>self.$method()),*}}
        }
        #[cfg(feature="vulkan")]
        impl Scalar for crate::gpu::ir::E<'_>{
            fn num(self,n:f32)->Self{self.k.f(n)}
            fn gradient_index(input:&[Self],mask:u32)->Self{
                let k=input[0].k;
                let words=input.iter().map(|&v|{
                    let mag=v.abs().uint();
                    v.lt(k.f(0.)).select(k.u(0)-mag,mag)
                }).collect::<Vec<_>>();
                avalanche(&words,|v| k.u(v)).modulo(k.u(mask+1)).float()
            }
            fn brick(row:Self,col:Self)->Self{
                let k=row.k;
                // Wrap negative indices before converting to unsigned SPIR-V values.
                let low=|v:Self| (v*k.f(1./65536.)).frac()*k.f(65536.);
                let key=low(row).uint()*k.u(65536)+low(col).uint();
                brick_tint(key,|v|k.u(v)).float()*k.f(1./2147483648.)
            }
            fn white(input:&[Self])->Self{
                let k=input[0].k;
                let bits=input.iter().map(|x|x.to_bits()).collect::<Vec<_>>();
                avalanche(&bits,|n|k.u(n)).float()*k.f(1./u32::MAX as f32)
            }
            fn below(self,b:Self,yes:Self,no:Self)->Self{self.lt(b).select(yes,no)}
            fn equal(self,b:Self,yes:Self,no:Self)->Self{self.eq(b).select(yes,no)}
            fn abs(self)->Self{self.abs()}
            fn floor(self)->Self{self.floor()}
            fn sqrt(self)->Self{self.sqrt()}
            fn pow(self,b:Self)->Self{self.pow(b)}
            fn atan2(self,b:Self)->Self{self.atan2(b)}
            fn unary(self,op:Unary)->Self{self.math(match op{$(Unary::$name=>spirv::GlslStd450Op::$name),*})}
        }
    }
}
builtins!(Tan:tan,Asin:asin,Acos:acos,Atan:atan,Log:ln,Trunc:trunc,Exp:exp,Sinh:sinh,Cosh:cosh,Tanh:tanh,Ceil:ceil,Sin:sin,Cos:cos);

#[test]
fn brick_colors_wrap_negative_coordinates() {
    assert_eq!(f32::brick(0., 0.), 0.26325065);
    assert_eq!(f32::brick(1., 2.), 0.29385397);
    assert_eq!(f32::brick(-1., -1.), f32::brick(65535., 65535.));
    assert_eq!(f32::brick(-1., -1.), 0.6202922);
}

macro_rules! operations{
    ($ty:ident,$($name:ident=>$label:literal),*)=>{
        #[derive(Clone,Copy,PartialEq)]
        pub(super) enum $ty{$($name),*}
        impl $ty{
            pub fn parse(name:&str)->Result<Self,String>{
                match name{$($label=>Ok(Self::$name),)*_=>Err(format!("unsupported {} operation '{name}'",stringify!($ty)))}
            }
        }
    }
}
operations!(Extra,Tan=>"tangent",Asin=>"arcsine",Acos=>"arccosine",Atan=>"arctangent",Log=>"logarithm",Round=>"round",
    Mod=>"modulo",Atan2=>"arctan2",Floor=>"floor",Ceil=>"ceil",Frac=>"fraction",Sqrt=>"sqrt",InvSqrt=>"inverse_sqrt",
    Sign=>"sign",Exp=>"exponent",Rad=>"radians",Deg=>"degrees",Sinh=>"sinh",Cosh=>"cosh",Tanh=>"tanh",Trunc=>"truncate",
    Snap=>"snap",Wrap=>"wrap",Compare=>"compare",Mad=>"multiply_add",PingPong=>"pingpong",SmoothMin=>"smooth_min",
    SmoothMax=>"smooth_max",FloorMod=>"floored_modulo",Project=>"project",Reflect=>"reflect",Distance=>"distance",
    Length=>"length",Normalize=>"normalize",Refract=>"refract",FaceForward=>"faceforward");
operations!(Blend,Mix=>"mix",Add=>"add",Multiply=>"multiply",Subtract=>"subtract",Screen=>"screen",Divide=>"divide",
    Difference=>"difference",Darken=>"darken",Lighten=>"lighten",Overlay=>"overlay",Dodge=>"dodge",Burn=>"burn",
    Hue=>"hue",Saturation=>"saturation",Value=>"value",Color=>"color",Soft=>"soft_light",Linear=>"linear_light",Exclusion=>"exclusion");
operations!(Gradient,Linear=>"linear",Quadratic=>"quadratic",Easing=>"easing",Diagonal=>"diagonal",Radial=>"radial",Sphere=>"spherical",QuadSphere=>"quadratic_sphere");

pub(super) enum Function {
    Magic(u32, bool),
    WhiteNoise(usize, bool),
    Wavelength,
    Window(bool),
    Rotation {
        euler: bool,
        invert: bool,
    },
    ColorSpace {
        to_rgb: bool,
        hsl: bool,
    },
    Range(Interpolation),
    Wave {
        rings: bool,
        direction: u32,
        profile: u32,
    },
    Curves(Vec<Vec<(f32, f32)>>),
    Brick {
        offset: f32,
        offset_freq: u32,
        squash: f32,
        squash_freq: u32,
    },
    Extra(Extra),
    Blend(Blend),
    Mix {
        mode: Blend,
        clamp_factor: bool,
        vector_factor: bool,
    },
    Gradient(Gradient),
    Ramp(Vec<(f32, Vec3)>, Interpolation),
    Hsv,
    BrightContrast,
    Blackbody,
    Luminance,
    Facing,
}
#[derive(Clone, Copy)]
pub(super) enum Interpolation {
    Linear,
    Ease,
    Constant,
    Stepped,
    Smoother,
}

fn dot<S: Scalar>(a: [S; 3], b: [S; 3]) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn lum<S: Scalar>(v: [S; 3]) -> S {
    dot(v, [0.2126, 0.7152, 0.0722].map(|x| v[0].num(x)))
}
fn hsv<S: Scalar>([r, g, b]: [S; 3]) -> [S; 3] {
    let f = |v| r.num(v);
    let hi = r.maximum(g).maximum(b);
    let delta = hi - r.minimum(g).minimum(b);
    let h = r.equal(
        hi,
        (g - b).div0(delta),
        g.equal(hi, (b - r).div0(delta) + f(2.), (r - g).div0(delta) + f(4.)),
    );
    [(h / f(6.)).fraction(), delta.div0(hi), hi]
}
fn rgb<S: Scalar>([h, s, v]: [S; 3]) -> [S; 3] {
    let f = |n| h.num(n);
    [0., 2. / 3., 1. / 3.].map(|p| {
        let c = (((h + f(p)).fraction() * f(6.) - f(3.)).abs() - f(1.)).sat();
        v * f(1.).lerp(c, s)
    })
}
fn mix_mode<S: Scalar>(mode: Blend, a: [S; 3], b: [S; 3], t: S) -> [S; 3] {
    use Blend::*;
    let f = |v| t.num(v);
    let one = f(1.);
    if matches!(mode, Hue | Saturation | Value | Color) {
        let [h, s, v] = hsv(a);
        let [u, r, w] = hsv(b);
        let target = match mode {
            Hue => [r.equal(f(0.), h, u), s, v],
            Saturation => [h, r, v],
            Value => [h, s, w],
            _ => [u, r, v],
        };
        let c = rgb(target);
        return from_fn(|i| a[i].lerp(c[i], t));
    }
    from_fn(|i| {
        let (x, y) = (a[i], b[i]);
        let screen = one - (one - x) * (one - y);
        let result = match mode {
            Mix => y,
            Add => x + y,
            Multiply => x * y,
            Subtract => x - y,
            Screen => screen,
            Divide => y.equal(f(0.), x, x.div0(y)),
            Difference => (x - y).abs(),
            Darken => x.minimum(y),
            Lighten => x.maximum(y),
            Overlay => x.below(f(0.5), f(2.) * x * y, one - f(2.) * (one - x) * (one - y)),
            Dodge => return (x / (one - t * y).maximum(f(1e-8))).sat(),
            Burn => return (one - (one - x) / ((one - t) + t * y).maximum(f(1e-8))).sat(),
            Soft => (one - x) * x * y + x * screen,
            Linear => x + f(2.) * y - one,
            Exclusion => (x + y - f(2.) * x * y).maximum(f(0.)),
            _ => unreachable!(),
        };
        x.lerp(result, t)
    })
}
fn extra<S: Scalar>(op: Extra, a: [S; 3], b: [S; 3], c: [S; 3]) -> [S; 3] {
    use Extra::*;
    let f = |n| a[0].num(n);
    let (zero, one) = (f(0.), f(1.));
    match op {
        Length => return [dot(a, a).sqrt(); 3],
        Distance => {
            let d = from_fn(|i| a[i] - b[i]);
            return [dot(d, d).sqrt(); 3];
        }
        Normalize => {
            let len = dot(a, a).sqrt();
            return a.map(|v| v.div0(len));
        }
        Project => {
            let d = dot(a, b).div0(dot(b, b));
            return b.map(|x| x * d);
        }
        Reflect | Refract => {
            let len = dot(b, b).sqrt();
            let n = b.map(|v| v.div0(len));
            let d = dot(a, n);
            if op == Reflect {
                return from_fn(|i| a[i] - f(2.) * d * n[i]);
            }
            let eta = c[0];
            let k = one - eta * eta * (one - d * d);
            return from_fn(|i| {
                k.below(
                    zero,
                    zero,
                    eta * a[i] - (eta * d + k.maximum(zero).sqrt()) * n[i],
                )
            });
        }
        FaceForward => return a.map(|x| dot(b, c).below(zero, x, -x)),
        _ => (),
    }
    from_fn(|i| {
        let (x, y, z) = (a[i], b[i], c[i]);
        match op {
            Tan => x.unary(Unary::Tan),
            Asin => x.maximum(-one).minimum(one).unary(Unary::Asin),
            Acos => x.maximum(-one).minimum(one).unary(Unary::Acos),
            Atan => x.unary(Unary::Atan),
            Log => zero.below(
                x,
                zero.below(
                    y,
                    x.maximum(f(1e-30))
                        .unary(Unary::Log)
                        .div0(y.maximum(f(1e-30)).unary(Unary::Log)),
                    zero,
                ),
                zero,
            ),
            Round => (x + f(0.5)).floor(),
            Atan2 => (x.abs() + y.abs()).equal(zero, zero, x.atan2(y)),
            Mod => y.equal(zero, zero, x - y * x.div0(y).unary(Unary::Trunc)),
            FloorMod => y.equal(zero, zero, x - y * x.div0(y).floor()),
            Floor => x.floor(),
            Ceil => x.unary(Unary::Ceil),
            Frac => x.fraction(),
            Sqrt => x.maximum(zero).sqrt(),
            InvSqrt => one.div0(x.maximum(zero).sqrt()),
            Sign => x.below(zero, -one, zero.below(x, one, zero)),
            Exp => x.minimum(f(88.)).unary(Unary::Exp),
            Rad => x * f(PI / 180.),
            Deg => x * f(180. / PI),
            Sinh => x.maximum(f(-88.)).minimum(f(88.)).unary(Unary::Sinh),
            Cosh => x.maximum(f(-88.)).minimum(f(88.)).unary(Unary::Cosh),
            Tanh => x.unary(Unary::Tanh),
            Trunc => x.unary(Unary::Trunc),
            Snap => x.div0(y).floor() * y,
            Wrap => {
                let range = y - z;
                range.equal(zero, z, x - range * (x - z).div0(range).floor())
            }
            Compare => z.maximum(f(1e-6)).below((x - y).abs(), zero, one),
            Mad => x * y + z,
            PingPong => {
                let p = y.abs();
                (((x + p).div0(p + p)).fraction() * (p + p) - p).abs()
            }
            SmoothMin | SmoothMax => {
                let h = (z - (x - y).abs()).maximum(zero).div0(z.maximum(zero));
                let shift = z * h * h * h / f(6.);
                if op == SmoothMin {
                    x.minimum(y) - shift
                } else {
                    x.maximum(y) + shift
                }
            }
            _ => unreachable!(),
        }
    })
}
impl Function {
    pub fn eval<S: Scalar>(&self, a: [S; 3], b: [S; 3], c: [S; 3]) -> [S; 3] {
        let f = |v| a[0].num(v);
        let (zero, one) = (f(0.), f(1.));
        let ease = |v: S| v * v * (f(3.) - f(2.) * v);
        match self {
            Self::Extra(op) => extra(*op, a, b, c),
            Self::WhiteNoise(n, color) => {
                let mut key = [a[0], a[1], a[2], b[0], zero];
                if *n == 1 {
                    key[0] = b[0];
                }
                let v = S::white(&key[..*n]);
                if !color {
                    return [v; 3];
                }
                key[*n] = one;
                let g = S::white(&key[..=*n]);
                key[*n] = f(2.);
                [v, g, S::white(&key[..=*n])]
            }
            Self::ColorSpace { to_rgb, hsl } => {
                if *to_rgb {
                    let [h, s, l] = a;
                    if *hsl {
                        let v = l + s * l.minimum(one - l);
                        return rgb([h, f(2.) * (v - l).div0(v), v]);
                    }
                    rgb(a)
                } else {
                    let [h, s, v] = hsv(a);
                    if *hsl {
                        let l = v * (one - s * f(0.5));
                        return [h, (v - l).div0(l.minimum(one - l)), l];
                    }
                    [h, s, v]
                }
            }
            Self::Range(mode) => from_fn(|i| {
                let t = a[i].sat();
                match mode {
                    Interpolation::Ease => ease(t),
                    Interpolation::Smoother => t * t * t * (t * (t * f(6.) - f(15.)) + f(10.)),
                    Interpolation::Stepped => (a[i] * (b[i] + one)).floor().div0(b[i]),
                    _ => a[i],
                }
            }),
            Self::Wave {
                rings,
                direction,
                profile,
            } => {
                let mut p = a.map(|x| (x + f(1e-6)) * f(0.999999));
                let i = *direction as usize;
                let t = if *rings {
                    if i < 3 {
                        p[i] = zero;
                    }
                    dot(p, p).sqrt() * f(20.)
                } else if i < 3 {
                    p[i] * f(20.)
                } else {
                    (p[0] + p[1] + p[2]) * f(10.)
                };
                let t = t + lum(b) + lum(c);
                let x = (t / f(TAU)).fraction();
                [match profile {
                    1 => x,
                    2 => one - (x * f(2.) - one).abs(),
                    _ => {
                        // Avoid cancellation near a wave minimum. A divide
                        // node downstream can magnify the lost precision.
                        let s = (t * f(0.5)).unary(Unary::Sin);
                        s * s
                    }
                }; 3]
            }
            Self::Rotation { euler, invert } => {
                let sign = if *invert { -one } else { one };
                if *euler {
                    let mut v = a;
                    for i in if *invert { [2, 1, 0] } else { [0, 1, 2] } {
                        let angle = b[i] * sign;
                        let (s, c) = (angle.unary(Unary::Sin), angle.unary(Unary::Cos));
                        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                        (v[j], v[k]) = (v[j] * c - v[k] * s, v[k] * c + v[j] * s);
                    }
                    v
                } else {
                    let length = dot(b, b).sqrt();
                    let n = b.map(|x| x.div0(length));
                    let angle = lum(c) * sign;
                    let (s, c) = (angle.unary(Unary::Sin), angle.unary(Unary::Cos));
                    let along = dot(a, n) * (one - c);
                    from_fn(|i| {
                        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                        length.equal(
                            zero,
                            a[i],
                            a[i] * c + n[i] * along + (n[j] * a[k] - n[k] * a[j]) * s,
                        )
                    })
                }
            }
            Self::Window(ortho) => {
                let z = if *ortho { one } else { a[2] };
                [a[0].div0(z) * b[0] + c[0], a[1].div0(z) * b[1] + c[1], zero]
            }
            Self::Wavelength => {
                // Smooth analytic approximation of the XYZ matching functions.
                let l = lum(a);
                let peak = |center, left, right| {
                    let q = (l - f(center)) * l.below(f(center), f(left), f(right));
                    (f(-0.5) * q * q).unary(Unary::Exp)
                };
                let x = f(0.362) * peak(442., 0.0624, 0.0374)
                    + f(1.056) * peak(599.8, 0.0264, 0.0323)
                    - f(0.065) * peak(501.1, 0.049, 0.0382);
                let y =
                    f(0.821) * peak(568.8, 0.0213, 0.0247) + f(0.286) * peak(530.9, 0.0613, 0.0322);
                let z =
                    f(1.217) * peak(437., 0.0845, 0.0278) + f(0.681) * peak(459., 0.0385, 0.0725);
                [
                    [3.2406, -1.5372, -0.4986],
                    [-0.9689, 1.8758, 0.0415],
                    [0.0557, -0.204, 1.057],
                ]
                .map(|m| {
                    let v = dot([x, y, z], m.map(f)) * f(0.4);
                    l.below(f(380.), zero, l.below(f(780.), v.maximum(zero), zero))
                })
            }
            Self::Curves(channels) => {
                let curve = |v: S, pts: &[(f32, f32)]| {
                    let mut y = v;
                    for (i, pair) in pts.windows(2).enumerate() {
                        let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
                        let line = f(y0) + (v - f(x0)) * f((y1 - y0) / (x1 - x0).max(1e-8));
                        y = if i == 0 {
                            line
                        } else {
                            v.below(f(x0), y, line)
                        };
                    }
                    y
                };
                from_fn(|j| {
                    let v = if channels.len() == 4 {
                        curve(a[j], &channels[3])
                    } else {
                        a[j]
                    };
                    let mapped = curve(v, &channels[j % channels.len()]);
                    a[j].lerp(mapped, lum(b))
                })
            }
            Self::Magic(depth, fac) => {
                let [x, y, z] = a.map(|v| v * lum(b));
                let mut v = [
                    (x + y + z).unary(Unary::Sin),
                    (x - y + z).unary(Unary::Cos),
                    (-x - y + z).unary(Unary::Cos),
                ];
                let distortion = lum(c);
                for j in 0..*depth {
                    let [x, y, z] = v.map(|q| q * distortion);
                    let w = match j % 6 {
                        0 => (x - y + z).unary(Unary::Sin),
                        1 => (x - y - z).unary(Unary::Sin),
                        2 => (-x - y - z).unary(Unary::Cos),
                        3 => (-x + y - z).unary(Unary::Sin),
                        4 => (-x + y + z).unary(Unary::Cos),
                        _ => (x + y - z).unary(Unary::Cos),
                    };
                    v[[1, 0, 2][j as usize % 3]] = w;
                }
                let result = v.map(|v| f(0.5) - v * f(0.5));
                if *fac { [lum(result); 3] } else { result }
            }
            Self::Brick {
                offset,
                offset_freq,
                squash,
                squash_freq,
            } => {
                let [scale, width, height] = b;
                let [mortar, smooth, bias] = c;
                let h = height.maximum(f(1e-6));
                let y = a[1] * scale;
                let row = (y / h).floor();
                let periodic = |freq: u32, yes: S, no: S| {
                    if *offset_freq == 0 || *squash_freq == 0 {
                        no
                    } else {
                        (row / f(freq as f32)).fraction().equal(zero, yes, no)
                    }
                };
                let w = (width * periodic(*squash_freq, f(*squash), one)).maximum(f(1e-6));
                let x = a[0] * scale + periodic(*offset_freq, w * f(*offset), zero);
                let col = (x / w).floor();
                let u = x - w * col;
                let v = y - h * row;
                let dist = u.minimum(w - u).minimum(v.minimum(h - v));
                let fade = (mortar - dist).div0(mortar * smooth);
                let mask = dist.below(mortar, smooth.equal(zero, one, ease(fade.sat())), zero);
                [(S::brick(row, col) + bias).sat(), mask, zero]
            }
            Self::Blend(mode) => mix_mode(*mode, a, b, lum(c).sat()),
            Self::Mix {
                mode,
                clamp_factor,
                vector_factor,
            } => {
                let factor = |t: S| if *clamp_factor { t.sat() } else { t };
                if *vector_factor {
                    from_fn(|i| a[i].lerp(b[i], factor(c[i])))
                } else {
                    mix_mode(*mode, a, b, factor(lum(c)))
                }
            }
            Self::Luminance => [lum(a); 3],
            Self::Hsv => {
                let [h, s, v] = hsv(a);
                let result = rgb([h + b[0] - f(0.5), (s * b[1]).sat(), v * b[2]]);
                from_fn(|i| a[i].lerp(result[i], lum(c).sat()))
            }
            Self::BrightContrast => {
                a.map(|x| ((one + b[0]) * x + c[0] - b[0] * f(0.5)).maximum(zero))
            }
            Self::Facing => {
                let blend = lum(b).maximum(f(0.00001)).minimum(f(0.99999));
                let exponent = blend.below(f(0.5), blend * f(2.), one / (f(2.) * (one - blend)));
                [one - a[0].abs().sat().pow(exponent); 3]
            }
            Self::Gradient(kind) => {
                let x = a[0];
                let y = a[1];
                let t = match kind {
                    Gradient::Linear => x,
                    Gradient::Quadratic => x.maximum(zero) * x.maximum(zero),
                    Gradient::Easing => ease(x.sat()),
                    Gradient::Diagonal => (x + y) * f(0.5),
                    Gradient::Radial => {
                        (x.abs() + y.abs()).equal(zero, f(0.5), y.atan2(x) / f(TAU) + f(0.5))
                    }
                    Gradient::Sphere | Gradient::QuadSphere => {
                        let d = (one - dot(a, a).sqrt()).maximum(zero);
                        if matches!(kind, Gradient::Sphere) {
                            d
                        } else {
                            d * d
                        }
                    }
                };
                [t.sat(); 3]
            }
            Self::Ramp(stops, mode) => {
                let t = lum(a);
                let color = |v: Vec3| [f(v.0), f(v.1), f(v.2)];
                let mut out = color(stops[0].1);
                for pair in stops.windows(2) {
                    let ((x, _), (y, b)) = (pair[0], pair[1]);
                    let v = ((t - f(x)) / f((y - x).max(1e-8))).sat();
                    let p = match mode {
                        Interpolation::Linear => v,
                        Interpolation::Ease => ease(v),
                        Interpolation::Constant => t.below(f(y), zero, one),
                        _ => v,
                    };
                    let target = color(b);
                    out = from_fn(|j| out[j].lerp(target[j], p));
                }
                out
            }
            Self::Blackbody => {
                // Sample Planck radiance at three wavelengths and white-balance
                // to 6500 K. Normalize luminance so temperature controls tint.
                let t = lum(a).maximum(f(800.)).minimum(f(12000.));
                let rgb = [610., 550., 460.].map(|nm| {
                    let k = 1.438777e7_f32 / nm;
                    f((k / 6500.).exp_m1()) / ((f(k) / t).unary(Unary::Exp) - one)
                });
                let y = lum(rgb);
                rgb.map(|v| v.div0(y))
            }
        }
    }
}
