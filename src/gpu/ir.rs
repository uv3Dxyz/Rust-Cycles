//! Small SPIR-V 1.3 compute emitter. Rust operators build instructions, and
//! local variables are placed in the function prologue as required by SPIR-V.
use crate::Vec3;
use spirv::{Decoration as Decor, GlslStd450Op as Math, Op, StorageClass as Storage};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ops::{Add, Div, Mul, Neg, Sub},
};

const VOID: u32 = 1;
const BOOL: u32 = 2;
const UINT: u32 = 3;
const FLOAT: u32 = 4;
const VEC: u32 = 5;
const BOOL3: u32 = 6;
const UINT3: u32 = 7;
const FUNCTIONS: u32 = 10; // type + FUNCTIONS gives its function pointer type
const GLSL: u32 = 16;
const MAIN: u32 = 17;
const THREAD: u32 = 18;
const SCENE: u32 = 19;
const OUTPUT: u32 = 20;
const PUSH: u32 = 21;
const DATA_PTR: u32 = 22;
const PUSH_PTR: u32 = 23;
const ACCEL: u32 = 32;
const ACCEL_PTR: u32 = 33;
const ACCEL_VAR: u32 = 34;
const QUERY: u32 = 35;
const QUERY_PTR: u32 = 36;
const VEC2: u32 = 37;

fn emit(buf: &mut Vec<u32>, op: Op, words: &[u32]) {
    buf.push(((words.len() as u32 + 1) << 16) | op as u32);
    buf.extend(words);
}
#[derive(Default)]
pub struct Kernel {
    pub ray_table: Option<u32>,
    pub has_spheres: bool,
    pub has_meshes: bool,
    next: Cell<u32>,
    constants: RefCell<HashMap<(u32, u32), u32>>,
    globals: RefCell<Vec<u32>>,
    vars: RefCell<Vec<u32>>,
    code: RefCell<Vec<u32>>,
}
#[derive(Clone, Copy)]
pub struct E<'a> {
    pub k: &'a Kernel,
    ty: u32,
    id: u32,
}
#[derive(Clone, Copy)]
pub struct Var<'a>(E<'a>);

impl Kernel {
    pub fn for_scene(scene: &crate::Scene, ray_table: Option<u32>) -> Self {
        Self {
            ray_table,
            has_spheres: scene.objects.iter().any(|o| o.geometry.mesh.is_none()),
            has_meshes: scene.objects.iter().any(|o| o.geometry.mesh.is_some()),
            ..Self::new()
        }
    }
    pub fn new() -> Self {
        Self {
            next: Cell::new(40),
            ..Self::default()
        }
    }
    fn fresh(&self) -> u32 {
        let id = self.next.get();
        self.next.set(id + 1);
        id
    }
    fn op(&self, op: Op, args: &[u32]) {
        emit(&mut self.code.borrow_mut(), op, args);
    }
    fn expr(&self, op: Op, ty: u32, args: &[u32]) -> E<'_> {
        let id = self.fresh();
        self.op(op, &[&[ty, id][..], args].concat());
        E { k: self, ty, id }
    }
    fn constant(&self, ty: u32, bits: u32) -> E<'_> {
        let id = *self
            .constants
            .borrow_mut()
            .entry((ty, bits))
            .or_insert_with(|| {
                let id = self.fresh();
                emit(
                    &mut self.globals.borrow_mut(),
                    Op::Constant,
                    &[ty, id, bits],
                );
                id
            });
        E { k: self, ty, id }
    }
    pub fn u(&self, v: u32) -> E<'_> {
        self.constant(UINT, v)
    }
    pub fn f(&self, v: f32) -> E<'_> {
        self.constant(FLOAT, v.to_bits())
    }
    pub fn v(&self, v: Vec3) -> E<'_> {
        self.xyz(self.f(v.0), self.f(v.1), self.f(v.2))
    }
    pub fn xyz(&self, x: E, y: E, z: E) -> E<'_> {
        self.expr(Op::CompositeConstruct, VEC, &[x.id, y.id, z.id])
    }
    pub fn index(&self) -> E<'_> {
        let id = self.expr(Op::Load, UINT3, &[THREAD]);
        self.expr(Op::CompositeExtract, UINT, &[id.id, 0])
    }
    pub fn param(&self, n: u32) -> E<'_> {
        let p = self.expr(Op::AccessChain, PUSH_PTR, &[PUSH, self.u(n).id]);
        self.expr(Op::Load, UINT, &[p.id])
    }
    pub fn when(&self, test: E, then: impl FnOnce()) {
        self.branch(test, then, || {})
    }
    pub fn branch(&self, test: E, then: impl FnOnce(), otherwise: impl FnOnce()) {
        assert_eq!(test.ty, BOOL);
        let (a, b, done) = (self.fresh(), self.fresh(), self.fresh());
        self.op(Op::SelectionMerge, &[done, 0]);
        self.op(Op::BranchConditional, &[test.id, a, b]);
        self.op(Op::Label, &[a]);
        then();
        self.op(Op::Branch, &[done]);
        self.op(Op::Label, &[b]);
        otherwise();
        self.op(Op::Branch, &[done]);
        self.op(Op::Label, &[done]);
    }
    pub fn repeat<'a>(&'a self, test: impl FnOnce() -> E<'a>, body: impl FnOnce()) {
        self.loop_with_control(test, body, 0)
    }
    pub fn compact_loop<'a>(&'a self, test: impl FnOnce() -> E<'a>, body: impl FnOnce()) {
        self.loop_with_control(test, body, spirv::LoopControl::DONT_UNROLL.bits())
    }
    fn loop_with_control<'a>(
        &'a self,
        test: impl FnOnce() -> E<'a>,
        body: impl FnOnce(),
        control: u32,
    ) {
        let (top, start, next, end) = (self.fresh(), self.fresh(), self.fresh(), self.fresh());
        self.op(Op::Branch, &[top]);
        self.op(Op::Label, &[top]);
        let cond = test();
        assert_eq!(cond.ty, BOOL);
        self.op(Op::LoopMerge, &[end, next, control]);
        self.op(Op::BranchConditional, &[cond.id, start, end]);
        self.op(Op::Label, &[start]);
        body();
        self.op(Op::Branch, &[next]);
        self.op(Op::Label, &[next]);
        self.op(Op::Branch, &[top]);
        self.op(Op::Label, &[end]);
    }
    pub fn ray_query<'a>(
        &'a self,
        ray: super::trace::Ray<'a>,
        limit: E<'a>,
        primary: E<'a>,
        first: bool,
        on_hit: impl FnOnce(E<'a>, E<'a>, E<'a>, E<'a>, E<'a>),
    ) {
        let Some(table) = self.ray_table else {
            return;
        };
        let query = self.fresh();
        emit(
            &mut self.vars.borrow_mut(),
            Op::Variable,
            &[QUERY_PTR, query, Storage::Function as u32],
        );
        let tree = self.expr(Op::Load, ACCEL, &[ACCEL_VAR]);
        let mask = primary.select(self.u(1), self.u(3));
        let mut flags = spirv::RayFlags::OPAQUE_KHR;
        if first {
            flags |= spirv::RayFlags::TERMINATE_ON_FIRST_HIT_KHR;
        }
        self.op(
            Op::RayQueryInitializeKHR,
            &[
                query,
                tree.id,
                self.u(flags.bits()).id,
                mask.id,
                ray.p.id,
                ray.min.id,
                ray.d.id,
                limit.max(ray.min).id,
            ],
        );
        self.repeat(|| self.expr(Op::RayQueryProceedKHR, BOOL, &[query]), || {});
        let committed = [query, self.u(1).id];
        let hit = self.expr(Op::RayQueryGetIntersectionTypeKHR, UINT, &committed);
        self.when(hit.eq(self.u(1)), || {
            let instance = self.expr(
                Op::RayQueryGetIntersectionInstanceCustomIndexKHR,
                UINT,
                &committed,
            );
            let primitive = self.expr(
                Op::RayQueryGetIntersectionPrimitiveIndexKHR,
                UINT,
                &committed,
            );
            let t = self.expr(Op::RayQueryGetIntersectionTKHR, FLOAT, &committed);
            let bary = self.expr(Op::RayQueryGetIntersectionBarycentricsKHR, VEC2, &committed);
            let addr = self.u(table) + instance * self.u(2);
            on_hit(
                t,
                addr.word(0),
                addr.word(1) + primitive * self.u(super::pack::TRIANGLE_WORDS),
                self.expr(Op::CompositeExtract, FLOAT, &[bary.id, 0]),
                self.expr(Op::CompositeExtract, FLOAT, &[bary.id, 1]),
            );
        });
    }
    pub fn finish(self) -> Vec<u32> {
        let mut words = vec![0x07230203, 0x00010300, 0, self.next.get(), 0];
        let mut write = |op, args: &[u32]| emit(&mut words, op, args);
        write(Op::Capability, &[spirv::Capability::Shader as u32]);
        if self.ray_table.is_some() {
            write(Op::Capability, &[spirv::Capability::RayQueryKHR as u32]);
            let name = b"SPV_KHR_ray_query\0\0\0";
            write(
                Op::Extension,
                &name
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .collect::<Vec<_>>(),
            );
        }
        write(
            Op::ExtInstImport,
            &[GLSL, 0x4c534c47, 0x6474732e, 0x3035342e, 0],
        );
        write(Op::MemoryModel, &[0, 1]);
        write(
            Op::EntryPoint,
            &[
                spirv::ExecutionModel::GLCompute as u32,
                MAIN,
                0x6e69616d,
                0,
                THREAD,
            ],
        );
        write(
            Op::ExecutionMode,
            &[MAIN, spirv::ExecutionMode::LocalSize as u32, 64, 1, 1],
        );
        write(
            Op::Decorate,
            &[
                THREAD,
                Decor::BuiltIn as u32,
                spirv::BuiltIn::GlobalInvocationId as u32,
            ],
        );
        let (array, block, pointer, params, params_ptr, input_ptr, signature, entry) =
            (24, 25, 26, 27, 28, 29, 30, 31);
        write(Op::Decorate, &[array, Decor::ArrayStride as u32, 4]);
        for (structure, count) in [(block, 1), (params, 5)] {
            write(Op::Decorate, &[structure, Decor::Block as u32]);
            for i in 0..count {
                write(
                    Op::MemberDecorate,
                    &[structure, i, Decor::Offset as u32, i * 4],
                );
            }
        }
        for (buffer, binding) in [(SCENE, 0), (OUTPUT, 1)] {
            write(Op::Decorate, &[buffer, Decor::DescriptorSet as u32, 0]);
            write(Op::Decorate, &[buffer, Decor::Binding as u32, binding]);
        }
        write(Op::Decorate, &[SCENE, Decor::NonWritable as u32]);
        if self.ray_table.is_some() {
            write(Op::Decorate, &[ACCEL_VAR, Decor::DescriptorSet as u32, 0]);
            write(Op::Decorate, &[ACCEL_VAR, Decor::Binding as u32, 2]);
        }
        write(Op::TypeVoid, &[VOID]);
        write(Op::TypeBool, &[BOOL]);
        write(Op::TypeInt, &[UINT, 32, 0]);
        write(Op::TypeFloat, &[FLOAT, 32]);
        for (ty, scalar) in [(VEC, FLOAT), (BOOL3, BOOL), (UINT3, UINT)] {
            write(Op::TypeVector, &[ty, scalar, 3]);
        }
        for ty in [UINT, BOOL, FLOAT, VEC] {
            write(
                Op::TypePointer,
                &[FUNCTIONS + ty, Storage::Function as u32, ty],
            );
        }
        write(Op::TypeRuntimeArray, &[array, UINT]);
        write(Op::TypeStruct, &[block, array]);
        write(Op::TypeStruct, &[params, UINT, UINT, UINT, UINT, UINT]);
        for (ptr, storage, ty) in [
            (pointer, Storage::StorageBuffer, block),
            (DATA_PTR, Storage::StorageBuffer, UINT),
            (params_ptr, Storage::PushConstant, params),
            (PUSH_PTR, Storage::PushConstant, UINT),
            (input_ptr, Storage::Input, UINT3),
        ] {
            write(Op::TypePointer, &[ptr, storage as u32, ty]);
        }
        write(Op::TypeFunction, &[signature, VOID]);
        if self.ray_table.is_some() {
            write(Op::TypeVector, &[VEC2, FLOAT, 2]);
            write(Op::TypeAccelerationStructureKHR, &[ACCEL]);
            write(Op::TypeRayQueryKHR, &[QUERY]);
            write(
                Op::TypePointer,
                &[ACCEL_PTR, Storage::UniformConstant as u32, ACCEL],
            );
            write(
                Op::TypePointer,
                &[QUERY_PTR, Storage::Function as u32, QUERY],
            );
            write(
                Op::Variable,
                &[ACCEL_PTR, ACCEL_VAR, Storage::UniformConstant as u32],
            );
        }
        for (ty, id, storage) in [
            (input_ptr, THREAD, Storage::Input),
            (pointer, SCENE, Storage::StorageBuffer),
            (pointer, OUTPUT, Storage::StorageBuffer),
            (params_ptr, PUSH, Storage::PushConstant),
        ] {
            write(Op::Variable, &[ty, id, storage as u32]);
        }
        words.extend(self.globals.into_inner());
        emit(&mut words, Op::Function, &[VOID, MAIN, 0, signature]);
        emit(&mut words, Op::Label, &[entry]);
        words.extend(self.vars.into_inner());
        words.extend(self.code.into_inner());
        emit(&mut words, Op::Return, &[]);
        emit(&mut words, Op::FunctionEnd, &[]);
        words
    }
}

impl<'a> Var<'a> {
    pub fn get(self) -> E<'a> {
        self.0.k.expr(Op::Load, self.0.ty, &[self.0.id])
    }
    pub fn set(self, v: E) {
        assert_eq!(self.0.ty, v.ty);
        self.0.k.op(Op::Store, &[self.0.id, v.id]);
    }
    pub fn add(self, v: E<'a>) {
        self.set(self.get() + v);
    }
}
impl<'a> E<'a> {
    // Scalar constants are interned per kernel. Dynamic addresses never
    // share an ID with a literal, even if they happen to evaluate to zero.
    pub fn is_zero_address(self) -> bool {
        self.ty == UINT && self.id == self.k.u(0).id
    }
    pub fn var(self) -> Var<'a> {
        let id = self.k.fresh();
        emit(
            &mut self.k.vars.borrow_mut(),
            Op::Variable,
            &[FUNCTIONS + self.ty, id, Storage::Function as u32],
        );
        let v = Var(Self { id, ..self });
        v.set(self);
        v
    }
    fn binary(self, op: Op, b: Self, ty: u32) -> Self {
        self.k.expr(op, ty, &[self.id, b.id])
    }
    fn cast(self, ty: u32) -> Self {
        if self.ty == ty {
            self
        } else {
            self.k.expr(Op::Bitcast, ty, &[self.id])
        }
    }
    pub fn float(self) -> Self {
        self.k.expr(Op::ConvertUToF, FLOAT, &[self.id])
    }
    pub fn uint(self) -> Self {
        self.k.expr(Op::ConvertFToU, UINT, &[self.id])
    }
    pub fn to_bits(self) -> Self {
        self.cast(UINT)
    }
    pub fn rotate_left(self, n: u32) -> Self {
        let left = self.binary(Op::ShiftLeftLogical, self.k.u(n), UINT);
        left.xor(self.shr(self.k.u(32 - n)))
    }
    fn ptr(self, buf: u32, off: u32) -> Self {
        assert_eq!(self.ty, UINT);
        let i = if off == 0 { self } else { self + self.k.u(off) };
        self.k
            .expr(Op::AccessChain, DATA_PTR, &[buf, self.k.u(0).id, i.id])
    }
    pub fn word(self, off: u32) -> Self {
        self.k.expr(Op::Load, UINT, &[self.ptr(SCENE, off).id])
    }
    pub fn read(self, off: u32) -> Self {
        self.word(off).cast(FLOAT)
    }
    pub fn vec(self, off: u32) -> Self {
        self.k
            .xyz(self.read(off), self.read(off + 1), self.read(off + 2))
    }
    pub fn output(self, off: u32) -> Self {
        self.k.expr(Op::Load, UINT, &[self.ptr(OUTPUT, off).id])
    }
    pub fn out_float(self, off: u32) -> Self {
        self.output(off).cast(FLOAT)
    }
    pub fn out_vec(self, off: u32) -> Self {
        self.k.xyz(
            self.out_float(off),
            self.out_float(off + 1),
            self.out_float(off + 2),
        )
    }
    pub fn store(self, off: u32, value: Self) {
        if value.ty == VEC {
            for i in 0..3 {
                self.store(off + i, value.at(i));
            }
        } else {
            self.k
                .op(Op::Store, &[self.ptr(OUTPUT, off).id, value.cast(UINT).id]);
        }
    }
    pub fn at(self, i: u32) -> Self {
        assert_eq!(self.ty, VEC);
        self.k.expr(Op::CompositeExtract, FLOAT, &[self.id, i])
    }
    pub fn x(self) -> Self {
        self.at(0)
    }
    pub fn y(self) -> Self {
        self.at(1)
    }
    pub fn z(self) -> Self {
        self.at(2)
    }
    pub fn splat(self) -> Self {
        self.k.xyz(self, self, self)
    }
    pub fn dot(self, b: Self) -> Self {
        self.binary(Op::Dot, b, FLOAT)
    }
    pub fn cross(self, b: Self) -> Self {
        self.math2(Math::Cross, b)
    }
    pub fn length(self) -> Self {
        self.dot(self).sqrt()
    }
    pub fn unit(self) -> Self {
        self / self.length().max(self.k.f(1e-20))
    }
    pub fn peak(self) -> Self {
        self.x().max(self.y()).max(self.z())
    }
    pub fn lum(self) -> Self {
        self.dot(self.k.v(Vec3(0.2126, 0.7152, 0.0722)))
    }
    pub(crate) fn math(self, op: Math) -> Self {
        self.k
            .expr(Op::ExtInst, self.ty, &[GLSL, op as u32, self.id])
    }
    fn math2(self, op: Math, b: Self) -> Self {
        assert_eq!(self.ty, b.ty);
        self.k
            .expr(Op::ExtInst, self.ty, &[GLSL, op as u32, self.id, b.id])
    }
    pub fn sqrt(self) -> Self {
        self.math(Math::Sqrt)
    }
    pub fn abs(self) -> Self {
        self.math(Math::FAbs)
    }
    pub fn sin(self) -> Self {
        self.math(Math::Sin)
    }
    pub fn cos(self) -> Self {
        self.math(Math::Cos)
    }
    pub fn asin(self) -> Self {
        self.math(Math::Asin)
    }
    pub fn atan2(self, b: Self) -> Self {
        self.math2(Math::Atan2, b)
    }
    pub fn floor(self) -> Self {
        self.math(Math::Floor)
    }
    pub fn frac(self) -> Self {
        self.math(Math::Fract)
    }
    pub fn exp(self) -> Self {
        self.math(Math::Exp)
    }
    pub fn ln(self) -> Self {
        self.math(Math::Log)
    }
    pub fn pow(self, b: Self) -> Self {
        self.math2(Math::Pow, b)
    }
    pub fn min(self, b: Self) -> Self {
        self.math2(
            if self.ty == UINT {
                Math::UMin
            } else {
                Math::FMin
            },
            b,
        )
    }
    pub fn max(self, b: Self) -> Self {
        self.math2(
            if self.ty == UINT {
                Math::UMax
            } else {
                Math::FMax
            },
            b,
        )
    }
    pub fn clamp(self, a: f32, b: f32) -> Self {
        self.max(self.k.f(a)).min(self.k.f(b))
    }
    pub fn mix(self, b: Self, f: Self) -> Self {
        self + (b - self) * f
    }
    pub fn sq(self) -> Self {
        self * self
    }
    pub fn eq(self, b: Self) -> Self {
        self.binary(
            if self.ty == UINT {
                Op::IEqual
            } else {
                Op::FOrdEqual
            },
            b,
            BOOL,
        )
    }
    pub fn lt(self, b: Self) -> Self {
        self.binary(
            if self.ty == UINT {
                Op::ULessThan
            } else {
                Op::FOrdLessThan
            },
            b,
            BOOL,
        )
    }
    pub fn le(self, b: Self) -> Self {
        self.binary(
            if self.ty == UINT {
                Op::ULessThanEqual
            } else {
                Op::FOrdLessThanEqual
            },
            b,
            BOOL,
        )
    }
    pub fn gt(self, b: Self) -> Self {
        b.lt(self)
    }
    pub fn ge(self, b: Self) -> Self {
        b.le(self)
    }
    pub fn and(self, b: Self) -> Self {
        self.binary(Op::LogicalAnd, b, BOOL)
    }
    pub fn or(self, b: Self) -> Self {
        self.binary(Op::LogicalOr, b, BOOL)
    }
    pub fn not(self) -> Self {
        self.k.expr(Op::LogicalNot, BOOL, &[self.id])
    }
    pub fn xor(self, b: Self) -> Self {
        self.binary(Op::BitwiseXor, b, UINT)
    }
    pub fn bitand(self, b: Self) -> Self {
        self.binary(Op::BitwiseAnd, b, UINT)
    }
    pub fn shr(self, b: Self) -> Self {
        self.binary(Op::ShiftRightLogical, b, UINT)
    }
    pub fn reverse(self) -> Self {
        self.k.expr(Op::BitReverse, UINT, &[self.id])
    }
    pub fn modulo(self, b: Self) -> Self {
        self.binary(Op::UMod, b, UINT)
    }
    pub fn select(self, a: Self, b: Self) -> Self {
        assert_eq!(a.ty, b.ty);
        assert_eq!(self.ty, BOOL);
        let test = if a.ty == VEC {
            self.k.expr(Op::CompositeConstruct, BOOL3, &[self.id; 3])
        } else {
            self
        };
        self.k.expr(Op::Select, a.ty, &[test.id, a.id, b.id])
    }
    fn arithmetic(self, b: Self, int: Op, float: Op) -> Self {
        if self.ty == UINT {
            assert_eq!(b.ty, UINT);
            return self.binary(int, b, UINT);
        }
        let (a, b) = match (self.ty, b.ty) {
            (FLOAT, VEC) => (self.splat(), b),
            (VEC, FLOAT) => (self, b.splat()),
            _ => (self, b),
        };
        assert_eq!(a.ty, b.ty);
        a.binary(float, b, a.ty)
    }
}
impl Add for E<'_> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        self.arithmetic(b, Op::IAdd, Op::FAdd)
    }
}
impl Sub for E<'_> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self.arithmetic(b, Op::ISub, Op::FSub)
    }
}
impl Mul for E<'_> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        self.arithmetic(b, Op::IMul, Op::FMul)
    }
}
impl Div for E<'_> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        self.arithmetic(b, Op::UDiv, Op::FDiv)
    }
}
impl Neg for E<'_> {
    type Output = Self;
    fn neg(self) -> Self {
        self.k.expr(Op::FNegate, self.ty, &[self.id])
    }
}
