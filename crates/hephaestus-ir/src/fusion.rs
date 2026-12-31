//! Automatic monomorphized and dynamic DAG fused-kernel synthesis over
//! `hephaestus-ir`.
//!
//! Unlike string-splicing fusion that wraps pre-written shader snippets, this
//! module synthesizes brand-new single-pass compute kernels directly in typed
//! SSA IR — lowering identically to SPIR-V 1.3, WGSL, MSL 2.3, HLSL SM 6.0, and
//! PTX 7.8 with zero `naga` dependency:
//!
//! - **Compile-time ZST expression algebra ([`IrExpr`])**: zero-sized
//!   monomorphized combinators (`Input`, `UniformScalar`, `Const*`, arithmetic,
//!   transcendentals, `Fma`, `Clamp`, `Relu`, `Sigmoid`, `Silu`, `GeluTanh`).
//! - **Dynamic arena-backed DAG ([`FusedExprGraph`])**: stores nodes inside a
//!   64-byte-aligned [`mnemosyne_arena::AlignedVec`] with automatic
//!   hash-consing CSE, algebraic identity folding, and `Add(Mul(a, b), c) -> Fma`
//!   contraction.
//! - **Adaptive synthesizers**: [`synthesize_fused_elementwise`],
//!   [`synthesize_fused_map_reduce`], [`synthesize_fused_graph_elementwise`],
//!   and [`synthesize_fused_graph_map_reduce`] honor [`KernelSpecialization`]
//!   (coalesced grid-stride unrolling, workgroup size, and shared-memory budgets).

use core::marker::PhantomData;

use mnemosyne_arena::AlignedVec;

use crate::adaptive::KernelSpecialization;
use crate::error::{IrError, Result};
use crate::ir::{
    BinaryOp, BindingId, BufferAccess, BuiltinId, CompareOp, ComputeBuilder, ComputeModule, UnaryOp,
};
use crate::scalar::{IrScalar, IrType, ScalarType, TypedValue, ValueId};
use crate::validate::MAX_WORKGROUP_INVOCATIONS;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const INLINE_DAG_CAP: usize = 64;

#[inline]
const fn fnv_mix(mut hash: u64, value: u64) -> u64 {
    let bytes = value.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    hash
}

/// Evaluation context passed to [`IrExpr::emit`] while lowering a fused body.
#[derive(Debug)]
pub struct FusedEvalContext<'a> {
    /// Read-only storage buffer bindings (`input_0`, `input_1`, ...).
    pub inputs: &'a [BindingId],
    /// Optional uniform parameter buffer binding (`field 0` is `len: u32`).
    pub params: Option<BindingId>,
    /// Linear element index currently evaluated by this thread.
    pub index: TypedValue<u32>,
}

/// Closed reduction vocabulary supported by [`synthesize_fused_map_reduce`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReduceOp {
    /// Additive reduction (`acc + val`, identity `0`).
    Sum = 0,
    /// Multiplicative reduction (`acc * val`, identity `1`).
    Product = 1,
    /// Maximum reduction (`max(acc, val)`, identity type minimum).
    Max = 2,
    /// Minimum reduction (`min(acc, val)`, identity type maximum).
    Min = 3,
}

impl ReduceOp {
    fn binary_op(self) -> BinaryOp {
        match self {
            Self::Sum => BinaryOp::Add,
            Self::Product => BinaryOp::Mul,
            Self::Max => BinaryOp::Max,
            Self::Min => BinaryOp::Min,
        }
    }
}

/// Emit a scalar literal constant converted to `T` cleanly across `f16`/`f32`/`f64`/`i32`/`u32`.
fn emit_float_const<T: IrScalar>(b: &mut ComputeBuilder, val: f32) -> TypedValue<T> {
    match T::SCALAR_TYPE {
        ScalarType::F32 => TypedValue::from_raw(b.const_f32(val).raw()),
        ScalarType::F64 => TypedValue::from_raw(b.const_f64(f64::from(val)).raw()),
        ScalarType::F16 => {
            let f = b.const_f32(val);
            TypedValue::from_raw(b.cast_raw(f.raw(), ScalarType::F16))
        }
        ScalarType::I32 => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "integer literal conversion in generic helper only runs for finite small constants"
            )]
            let v = val as i32;
            TypedValue::from_raw(b.const_i32(v).raw())
        }
        ScalarType::U32 => {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "integer literal conversion in generic helper only runs for finite small constants"
            )]
            let v = val as u32;
            TypedValue::from_raw(b.const_u32(v).raw())
        }
        ScalarType::Bool => TypedValue::from_raw(b.const_bool(val != 0.0).raw()),
        ScalarType::Bf16 => {
            let f = b.const_f32(val);
            TypedValue::from_raw(b.cast_raw(f.raw(), ScalarType::Bf16))
        }
    }
}

fn emit_reduce_identity<T: IrScalar>(b: &mut ComputeBuilder, op: ReduceOp) -> TypedValue<T> {
    let raw = match (T::SCALAR_TYPE, op) {
        (ScalarType::F32, ReduceOp::Sum) => b.const_f32(0.0).raw(),
        (ScalarType::F32, ReduceOp::Product) => b.const_f32(1.0).raw(),
        (ScalarType::F32, ReduceOp::Max) => b.const_f32(f32::NEG_INFINITY).raw(),
        (ScalarType::F32, ReduceOp::Min) => b.const_f32(f32::INFINITY).raw(),
        (ScalarType::F64, ReduceOp::Sum) => b.const_f64(0.0).raw(),
        (ScalarType::F64, ReduceOp::Product) => b.const_f64(1.0).raw(),
        (ScalarType::F64, ReduceOp::Max) => b.const_f64(f64::NEG_INFINITY).raw(),
        (ScalarType::F64, ReduceOp::Min) => b.const_f64(f64::INFINITY).raw(),
        (ScalarType::F16, ReduceOp::Sum) => {
            let f = b.const_f32(0.0);
            b.cast_raw(f.raw(), ScalarType::F16)
        }
        (ScalarType::F16, ReduceOp::Product) => {
            let f = b.const_f32(1.0);
            b.cast_raw(f.raw(), ScalarType::F16)
        }
        (ScalarType::F16, ReduceOp::Max) => {
            let f = b.const_f32(f32::NEG_INFINITY);
            b.cast_raw(f.raw(), ScalarType::F16)
        }
        (ScalarType::F16, ReduceOp::Min) => {
            let f = b.const_f32(f32::INFINITY);
            b.cast_raw(f.raw(), ScalarType::F16)
        }
        (ScalarType::I32, ReduceOp::Sum) => b.const_i32(0).raw(),
        (ScalarType::I32, ReduceOp::Product) => b.const_i32(1).raw(),
        (ScalarType::I32, ReduceOp::Max) => b.const_i32(i32::MIN).raw(),
        (ScalarType::I32, ReduceOp::Min) => b.const_i32(i32::MAX).raw(),
        (ScalarType::U32, ReduceOp::Sum | ReduceOp::Max) => b.const_u32(0).raw(),
        (ScalarType::U32, ReduceOp::Product) => b.const_u32(1).raw(),
        (ScalarType::U32, ReduceOp::Min) => b.const_u32(u32::MAX).raw(),
        _ => emit_float_const::<T>(b, 0.0).raw(),
    };
    TypedValue::from_raw(raw)
}

fn emit_relu<T: IrScalar>(b: &mut ComputeBuilder, x: TypedValue<T>) -> TypedValue<T> {
    let zero = emit_float_const::<T>(b, 0.0);
    b.binary(BinaryOp::Max, x, zero)
}

fn emit_sigmoid<T: IrScalar>(b: &mut ComputeBuilder, x: TypedValue<T>) -> TypedValue<T> {
    let one = emit_float_const::<T>(b, 1.0);
    let neg_x = b.unary(UnaryOp::Neg, x);
    let exp_nx = b.unary(UnaryOp::Exp, neg_x);
    let denom = b.add(one, exp_nx);
    b.div(one, denom)
}

fn emit_silu<T: IrScalar>(b: &mut ComputeBuilder, x: TypedValue<T>) -> TypedValue<T> {
    let one = emit_float_const::<T>(b, 1.0);
    let neg_x = b.unary(UnaryOp::Neg, x);
    let exp_nx = b.unary(UnaryOp::Exp, neg_x);
    let denom = b.add(one, exp_nx);
    b.div(x, denom)
}

fn emit_gelu_tanh<T: IrScalar>(b: &mut ComputeBuilder, x: TypedValue<T>) -> TypedValue<T> {
    // 0.5 * x * (1 + tanh(clamp(sqrt(2/pi) * (x + 0.044715 * x^3), -15, 15)))
    // Clamping to [-15, 15] preserves exact f32 tanh saturation (±1.0) while
    // preventing x^3 overflow -> tanh(±inf) -> NaN on fast-math GPU drivers.
    let half = emit_float_const::<T>(b, 0.5);
    let one = emit_float_const::<T>(b, 1.0);
    let k_sqrt = emit_float_const::<T>(b, 0.797_884_6);
    let k_cubic = emit_float_const::<T>(b, 0.044_715);
    let neg_15 = emit_float_const::<T>(b, -15.0);
    let pos_15 = emit_float_const::<T>(b, 15.0);
    let x2 = b.mul(x, x);
    let x3 = b.mul(x2, x);
    let inner = b.fma(k_cubic, x3, x);
    let scaled = b.mul(k_sqrt, inner);
    let safe_scaled = b.clamp(scaled, neg_15, pos_15);
    let th = b.unary(UnaryOp::Tanh, safe_scaled);
    let gate = b.add(one, th);
    let hx = b.mul(half, x);
    b.mul(hx, gate)
}

// ── Compile-time ZST monomorphized expression algebra ────────────────────────

/// Zero-cost monomorphized expression node yielding a typed SSA value [`TypedValue<T>`].
pub trait IrExpr<T: IrScalar>: Copy + 'static {
    /// Emit this expression's SSA instructions into `b`.
    fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T>;

    /// Deterministic structural fingerprint used to key caches and autotuners without allocation.
    fn fingerprint(&self) -> u64;

    /// Minimum number of input storage bindings required by this expression (`max(slot + 1)`).
    #[inline]
    fn required_inputs(&self) -> u16 {
        0
    }

    /// Minimum number of uniform scalar parameters required by this expression (`max(field + 1)`).
    #[inline]
    fn required_params(&self) -> u16 {
        0
    }
}

/// Fluent combinator extension trait over [`IrExpr<T>`].
pub trait IrExprExt<T: IrScalar>: IrExpr<T> {
    /// `self + rhs`
    #[inline]
    fn add<R: IrExpr<T>>(self, rhs: R) -> ExprAdd<Self, R> {
        ExprAdd(self, rhs)
    }

    /// `self - rhs`
    #[inline]
    fn sub<R: IrExpr<T>>(self, rhs: R) -> ExprSub<Self, R> {
        ExprSub(self, rhs)
    }

    /// `self * rhs`
    #[inline]
    fn mul<R: IrExpr<T>>(self, rhs: R) -> ExprMul<Self, R> {
        ExprMul(self, rhs)
    }

    /// `self / rhs`
    #[inline]
    fn div<R: IrExpr<T>>(self, rhs: R) -> ExprDiv<Self, R> {
        ExprDiv(self, rhs)
    }

    /// `min(self, rhs)`
    #[inline]
    fn min<R: IrExpr<T>>(self, rhs: R) -> ExprMin<Self, R> {
        ExprMin(self, rhs)
    }

    /// `max(self, rhs)`
    #[inline]
    fn max<R: IrExpr<T>>(self, rhs: R) -> ExprMax<Self, R> {
        ExprMax(self, rhs)
    }

    /// `fma(self, b, c)`
    #[inline]
    fn fma<B: IrExpr<T>, C: IrExpr<T>>(self, b: B, c: C) -> ExprFma<Self, B, C> {
        ExprFma(self, b, c)
    }

    /// `clamp(self, lo, hi)`
    #[inline]
    fn clamp<L: IrExpr<T>, H: IrExpr<T>>(self, lo: L, hi: H) -> ExprClamp<Self, L, H> {
        ExprClamp(self, lo, hi)
    }

    /// `-self`
    #[inline]
    fn neg(self) -> ExprUnary<Self, { UnaryOp::Neg as u8 }> {
        ExprUnary(self)
    }

    /// `abs(self)`
    #[inline]
    fn abs(self) -> ExprUnary<Self, { UnaryOp::Abs as u8 }> {
        ExprUnary(self)
    }

    /// `sqrt(self)`
    #[inline]
    fn sqrt(self) -> ExprUnary<Self, { UnaryOp::Sqrt as u8 }> {
        ExprUnary(self)
    }

    /// `1 / sqrt(self)`
    #[inline]
    fn rsqrt(self) -> ExprUnary<Self, { UnaryOp::Rsqrt as u8 }> {
        ExprUnary(self)
    }

    /// `exp(self)`
    #[inline]
    fn exp(self) -> ExprUnary<Self, { UnaryOp::Exp as u8 }> {
        ExprUnary(self)
    }

    /// `ln(self)`
    #[inline]
    fn ln(self) -> ExprUnary<Self, { UnaryOp::Ln as u8 }> {
        ExprUnary(self)
    }

    /// `tanh(self)`
    #[inline]
    fn tanh(self) -> ExprUnary<Self, { UnaryOp::Tanh as u8 }> {
        ExprUnary(self)
    }

    /// `max(self, 0)`
    #[inline]
    fn relu(self) -> ExprRelu<Self> {
        ExprRelu(self)
    }

    /// `1 / (1 + exp(-self))`
    #[inline]
    fn sigmoid(self) -> ExprSigmoid<Self> {
        ExprSigmoid(self)
    }

    /// `self / (1 + exp(-self))`
    #[inline]
    fn silu(self) -> ExprSilu<Self> {
        ExprSilu(self)
    }

    /// Tanh-approximated GELU activation.
    #[inline]
    fn gelu_tanh(self) -> ExprGeluTanh<Self> {
        ExprGeluTanh(self)
    }

    /// `self * self`
    #[inline]
    fn square(self) -> ExprSquare<Self> {
        ExprSquare(self)
    }
}

impl<T: IrScalar, E: IrExpr<T>> IrExprExt<T> for E {}

/// Zero-sized leaf loading `input_{SLOT}[index]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Input<const SLOT: u16, T: IrScalar>(PhantomData<T>);

impl<const SLOT: u16, T: IrScalar> Input<SLOT, T> {
    /// Construct a zero-sized handle for input buffer `SLOT`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<const SLOT: u16, T: IrScalar> IrExpr<T> for Input<SLOT, T> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
        let binding = ctx.inputs[SLOT as usize];
        b.load_storage::<T>(binding, ctx.index)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        fnv_mix(fnv_mix(FNV_OFFSET, 1), SLOT as u64)
    }

    #[inline]
    fn required_inputs(&self) -> u16 {
        SLOT.saturating_add(1)
    }
}

/// Zero-sized leaf loading uniform scalar parameter `FIELD` (`params` field index `FIELD + 1`).
#[derive(Clone, Copy, Debug, Default)]
pub struct UniformScalar<const FIELD: u16, T: IrScalar>(PhantomData<T>);

impl<const FIELD: u16, T: IrScalar> UniformScalar<FIELD, T> {
    /// Construct a zero-sized handle for uniform scalar parameter `FIELD`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<const FIELD: u16, T: IrScalar> IrExpr<T> for UniformScalar<FIELD, T> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
        let binding = ctx
            .params
            .expect("invariant: UniformScalar requires params binding");
        b.load_uniform::<T>(binding, FIELD + 1)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        fnv_mix(fnv_mix(FNV_OFFSET, 2), FIELD as u64)
    }

    #[inline]
    fn required_params(&self) -> u16 {
        FIELD.saturating_add(1)
    }
}

/// Zero-sized compile-time `f32` constant (stored as IEEE-754 bits).
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstF32<const BITS: u32>;

impl<const BITS: u32> IrExpr<f32> for ConstF32<BITS> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, _ctx: &FusedEvalContext<'_>) -> TypedValue<f32> {
        b.const_f32(f32::from_bits(BITS))
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        fnv_mix(fnv_mix(FNV_OFFSET, 3), BITS as u64)
    }
}

/// Zero-sized compile-time float constant encoded as IEEE-754 `f32` `BITS`, converted into `T`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstScalarF32<const BITS: u32>;

impl<T: IrScalar, const BITS: u32> IrExpr<T> for ConstScalarF32<BITS> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, _ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
        emit_float_const::<T>(b, f32::from_bits(BITS))
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        fnv_mix(fnv_mix(FNV_OFFSET, 4), BITS as u64)
    }
}

/// Zero-sized compile-time `i32` constant.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstI32<const VAL: i32>;

impl<const VAL: i32> IrExpr<i32> for ConstI32<VAL> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, _ctx: &FusedEvalContext<'_>) -> TypedValue<i32> {
        b.const_i32(VAL)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        fnv_mix(fnv_mix(FNV_OFFSET, 5), VAL as u64)
    }
}

/// Zero-sized compile-time `u32` constant.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstU32<const VAL: u32>;

impl<const VAL: u32> IrExpr<u32> for ConstU32<VAL> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, _ctx: &FusedEvalContext<'_>) -> TypedValue<u32> {
        b.const_u32(VAL)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        fnv_mix(fnv_mix(FNV_OFFSET, 6), VAL as u64)
    }
}

/// Runtime-valued `f32` constant leaf (for arbitrary compile-time or runtime float literals).
#[derive(Clone, Copy, Debug)]
pub struct Literal<T: IrScalar>(pub f32, PhantomData<T>);

impl<T: IrScalar> Literal<T> {
    /// Construct a scalar float literal converted into `T` during IR emission.
    #[inline]
    #[must_use]
    pub const fn new(value: f32) -> Self {
        Self(value, PhantomData)
    }
}

impl<T: IrScalar> IrExpr<T> for Literal<T> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, _ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
        emit_float_const::<T>(b, self.0)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        fnv_mix(fnv_mix(FNV_OFFSET, 7), self.0.to_bits() as u64)
    }
}

macro_rules! impl_binary_expr {
    ($name:ident, $op:expr, $tag:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name<A, B>(pub A, pub B);

        impl<T: IrScalar, A: IrExpr<T>, B: IrExpr<T>> IrExpr<T> for $name<A, B> {
            #[inline]
            fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
                let lhs = self.0.emit(b, ctx);
                let rhs = self.1.emit(b, ctx);
                b.binary($op, lhs, rhs)
            }

            #[inline]
            fn fingerprint(&self) -> u64 {
                let h = fnv_mix(FNV_OFFSET, $tag);
                let h = fnv_mix(h, self.0.fingerprint());
                fnv_mix(h, self.1.fingerprint())
            }

            #[inline]
            fn required_inputs(&self) -> u16 {
                self.0.required_inputs().max(self.1.required_inputs())
            }

            #[inline]
            fn required_params(&self) -> u16 {
                self.0.required_params().max(self.1.required_params())
            }
        }
    };
}

impl_binary_expr!(ExprAdd, BinaryOp::Add, 10, "Zero-sized `a + b` combinator.");
impl_binary_expr!(ExprSub, BinaryOp::Sub, 11, "Zero-sized `a - b` combinator.");
impl_binary_expr!(ExprMul, BinaryOp::Mul, 12, "Zero-sized `a * b` combinator.");
impl_binary_expr!(ExprDiv, BinaryOp::Div, 13, "Zero-sized `a / b` combinator.");
impl_binary_expr!(
    ExprMin,
    BinaryOp::Min,
    14,
    "Zero-sized `min(a, b)` combinator."
);
impl_binary_expr!(
    ExprMax,
    BinaryOp::Max,
    15,
    "Zero-sized `max(a, b)` combinator."
);

/// Zero-sized unary math combinator parameterized by [`UnaryOp`] discriminant.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExprUnary<X, const OP: u8>(pub X);

const fn unary_from_u8(op: u8) -> UnaryOp {
    match op {
        0 => UnaryOp::Neg,
        1 => UnaryOp::Not,
        2 => UnaryOp::Abs,
        3 => UnaryOp::Sqrt,
        4 => UnaryOp::Rsqrt,
        5 => UnaryOp::Exp,
        6 => UnaryOp::Exp2,
        7 => UnaryOp::Ln,
        8 => UnaryOp::Log2,
        9 => UnaryOp::Sin,
        10 => UnaryOp::Cos,
        11 => UnaryOp::Tan,
        12 => UnaryOp::Tanh,
        13 => UnaryOp::Floor,
        14 => UnaryOp::Ceil,
        15 => UnaryOp::Round,
        16 => UnaryOp::Trunc,
        _ => UnaryOp::Fract,
    }
}

impl<T: IrScalar, X: IrExpr<T>, const OP: u8> IrExpr<T> for ExprUnary<X, OP> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
        let v = self.0.emit(b, ctx);
        b.unary(unary_from_u8(OP), v)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        let h = fnv_mix(FNV_OFFSET, 20);
        let h = fnv_mix(h, OP as u64);
        fnv_mix(h, self.0.fingerprint())
    }

    #[inline]
    fn required_inputs(&self) -> u16 {
        self.0.required_inputs()
    }

    #[inline]
    fn required_params(&self) -> u16 {
        self.0.required_params()
    }
}

/// Zero-sized fused multiply-add `fma(a, b, c)` combinator.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExprFma<A, B, C>(pub A, pub B, pub C);

impl<T: IrScalar, A: IrExpr<T>, B: IrExpr<T>, C: IrExpr<T>> IrExpr<T> for ExprFma<A, B, C> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
        let va = self.0.emit(b, ctx);
        let vb = self.1.emit(b, ctx);
        let vc = self.2.emit(b, ctx);
        b.fma(va, vb, vc)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        let h = fnv_mix(FNV_OFFSET, 30);
        let h = fnv_mix(h, self.0.fingerprint());
        let h = fnv_mix(h, self.1.fingerprint());
        fnv_mix(h, self.2.fingerprint())
    }

    #[inline]
    fn required_inputs(&self) -> u16 {
        self.0
            .required_inputs()
            .max(self.1.required_inputs())
            .max(self.2.required_inputs())
    }

    #[inline]
    fn required_params(&self) -> u16 {
        self.0
            .required_params()
            .max(self.1.required_params())
            .max(self.2.required_params())
    }
}

/// Zero-sized `clamp(x, lo, hi)` combinator.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExprClamp<X, L, H>(pub X, pub L, pub H);

impl<T: IrScalar, X: IrExpr<T>, L: IrExpr<T>, H: IrExpr<T>> IrExpr<T> for ExprClamp<X, L, H> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
        let vx = self.0.emit(b, ctx);
        let vl = self.1.emit(b, ctx);
        let vh = self.2.emit(b, ctx);
        b.clamp(vx, vl, vh)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        let h = fnv_mix(FNV_OFFSET, 31);
        let h = fnv_mix(h, self.0.fingerprint());
        let h = fnv_mix(h, self.1.fingerprint());
        fnv_mix(h, self.2.fingerprint())
    }

    #[inline]
    fn required_inputs(&self) -> u16 {
        self.0
            .required_inputs()
            .max(self.1.required_inputs())
            .max(self.2.required_inputs())
    }

    #[inline]
    fn required_params(&self) -> u16 {
        self.0
            .required_params()
            .max(self.1.required_params())
            .max(self.2.required_params())
    }
}

macro_rules! impl_activation_expr {
    ($name:ident, $emit_fn:ident, $tag:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name<X>(pub X);

        impl<T: IrScalar, X: IrExpr<T>> IrExpr<T> for $name<X> {
            #[inline]
            fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
                let x = self.0.emit(b, ctx);
                $emit_fn(b, x)
            }

            #[inline]
            fn fingerprint(&self) -> u64 {
                fnv_mix(fnv_mix(FNV_OFFSET, $tag), self.0.fingerprint())
            }

            #[inline]
            fn required_inputs(&self) -> u16 {
                self.0.required_inputs()
            }

            #[inline]
            fn required_params(&self) -> u16 {
                self.0.required_params()
            }
        }
    };
}

impl_activation_expr!(
    ExprRelu,
    emit_relu,
    40,
    "Zero-sized `max(x, 0)` ReLU combinator."
);
impl_activation_expr!(
    ExprSigmoid,
    emit_sigmoid,
    41,
    "Zero-sized `1 / (1 + exp(-x))` sigmoid combinator."
);
impl_activation_expr!(
    ExprSilu,
    emit_silu,
    42,
    "Zero-sized `x / (1 + exp(-x))` SiLU/Swish combinator."
);
impl_activation_expr!(
    ExprGeluTanh,
    emit_gelu_tanh,
    43,
    "Zero-sized tanh-approximated GELU combinator."
);

/// Zero-sized `x * x` combinator that evaluates `x` exactly once.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExprSquare<X>(pub X);

impl<T: IrScalar, X: IrExpr<T>> IrExpr<T> for ExprSquare<X> {
    #[inline]
    fn emit(&self, b: &mut ComputeBuilder, ctx: &FusedEvalContext<'_>) -> TypedValue<T> {
        let x = self.0.emit(b, ctx);
        b.mul(x, x)
    }

    #[inline]
    fn fingerprint(&self) -> u64 {
        fnv_mix(fnv_mix(FNV_OFFSET, 44), self.0.fingerprint())
    }

    #[inline]
    fn required_inputs(&self) -> u16 {
        self.0.required_inputs()
    }

    #[inline]
    fn required_params(&self) -> u16 {
        self.0.required_params()
    }
}

// ── Dynamic arena-backed CSE + FMA-contracting expression DAG ────────────────

/// Compact handle referencing a node inside [`FusedExprGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ExprNodeId(pub u16);

/// Flat, `Copy` node stored inside a 64-byte-aligned [`mnemosyne_arena::AlignedVec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExprNode {
    /// Load element from `inputs[slot][index]`.
    Input(u16),
    /// Load scalar uniform parameter `field` (`params` slot `field + 1`).
    Param(u16),
    /// IEEE-754 `f32` or integer constant stored as raw `u32` bits.
    ConstBits(u32),
    /// Unary math op.
    Unary(UnaryOp, ExprNodeId),
    /// Binary arithmetic op.
    Binary(BinaryOp, ExprNodeId, ExprNodeId),
    /// Fused multiply-add `a * b + c`.
    Fma(ExprNodeId, ExprNodeId, ExprNodeId),
    /// Clamp `x` into `[lo, hi]`.
    Clamp(ExprNodeId, ExprNodeId, ExprNodeId),
    /// `max(x, 0)`.
    Relu(ExprNodeId),
    /// `1 / (1 + exp(-x))`.
    Sigmoid(ExprNodeId),
    /// `x / (1 + exp(-x))`.
    Silu(ExprNodeId),
    /// Tanh-approximated GELU.
    GeluTanh(ExprNodeId),
}

/// Compact 8-byte packing of an [`ExprNode`] stored inside a 64-byte-aligned
/// [`mnemosyne_arena::AlignedVec<u64>`] (8 nodes per cache line, fast `u64` CSE equality).
impl ExprNode {
    const fn pack(self) -> u64 {
        match self {
            Self::Input(s) => 1_u64 | ((s as u64) << 16),
            Self::Param(p) => 2_u64 | ((p as u64) << 16),
            Self::ConstBits(bits) => 3_u64 | ((bits as u64) << 32),
            Self::Unary(op, x) => 4_u64 | ((op as u64) << 8) | ((x.0 as u64) << 16),
            Self::Binary(op, a, b) => {
                5_u64 | ((op as u64) << 8) | ((a.0 as u64) << 16) | ((b.0 as u64) << 32)
            }
            Self::Fma(a, b, c) => {
                6_u64 | ((a.0 as u64) << 16) | ((b.0 as u64) << 32) | ((c.0 as u64) << 48)
            }
            Self::Clamp(x, l, h) => {
                7_u64 | ((x.0 as u64) << 16) | ((l.0 as u64) << 32) | ((h.0 as u64) << 48)
            }
            Self::Relu(x) => 8_u64 | ((x.0 as u64) << 16),
            Self::Sigmoid(x) => 9_u64 | ((x.0 as u64) << 16),
            Self::Silu(x) => 0x000a_u64 | ((x.0 as u64) << 16),
            Self::GeluTanh(x) => 0x000b_u64 | ((x.0 as u64) << 16),
        }
    }

    const fn unpack(word: u64) -> Self {
        let tag = (word & 0xff) as u8;
        let op = ((word >> 8) & 0xff) as u8;
        let a = ((word >> 16) & 0xffff) as u16;
        let b = ((word >> 32) & 0xffff) as u16;
        let c = ((word >> 48) & 0xffff) as u16;
        match tag {
            1 => Self::Input(a),
            2 => Self::Param(a),
            3 => Self::ConstBits((word >> 32) as u32),
            4 => Self::Unary(unary_from_u8(op), ExprNodeId(a)),
            5 => Self::Binary(binary_from_u8(op), ExprNodeId(a), ExprNodeId(b)),
            6 => Self::Fma(ExprNodeId(a), ExprNodeId(b), ExprNodeId(c)),
            7 => Self::Clamp(ExprNodeId(a), ExprNodeId(b), ExprNodeId(c)),
            8 => Self::Relu(ExprNodeId(a)),
            9 => Self::Sigmoid(ExprNodeId(a)),
            10 => Self::Silu(ExprNodeId(a)),
            _ => Self::GeluTanh(ExprNodeId(a)),
        }
    }
}

const fn binary_from_u8(op: u8) -> BinaryOp {
    match op {
        0 => BinaryOp::Add,
        1 => BinaryOp::Sub,
        2 => BinaryOp::Mul,
        3 => BinaryOp::Div,
        4 => BinaryOp::Rem,
        5 => BinaryOp::BitAnd,
        6 => BinaryOp::BitOr,
        7 => BinaryOp::BitXor,
        8 => BinaryOp::Shl,
        9 => BinaryOp::Shr,
        10 => BinaryOp::Min,
        _ => BinaryOp::Max,
    }
}

/// Arena-backed dynamic expression DAG performing automatic:
/// - **Hash-consing CSE** (identical subexpressions share one SSA value)
/// - **Algebraic identity folding** (`x + 0`, `x * 1`, `x - 0`, `--x`)
/// - **Automatic FMA contraction** (`add(mul(a, b), c)` / `add(c, mul(a, b))` -> `Fma(a, b, c)`)
pub struct FusedExprGraph<T: IrScalar> {
    nodes: AlignedVec<u64>,
    fma_contractions: u32,
    cse_hits: u32,
    fold_hits: u32,
    strict_ieee: bool,
    _marker: PhantomData<T>,
}

impl<T: IrScalar> Default for FusedExprGraph<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: IrScalar> core::fmt::Debug for FusedExprGraph<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FusedExprGraph")
            .field("scalar", &T::SCALAR_TYPE)
            .field("node_count", &self.nodes.len())
            .field("fma_contractions", &self.fma_contractions)
            .field("cse_hits", &self.cse_hits)
            .field("fold_hits", &self.fold_hits)
            .field("strict_ieee", &self.strict_ieee)
            .finish()
    }
}

impl<T: IrScalar> FusedExprGraph<T> {
    /// Create an empty arena-backed expression DAG without allocating.
    ///
    /// Enables hash-consing CSE, algebraic identity folding, and automatic
    /// `add(mul(a, b), c) -> fma(a, b, c)` contraction for floating-point types.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: AlignedVec::dangling(),
            fma_contractions: 0,
            cse_hits: 0,
            fold_hits: 0,
            strict_ieee: false,
            _marker: PhantomData,
        }
    }

    /// Create an empty DAG in strict IEEE-754 mode.
    ///
    /// Preserves exact hash-consing CSE and integer-exact rewrites while
    /// disabling float `x + 0.0 -> x` / `x - 0.0 -> x` folding (which can
    /// alter `-0.0` sign bits) and disabling `add(mul(a, b), c) -> fma`
    /// contraction when unfused IEEE rounding is required.
    #[must_use]
    pub const fn strict_ieee() -> Self {
        Self {
            nodes: AlignedVec::dangling(),
            fma_contractions: 0,
            cse_hits: 0,
            fold_hits: 0,
            strict_ieee: true,
            _marker: PhantomData,
        }
    }

    /// Whether this DAG preserves strict unfused IEEE-754 float semantics.
    #[inline]
    #[must_use]
    pub const fn is_strict_ieee(&self) -> bool {
        self.strict_ieee
    }

    /// Number of unique nodes stored in the DAG after CSE and folding.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the DAG has zero nodes.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Number of `add(mul(a, b), c)` patterns automatically contracted into `Fma`.
    #[inline]
    #[must_use]
    pub const fn fma_contractions(&self) -> u32 {
        self.fma_contractions
    }

    /// Number of duplicate subexpressions eliminated via hash-consing CSE.
    #[inline]
    #[must_use]
    pub const fn cse_hits(&self) -> u32 {
        self.cse_hits
    }

    /// Number of algebraic identity / double-negation simplifications applied.
    #[inline]
    #[must_use]
    pub const fn fold_hits(&self) -> u32 {
        self.fold_hits
    }

    #[inline]
    fn node_at(&self, id: ExprNodeId) -> Option<ExprNode> {
        self.nodes
            .as_slice()
            .get(id.0 as usize)
            .map(|&word| ExprNode::unpack(word))
    }

    fn intern(&mut self, node: ExprNode) -> ExprNodeId {
        let packed = node.pack();
        if let Some(pos) = self.nodes.as_slice().iter().position(|&w| w == packed) {
            self.cse_hits = self.cse_hits.saturating_add(1);
            let id = u16::try_from(pos).expect("expression DAG exceeds u16::MAX nodes");
            return ExprNodeId(id);
        }
        let id = u16::try_from(self.nodes.len()).expect("expression DAG exceeds u16::MAX nodes");
        self.nodes.push(packed);
        ExprNodeId(id)
    }

    fn is_zero_const(&self, id: ExprNodeId) -> bool {
        matches!(self.node_at(id), Some(ExprNode::ConstBits(0)))
            || (T::SCALAR_TYPE.is_float()
                && matches!(self.node_at(id), Some(ExprNode::ConstBits(0x8000_0000))))
    }

    fn is_one_const(&self, id: ExprNodeId) -> bool {
        let target = if T::SCALAR_TYPE.is_float() {
            1.0_f32.to_bits()
        } else {
            1_u32
        };
        matches!(self.node_at(id), Some(ExprNode::ConstBits(b)) if b == target)
    }

    /// Add an input storage buffer load node.
    pub fn input(&mut self, slot: u16) -> ExprNodeId {
        self.intern(ExprNode::Input(slot))
    }

    /// Add a uniform parameter load node.
    pub fn param(&mut self, field: u16) -> ExprNodeId {
        self.intern(ExprNode::Param(field))
    }

    /// Add a float constant node (for float scalars).
    pub fn constant(&mut self, value: f32) -> ExprNodeId {
        self.intern(ExprNode::ConstBits(value.to_bits()))
    }

    /// Add an integer constant node from raw 32-bit pattern.
    pub fn constant_bits(&mut self, bits: u32) -> ExprNodeId {
        self.intern(ExprNode::ConstBits(bits))
    }

    /// Add a unary operation node (folds `--x` to `x`).
    pub fn unary(&mut self, op: UnaryOp, src: ExprNodeId) -> ExprNodeId {
        if op == UnaryOp::Neg
            && let Some(ExprNode::Unary(UnaryOp::Neg, inner)) = self.node_at(src)
        {
            self.fold_hits = self.fold_hits.saturating_add(1);
            return inner;
        }
        self.intern(ExprNode::Unary(op, src))
    }

    /// Add a binary operation node with automatic identity folding and FMA contraction
    /// (unless [`Self::strict_ieee`] mode disables non-IEEE-exact float rewrites).
    pub fn binary(&mut self, op: BinaryOp, lhs: ExprNodeId, rhs: ExprNodeId) -> ExprNodeId {
        let allow_float_rewrite = !self.strict_ieee || !T::SCALAR_TYPE.is_float();
        match op {
            BinaryOp::Add => {
                if allow_float_rewrite && self.is_zero_const(rhs) {
                    self.fold_hits = self.fold_hits.saturating_add(1);
                    return lhs;
                }
                if allow_float_rewrite && self.is_zero_const(lhs) {
                    self.fold_hits = self.fold_hits.saturating_add(1);
                    return rhs;
                }
                if !self.strict_ieee && T::SCALAR_TYPE.is_float() {
                    if let Some(ExprNode::Binary(BinaryOp::Mul, a, b)) = self.node_at(lhs) {
                        self.fma_contractions = self.fma_contractions.saturating_add(1);
                        return self.intern(ExprNode::Fma(a, b, rhs));
                    }
                    if let Some(ExprNode::Binary(BinaryOp::Mul, a, b)) = self.node_at(rhs) {
                        self.fma_contractions = self.fma_contractions.saturating_add(1);
                        return self.intern(ExprNode::Fma(a, b, lhs));
                    }
                }
            }
            BinaryOp::Sub => {
                if allow_float_rewrite && self.is_zero_const(rhs) {
                    self.fold_hits = self.fold_hits.saturating_add(1);
                    return lhs;
                }
            }
            BinaryOp::Mul => {
                if self.is_one_const(rhs) {
                    self.fold_hits = self.fold_hits.saturating_add(1);
                    return lhs;
                }
                if self.is_one_const(lhs) {
                    self.fold_hits = self.fold_hits.saturating_add(1);
                    return rhs;
                }
            }
            _ => {}
        }
        self.intern(ExprNode::Binary(op, lhs, rhs))
    }

    /// Add an explicit `fma(a, b, c)` node.
    pub fn fma(&mut self, a: ExprNodeId, b: ExprNodeId, c: ExprNodeId) -> ExprNodeId {
        self.intern(ExprNode::Fma(a, b, c))
    }

    /// Add a `clamp(x, lo, hi)` node.
    pub fn clamp(&mut self, x: ExprNodeId, lo: ExprNodeId, hi: ExprNodeId) -> ExprNodeId {
        self.intern(ExprNode::Clamp(x, lo, hi))
    }

    /// Add a ReLU node (`max(x, 0)`).
    pub fn relu(&mut self, x: ExprNodeId) -> ExprNodeId {
        self.intern(ExprNode::Relu(x))
    }

    /// Add a sigmoid node (`1 / (1 + exp(-x))`).
    pub fn sigmoid(&mut self, x: ExprNodeId) -> ExprNodeId {
        self.intern(ExprNode::Sigmoid(x))
    }

    /// Add a SiLU node (`x / (1 + exp(-x))`).
    pub fn silu(&mut self, x: ExprNodeId) -> ExprNodeId {
        self.intern(ExprNode::Silu(x))
    }

    /// Add a tanh-approximated GELU node.
    pub fn gelu_tanh(&mut self, x: ExprNodeId) -> ExprNodeId {
        self.intern(ExprNode::GeluTanh(x))
    }

    fn mark_live_nodes(nodes: &[u64], live: &mut [bool]) {
        let bound = live.len();
        if bound == 0 {
            return;
        }
        live[bound - 1] = true;
        for i in (0..bound).rev() {
            if !live[i] {
                continue;
            }
            match ExprNode::unpack(nodes[i]) {
                ExprNode::Input(_) | ExprNode::Param(_) | ExprNode::ConstBits(_) => {}
                ExprNode::Unary(_, x)
                | ExprNode::Relu(x)
                | ExprNode::Sigmoid(x)
                | ExprNode::Silu(x)
                | ExprNode::GeluTanh(x) => {
                    if (x.0 as usize) < bound {
                        live[x.0 as usize] = true;
                    }
                }
                ExprNode::Binary(_, a, b) => {
                    if (a.0 as usize) < bound {
                        live[a.0 as usize] = true;
                    }
                    if (b.0 as usize) < bound {
                        live[b.0 as usize] = true;
                    }
                }
                ExprNode::Fma(a, b, c) | ExprNode::Clamp(a, b, c) => {
                    if (a.0 as usize) < bound {
                        live[a.0 as usize] = true;
                    }
                    if (b.0 as usize) < bound {
                        live[b.0 as usize] = true;
                    }
                    if (c.0 as usize) < bound {
                        live[c.0 as usize] = true;
                    }
                }
            }
        }
    }

    /// Run `f` with the reverse-reachability liveness slice for `root`.
    /// Uses stack storage for DAGs with `<= 64` nodes and spills to `Vec` only beyond that.
    fn with_live_nodes<R>(&self, root: ExprNodeId, f: impl FnOnce(&[u64], &[bool]) -> R) -> R {
        let nodes = self.nodes.as_slice();
        let bound = ((root.0 as usize) + 1).min(nodes.len());
        if bound <= INLINE_DAG_CAP {
            let mut stack = [false; INLINE_DAG_CAP];
            let live = &mut stack[..bound];
            Self::mark_live_nodes(nodes, live);
            f(&nodes[..bound], live)
        } else {
            let mut heap = vec![false; bound];
            Self::mark_live_nodes(nodes, &mut heap);
            f(&nodes[..bound], &heap)
        }
    }

    /// Return `(required_inputs, required_params)` for nodes reachable from `root`.
    #[must_use]
    pub fn required_inputs_and_params(&self, root: ExprNodeId) -> (u16, u16) {
        self.with_live_nodes(root, |nodes, live| {
            let mut req_in = 0_u16;
            let mut req_params = 0_u16;
            for (i, &is_live) in live.iter().enumerate() {
                if !is_live {
                    continue;
                }
                match ExprNode::unpack(nodes[i]) {
                    ExprNode::Input(slot) => req_in = req_in.max(slot.saturating_add(1)),
                    ExprNode::Param(field) => req_params = req_params.max(field.saturating_add(1)),
                    _ => {}
                }
            }
            (req_in, req_params)
        })
    }

    fn hash_live_nodes(nodes: &[u64], live: &[bool], remap: &mut [u16], mut h: u64) -> u64 {
        let mut dense_id = 0_u16;
        for (i, &is_live) in live.iter().enumerate() {
            if !is_live {
                continue;
            }
            remap[i] = dense_id;
            dense_id = dense_id.wrapping_add(1);
            let canonical = match ExprNode::unpack(nodes[i]) {
                ExprNode::Unary(op, x) => ExprNode::Unary(op, ExprNodeId(remap[x.0 as usize])),
                ExprNode::Binary(op, a, b) => ExprNode::Binary(
                    op,
                    ExprNodeId(remap[a.0 as usize]),
                    ExprNodeId(remap[b.0 as usize]),
                ),
                ExprNode::Fma(a, b, c) => ExprNode::Fma(
                    ExprNodeId(remap[a.0 as usize]),
                    ExprNodeId(remap[b.0 as usize]),
                    ExprNodeId(remap[c.0 as usize]),
                ),
                ExprNode::Clamp(x, l, hi) => ExprNode::Clamp(
                    ExprNodeId(remap[x.0 as usize]),
                    ExprNodeId(remap[l.0 as usize]),
                    ExprNodeId(remap[hi.0 as usize]),
                ),
                ExprNode::Relu(x) => ExprNode::Relu(ExprNodeId(remap[x.0 as usize])),
                ExprNode::Sigmoid(x) => ExprNode::Sigmoid(ExprNodeId(remap[x.0 as usize])),
                ExprNode::Silu(x) => ExprNode::Silu(ExprNodeId(remap[x.0 as usize])),
                ExprNode::GeluTanh(x) => ExprNode::GeluTanh(ExprNodeId(remap[x.0 as usize])),
                leaf => leaf,
            };
            h = fnv_mix(h, canonical.pack());
        }
        h
    }

    /// Deterministic structural fingerprint of the **live** subgraph reachable from `root`.
    #[must_use]
    pub fn fingerprint(&self, root: ExprNodeId) -> u64 {
        let base = fnv_mix(FNV_OFFSET, T::SCALAR_TYPE as u64);
        self.with_live_nodes(root, |nodes, live| {
            let count = live.len();
            if count <= INLINE_DAG_CAP {
                let mut stack_remap = [u16::MAX; INLINE_DAG_CAP];
                Self::hash_live_nodes(nodes, live, &mut stack_remap[..count], base)
            } else {
                let mut heap_remap = vec![u16::MAX; count];
                Self::hash_live_nodes(nodes, live, &mut heap_remap, base)
            }
        })
    }

    fn emit_dag(
        &self,
        b: &mut ComputeBuilder,
        ctx: &FusedEvalContext<'_>,
        root: ExprNodeId,
    ) -> TypedValue<T> {
        self.with_live_nodes(root, |nodes, live| {
            let count = live.len();
            let mut emitted: [Option<ValueId>; INLINE_DAG_CAP] = [None; INLINE_DAG_CAP];
            let mut heap_emitted: Vec<Option<ValueId>> = if count > INLINE_DAG_CAP {
                vec![None; count]
            } else {
                Vec::new()
            };
            let slot_slice = if count > INLINE_DAG_CAP {
                &mut heap_emitted[..]
            } else {
                &mut emitted[..count]
            };

            for (i, &word) in nodes.iter().enumerate() {
                if !live[i] {
                    continue;
                }
                let node = ExprNode::unpack(word);
                let val: TypedValue<T> = match node {
                    ExprNode::Input(slot) => {
                        b.load_storage::<T>(ctx.inputs[slot as usize], ctx.index)
                    }
                    ExprNode::Param(field) => {
                        let params = ctx
                            .params
                            .expect("invariant: Param node requires params binding");
                        b.load_uniform::<T>(params, field + 1)
                    }
                    ExprNode::ConstBits(bits) => {
                        if T::SCALAR_TYPE.is_float() {
                            emit_float_const::<T>(b, f32::from_bits(bits))
                        } else if T::SCALAR_TYPE == ScalarType::I32 {
                            TypedValue::from_raw(b.const_i32(bits.cast_signed()).raw())
                        } else {
                            TypedValue::from_raw(b.const_u32(bits).raw())
                        }
                    }
                    ExprNode::Unary(op, x) => {
                        let vx = TypedValue::from_raw(slot_slice[x.0 as usize].expect("DAG order"));
                        b.unary(op, vx)
                    }
                    ExprNode::Binary(op, lhs, rhs) => {
                        let vl =
                            TypedValue::from_raw(slot_slice[lhs.0 as usize].expect("DAG order"));
                        let vr =
                            TypedValue::from_raw(slot_slice[rhs.0 as usize].expect("DAG order"));
                        b.binary(op, vl, vr)
                    }
                    ExprNode::Fma(a, bb, c) => {
                        let va = TypedValue::from_raw(slot_slice[a.0 as usize].expect("DAG order"));
                        let vb =
                            TypedValue::from_raw(slot_slice[bb.0 as usize].expect("DAG order"));
                        let vc = TypedValue::from_raw(slot_slice[c.0 as usize].expect("DAG order"));
                        b.fma(va, vb, vc)
                    }
                    ExprNode::Clamp(x, lo, hi) => {
                        let vx = TypedValue::from_raw(slot_slice[x.0 as usize].expect("DAG order"));
                        let vl =
                            TypedValue::from_raw(slot_slice[lo.0 as usize].expect("DAG order"));
                        let vh =
                            TypedValue::from_raw(slot_slice[hi.0 as usize].expect("DAG order"));
                        b.clamp(vx, vl, vh)
                    }
                    ExprNode::Relu(x) => emit_relu(
                        b,
                        TypedValue::from_raw(slot_slice[x.0 as usize].expect("DAG order")),
                    ),
                    ExprNode::Sigmoid(x) => emit_sigmoid(
                        b,
                        TypedValue::from_raw(slot_slice[x.0 as usize].expect("DAG order")),
                    ),
                    ExprNode::Silu(x) => emit_silu(
                        b,
                        TypedValue::from_raw(slot_slice[x.0 as usize].expect("DAG order")),
                    ),
                    ExprNode::GeluTanh(x) => emit_gelu_tanh(
                        b,
                        TypedValue::from_raw(slot_slice[x.0 as usize].expect("DAG order")),
                    ),
                };
                slot_slice[i] = Some(val.raw());
            }
            TypedValue::from_raw(slot_slice[count - 1].expect("root node emitted"))
        })
    }
}

// ── Shared kernel scaffolding & synthesizers ─────────────────────────────────

fn declare_fused_bindings<T: IrScalar>(
    b: &mut ComputeBuilder,
    num_inputs: u16,
    num_params: u16,
) -> (Vec<BindingId>, BindingId, BindingId) {
    let mut inputs = Vec::with_capacity(num_inputs as usize);
    for slot in 0..num_inputs {
        let name = format!("in_{slot}");
        inputs.push(b.storage_buffer::<T>(&name, 0, u32::from(slot), BufferAccess::ReadOnly));
    }
    let out_slot = u32::from(num_inputs);
    let output = b.storage_buffer::<T>("dst", 0, out_slot, BufferAccess::ReadWrite);

    let mut fields: Vec<(String, IrType)> = Vec::with_capacity((num_params as usize) + 4);
    fields.push(("len".to_owned(), IrType::Scalar(ScalarType::U32)));
    for p in 0..num_params {
        fields.push((format!("p{p}"), IrType::Scalar(T::SCALAR_TYPE)));
    }
    // Ensure deterministic 16-byte struct layout with at least 4 scalar fields when num_params == 0.
    if num_params == 0 {
        fields.push(("pad0".to_owned(), IrType::Scalar(ScalarType::U32)));
        fields.push(("pad1".to_owned(), IrType::Scalar(ScalarType::U32)));
        fields.push(("pad2".to_owned(), IrType::Scalar(ScalarType::U32)));
    }
    let field_refs: Vec<(&str, IrType)> = fields.iter().map(|(n, ty)| (n.as_str(), *ty)).collect();
    let params = b.uniform_buffer("params", 0, out_slot + 1, &field_refs);
    (inputs, output, params)
}

fn validate_synthesis_spec(spec: KernelSpecialization, require_pow2: bool) -> Result<(u32, u8)> {
    let wg_x = spec.workgroup_size.x;
    if wg_x == 0 || wg_x > MAX_WORKGROUP_INVOCATIONS || (require_pow2 && !wg_x.is_power_of_two()) {
        return Err(IrError::InvalidWorkgroupSize {
            x: wg_x,
            y: spec.workgroup_size.y,
            z: spec.workgroup_size.z,
            reason: if require_pow2 {
                "map-reduce workgroup_x must be a power of two in 1..=1024"
            } else {
                "fused elementwise workgroup_x must be in 1..=1024"
            },
        });
    }
    let ept = spec.elements_per_thread.clamp(1, 8);
    Ok((wg_x, ept))
}

fn build_elementwise_module<T: IrScalar>(
    entry_point: &str,
    num_inputs: u16,
    num_params: u16,
    spec: KernelSpecialization,
    mut emit_body: impl FnMut(&mut ComputeBuilder, &FusedEvalContext<'_>) -> TypedValue<T>,
) -> Result<ComputeModule> {
    let (wg_x, ept) = validate_synthesis_spec(spec, false)?;
    let mut b = ComputeBuilder::new(entry_point, spec.workgroup_size);
    let (inputs, output, params) = declare_fused_bindings::<T>(&mut b, num_inputs, num_params);
    let len = b.load_uniform::<u32>(params, 0);

    if ept == 1 {
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let oob = b.compare(CompareOp::Ge, gid, len);
        b.if_then(oob, |b| {
            b.ret();
        });
        let ctx = FusedEvalContext {
            inputs: &inputs,
            params: Some(params),
            index: gid,
        };
        let val = emit_body(&mut b, &ctx);
        b.store_storage(output, gid, val);
    } else {
        // Coalesced unrolling: adjacent threads access adjacent cache lines on every step `k`.
        let wid = b.builtin(BuiltinId::WorkgroupIdX);
        let lid = b.builtin(BuiltinId::LocalIdX);
        let tile = b.const_u32(wg_x.saturating_mul(u32::from(ept)));
        let base_wg = b.mul(wid, tile);
        let thread_base = b.add(base_wg, lid);

        for k in 0..u32::from(ept) {
            let idx = if k == 0 {
                thread_base
            } else {
                let off = b.const_u32(k.saturating_mul(wg_x));
                b.add(thread_base, off)
            };
            let in_bounds = b.compare(CompareOp::Lt, idx, len);
            b.if_then(in_bounds, |b| {
                let ctx = FusedEvalContext {
                    inputs: &inputs,
                    params: Some(params),
                    index: idx,
                };
                let val = emit_body(b, &ctx);
                b.store_storage(output, idx, val);
            });
        }
    }
    b.build()
}

fn build_map_reduce_module<T: IrScalar>(
    entry_point: &str,
    op: ReduceOp,
    num_inputs: u16,
    num_params: u16,
    spec: KernelSpecialization,
    mut emit_body: impl FnMut(&mut ComputeBuilder, &FusedEvalContext<'_>) -> TypedValue<T>,
) -> Result<ComputeModule> {
    let (wg_x, ept) = validate_synthesis_spec(spec, true)?;
    let mut b = ComputeBuilder::new(entry_point, spec.workgroup_size);
    let (inputs, partials, params) = declare_fused_bindings::<T>(&mut b, num_inputs, num_params);
    let smem = b.shared_array::<T>("smem", wg_x);

    let lid = b.builtin(BuiltinId::LocalIdX);
    let wid = b.builtin(BuiltinId::WorkgroupIdX);
    let len = b.load_uniform::<u32>(params, 0);

    let identity = emit_reduce_identity::<T>(&mut b, op);
    let acc_var = b.declare_var(identity);
    let combine = op.binary_op();

    if ept == 1 {
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let in_bounds = b.compare(CompareOp::Lt, gid, len);
        b.if_then(in_bounds, |b| {
            let ctx = FusedEvalContext {
                inputs: &inputs,
                params: Some(params),
                index: gid,
            };
            let v = emit_body(b, &ctx);
            b.store_var(acc_var, v);
        });
    } else {
        let tile = b.const_u32(wg_x.saturating_mul(u32::from(ept)));
        let base_wg = b.mul(wid, tile);
        let thread_base = b.add(base_wg, lid);
        for k in 0..u32::from(ept) {
            let idx = if k == 0 {
                thread_base
            } else {
                let off = b.const_u32(k.saturating_mul(wg_x));
                b.add(thread_base, off)
            };
            let in_bounds = b.compare(CompareOp::Lt, idx, len);
            b.if_then(in_bounds, |b| {
                let ctx = FusedEvalContext {
                    inputs: &inputs,
                    params: Some(params),
                    index: idx,
                };
                let v = emit_body(b, &ctx);
                let cur = b.load_var::<T>(acc_var);
                let next = b.binary(combine, cur, v);
                b.store_var(acc_var, next);
            });
        }
    }

    let local_val = b.load_var::<T>(acc_var);
    b.store_shared(smem, lid, local_val);
    b.workgroup_barrier();

    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let init_stride = b.const_u32(wg_x / 2);
    let stride_var = b.declare_var(init_stride);

    b.loop_block(|b| {
        let stride = b.load_var::<u32>(stride_var);
        let done = b.compare(CompareOp::Eq, stride, zero_u);
        b.break_if(done);

        let active = b.compare(CompareOp::Lt, lid, stride);
        b.if_then(active, |b| {
            let partner_idx = b.add(lid, stride);
            let lhs = b.load_shared::<T>(smem, lid);
            let rhs = b.load_shared::<T>(smem, partner_idx);
            let merged = b.binary(combine, lhs, rhs);
            b.store_shared(smem, lid, merged);
        });
        b.workgroup_barrier();

        let next_stride = b.binary(BinaryOp::Shr, stride, one_u);
        b.store_var(stride_var, next_stride);
    });

    let is_leader = b.compare(CompareOp::Eq, lid, zero_u);
    b.if_then(is_leader, |b| {
        let total = b.load_shared::<T>(smem, zero_u);
        b.store_storage(partials, wid, total);
    });

    b.build()
}

fn validate_resource_counts(
    req_inputs: u16,
    req_params: u16,
    num_inputs: u16,
    num_params: u16,
) -> Result<()> {
    if req_inputs > num_inputs {
        return Err(IrError::InvalidResourceRef {
            inst_index: 0,
            kind: "binding",
            handle: u32::from(req_inputs.saturating_sub(1)),
        });
    }
    if req_params > num_params {
        return Err(IrError::InvalidResourceRef {
            inst_index: 0,
            kind: "uniform field",
            handle: u32::from(req_params.saturating_sub(1)),
        });
    }
    Ok(())
}

/// Synthesize a single-pass fused elementwise [`ComputeModule`] from a zero-sized
/// monomorphized [`IrExpr<T>`] tree.
///
/// # Errors
/// Returns [`IrError`] if `entry_point`, `spec`, required input/parameter counts,
/// or the emitted IR fails validation.
pub fn synthesize_fused_elementwise<T: IrScalar, E: IrExpr<T>>(
    entry_point: &str,
    expr: E,
    num_inputs: u16,
    num_params: u16,
    spec: KernelSpecialization,
) -> Result<ComputeModule> {
    validate_resource_counts(
        expr.required_inputs(),
        expr.required_params(),
        num_inputs,
        num_params,
    )?;
    build_elementwise_module::<T>(entry_point, num_inputs, num_params, spec, |b, ctx| {
        expr.emit(b, ctx)
    })
}

/// Synthesize a single-pass fused map-reduce [`ComputeModule`] from a zero-sized
/// monomorphized [`IrExpr<T>`] tree and shared-memory parallel tree reduction.
///
/// # Errors
/// Returns [`IrError`] if `entry_point`, `spec` (power-of-two workgroup), required
/// input/parameter counts, or IR fails validation.
pub fn synthesize_fused_map_reduce<T: IrScalar, E: IrExpr<T>>(
    entry_point: &str,
    expr: E,
    op: ReduceOp,
    num_inputs: u16,
    num_params: u16,
    spec: KernelSpecialization,
) -> Result<ComputeModule> {
    validate_resource_counts(
        expr.required_inputs(),
        expr.required_params(),
        num_inputs,
        num_params,
    )?;
    build_map_reduce_module::<T>(entry_point, op, num_inputs, num_params, spec, |b, ctx| {
        expr.emit(b, ctx)
    })
}

/// Synthesize a single-pass fused elementwise [`ComputeModule`] from an
/// arena-backed [`FusedExprGraph<T>`] (applying CSE, folding, and FMA contraction).
///
/// # Errors
/// Returns [`IrError`] if `root` is out of range, `spec` is invalid, required
/// input/parameter counts exceed declared bindings, or IR fails validation.
pub fn synthesize_fused_graph_elementwise<T: IrScalar>(
    entry_point: &str,
    graph: &FusedExprGraph<T>,
    root: ExprNodeId,
    num_inputs: u16,
    num_params: u16,
    spec: KernelSpecialization,
) -> Result<ComputeModule> {
    if (root.0 as usize) >= graph.len() {
        return Err(IrError::InvalidValueRef {
            inst_index: 0,
            value_id: u32::from(root.0),
        });
    }
    let (req_in, req_params) = graph.required_inputs_and_params(root);
    validate_resource_counts(req_in, req_params, num_inputs, num_params)?;
    build_elementwise_module::<T>(entry_point, num_inputs, num_params, spec, |b, ctx| {
        graph.emit_dag(b, ctx, root)
    })
}

/// Synthesize a single-pass fused map-reduce [`ComputeModule`] from an
/// arena-backed [`FusedExprGraph<T>`] and shared-memory parallel tree reduction.
///
/// # Errors
/// Returns [`IrError`] if `root` is out of range, `spec` is invalid, required
/// input/parameter counts exceed declared bindings, or IR fails validation.
pub fn synthesize_fused_graph_map_reduce<T: IrScalar>(
    entry_point: &str,
    graph: &FusedExprGraph<T>,
    root: ExprNodeId,
    op: ReduceOp,
    num_inputs: u16,
    num_params: u16,
    spec: KernelSpecialization,
) -> Result<ComputeModule> {
    if (root.0 as usize) >= graph.len() {
        return Err(IrError::InvalidValueRef {
            inst_index: 0,
            value_id: u32::from(root.0),
        });
    }
    let (req_in, req_params) = graph.required_inputs_and_params(root);
    validate_resource_counts(req_in, req_params, num_inputs, num_params)?;
    build_map_reduce_module::<T>(entry_point, op, num_inputs, num_params, spec, |b, ctx| {
        graph.emit_dag(b, ctx, root)
    })
}
