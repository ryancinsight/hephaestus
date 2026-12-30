//! Flat, index-addressed compute-only SSA IR (`ComputeModule`) and type-safe
//! zero-cost builder (`ComputeBuilder`).

use core::ops::Range;

use crate::arena::{IrStringTable, StrRef};
use crate::error::Result;
use crate::scalar::{IrScalar, IrType, ScalarType, TypedValue, ValueId};
use crate::validate::{IrCapabilities, IrModuleHash, ModuleMetrics, validate_module};

/// Compact 2-byte handle to a resource binding (storage or uniform buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct BindingId(pub u16);

/// Compact 2-byte handle to a workgroup shared-memory array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct SharedId(pub u16);

/// Compact 2-byte handle to a function-local mutable variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct VarId(pub u16);

/// 3-D compute workgroup dimensions (`@workgroup_size(x, y, z)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkgroupSize {
    /// Threads along local X axis (`>= 1`).
    pub x: u32,
    /// Threads along local Y axis (`>= 1`).
    pub y: u32,
    /// Threads along local Z axis (`>= 1`).
    pub z: u32,
}

impl WorkgroupSize {
    /// 1-D workgroup `(x, 1, 1)`.
    #[inline]
    #[must_use]
    pub const fn new_1d(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// 2-D workgroup `(x, y, 1)`.
    #[inline]
    #[must_use]
    pub const fn new_2d(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }

    /// 3-D workgroup `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn new_3d(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Total invocations per workgroup (`x * y * z`), checked for overflow.
    #[inline]
    #[must_use]
    pub const fn total_invocations(self) -> Option<u32> {
        match self.x.checked_mul(self.y) {
            Some(xy) => xy.checked_mul(self.z),
            None => None,
        }
    }
}

/// Access qualifier for a storage buffer binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BufferAccess {
    /// Read-only storage buffer (`var<storage, read>`, `StructuredBuffer`, `device const T*`, `NonWritable`).
    ReadOnly = 0,
    /// Read-write storage buffer (`var<storage, read_write>`, `RWStructuredBuffer`, `device T*`).
    ReadWrite = 1,
}

/// One field inside a uniform parameter block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UniformField {
    /// Interned field name resolved via [`ComputeModule::str`].
    pub name: StrRef,
    /// Field scalar or vector type.
    pub ty: IrType,
    /// Byte offset inside the uniform struct (natural alignment).
    pub offset: u32,
}

/// Kind of resource attached to a descriptor slot `(group, binding)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    /// Typed contiguous storage array `array<elem_type>`.
    Storage {
        /// Element scalar or vector type.
        elem_type: IrType,
        /// Read-only or read-write access.
        access: BufferAccess,
    },
    /// Struct uniform block whose fields live in `ComputeModule::uniform_fields[field_start..field_end]`.
    Uniform {
        /// Start index in `uniform_fields`.
        field_start: u32,
        /// Number of fields in this uniform block.
        field_count: u16,
        /// Total padded struct byte size (multiple of 16).
        byte_size: u32,
    },
}

/// A resource binding declared by a compute kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BindingDecl {
    /// Interned identifier resolved via [`ComputeModule::str`].
    pub name: StrRef,
    /// Bind group / descriptor set index.
    pub group: u32,
    /// Binding slot index within `group`.
    pub binding: u32,
    /// Storage buffer or uniform struct descriptor.
    pub kind: BindingKind,
}

/// Workgroup-shared fixed-length array declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedDecl {
    /// Interned identifier resolved via [`ComputeModule::str`].
    pub name: StrRef,
    /// Element scalar type.
    pub elem_type: ScalarType,
    /// Compile-time element count (`>= 1`).
    pub len: u32,
}

/// Function-local mutable variable declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VarDecl {
    /// Variable value type.
    pub ty: IrType,
}

/// Built-in compute thread/workgroup coordinate scalars (all `u32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BuiltinId {
    /// `global_invocation_id.x`
    GlobalIdX = 0,
    /// `global_invocation_id.y`
    GlobalIdY = 1,
    /// `global_invocation_id.z`
    GlobalIdZ = 2,
    /// `local_invocation_id.x`
    LocalIdX = 3,
    /// `local_invocation_id.y`
    LocalIdY = 4,
    /// `local_invocation_id.z`
    LocalIdZ = 5,
    /// `workgroup_id.x`
    WorkgroupIdX = 6,
    /// `workgroup_id.y`
    WorkgroupIdY = 7,
    /// `workgroup_id.z`
    WorkgroupIdZ = 8,
    /// `num_workgroups.x`
    NumWorkgroupsX = 9,
    /// `num_workgroups.y`
    NumWorkgroupsY = 10,
    /// `num_workgroups.z`
    NumWorkgroupsZ = 11,
    /// Linear thread index within workgroup (`local_invocation_index`).
    LocalIndex = 12,
}

/// Binary arithmetic, bitwise, or min/max operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinaryOp {
    /// `a + b`
    Add = 0,
    /// `a - b`
    Sub = 1,
    /// `a * b`
    Mul = 2,
    /// `a / b`
    Div = 3,
    /// `a % b`
    Rem = 4,
    /// `a & b` (integer)
    BitAnd = 5,
    /// `a | b` (integer)
    BitOr = 6,
    /// `a ^ b` (integer)
    BitXor = 7,
    /// `a << b` (integer)
    Shl = 8,
    /// `a >> b` (integer, logical for `u32`, arithmetic for `i32`)
    Shr = 9,
    /// `min(a, b)`
    Min = 10,
    /// `max(a, b)`
    Max = 11,
}

/// Unary arithmetic, logical, and transcendental math operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnaryOp {
    /// Numeric negation `-x` (signed int or float).
    Neg = 0,
    /// Logical `!x` (bool) or bitwise `~x` (integer).
    Not = 1,
    /// Absolute value `abs(x)` (signed int or float).
    Abs = 2,
    /// Square root `sqrt(x)` (float).
    Sqrt = 3,
    /// Reciprocal square root `1 / sqrt(x)` (float).
    Rsqrt = 4,
    /// Natural exponential `exp(x)` (float).
    Exp = 5,
    /// Base-2 exponential `exp2(x)` (float).
    Exp2 = 6,
    /// Natural logarithm `ln(x)` (float).
    Ln = 7,
    /// Base-2 logarithm `log2(x)` (float).
    Log2 = 8,
    /// Sine `sin(x)` (float).
    Sin = 9,
    /// Cosine `cos(x)` (float).
    Cos = 10,
    /// Tangent `tan(x)` (float).
    Tan = 11,
    /// Hyperbolic tangent `tanh(x)` (float).
    Tanh = 12,
    /// Floor `floor(x)` (float).
    Floor = 13,
    /// Ceiling `ceil(x)` (float).
    Ceil = 14,
    /// Nearest integer `round(x)` (float).
    Round = 15,
    /// Truncate toward zero `trunc(x)` (float).
    Trunc = 16,
    /// Fractional part `x - floor(x)` (float).
    Fract = 17,
}

/// Comparison operations yielding `ScalarType::Bool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CompareOp {
    /// `a == b`
    Eq = 0,
    /// `a != b`
    Ne = 1,
    /// `a < b`
    Lt = 2,
    /// `a <= b`
    Le = 3,
    /// `a > b`
    Gt = 4,
    /// `a >= b`
    Ge = 5,
}

/// Logical binary operations over `ScalarType::Bool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LogicalOp {
    /// `a && b`
    And = 0,
    /// `a || b`
    Or = 1,
}

/// Flat compute IR instruction (POD `Copy` enum; zero per-instruction heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Inst {
    /// Boolean constant.
    ConstBool {
        /// Destination SSA value.
        dst: ValueId,
        /// Constant value.
        val: bool,
    },
    /// Signed 32-bit integer constant.
    ConstI32 {
        /// Destination SSA value.
        dst: ValueId,
        /// Constant value.
        val: i32,
    },
    /// Unsigned 32-bit integer constant.
    ConstU32 {
        /// Destination SSA value.
        dst: ValueId,
        /// Constant value.
        val: u32,
    },
    /// Single-precision float constant stored as IEEE-754 bit pattern.
    ConstF32 {
        /// Destination SSA value.
        dst: ValueId,
        /// `f32::to_bits()` representation.
        bits: u32,
    },
    /// Double-precision float constant stored as IEEE-754 bit pattern.
    ConstF64 {
        /// Destination SSA value.
        dst: ValueId,
        /// `f64::to_bits()` representation.
        bits: u64,
    },
    /// Read a compute built-in coordinate (`u32`).
    Builtin {
        /// Destination SSA value (`u32`).
        dst: ValueId,
        /// Built-in selector.
        builtin: BuiltinId,
    },
    /// Load element `binding[index]` from a storage buffer.
    LoadStorage {
        /// Destination SSA value.
        dst: ValueId,
        /// Storage buffer binding handle.
        binding: BindingId,
        /// Element index (`u32` or `i32`).
        index: ValueId,
    },
    /// Store `value` into `binding[index]` of a `ReadWrite` storage buffer.
    StoreStorage {
        /// Writable storage buffer binding handle.
        binding: BindingId,
        /// Element index (`u32` or `i32`).
        index: ValueId,
        /// Value to store.
        value: ValueId,
    },
    /// Load field `field` from a uniform buffer binding.
    LoadUniform {
        /// Destination SSA value.
        dst: ValueId,
        /// Uniform buffer binding handle.
        binding: BindingId,
        /// Field index inside the uniform struct.
        field: u16,
    },
    /// Load element `shared[index]` from a workgroup shared-memory array.
    LoadShared {
        /// Destination SSA value.
        dst: ValueId,
        /// Shared array handle.
        shared: SharedId,
        /// Element index (`u32` or `i32`).
        index: ValueId,
    },
    /// Store `value` into `shared[index]` of a workgroup shared-memory array.
    StoreShared {
        /// Shared array handle.
        shared: SharedId,
        /// Element index (`u32` or `i32`).
        index: ValueId,
        /// Value to store.
        value: ValueId,
    },
    /// Initialize a declared local mutable variable with `init`.
    StoreVar {
        /// Local variable handle.
        var: VarId,
        /// Value written into `var`.
        value: ValueId,
    },
    /// Read the current value of a local mutable variable.
    LoadVar {
        /// Destination SSA value.
        dst: ValueId,
        /// Local variable handle.
        var: VarId,
    },
    /// Binary arithmetic, bitwise, or min/max operation.
    Binary {
        /// Destination SSA value.
        dst: ValueId,
        /// Operator.
        op: BinaryOp,
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// Unary arithmetic, logical, or math operation.
    Unary {
        /// Destination SSA value.
        dst: ValueId,
        /// Operator.
        op: UnaryOp,
        /// Operand.
        src: ValueId,
    },
    /// Fused multiply-add `a * b + c` (floating-point).
    Fma {
        /// Destination SSA value.
        dst: ValueId,
        /// Multiplicand `a`.
        a: ValueId,
        /// Multiplier `b`.
        b: ValueId,
        /// Addend `c`.
        c: ValueId,
    },
    /// Clamp `x` to `[lo, hi]`.
    Clamp {
        /// Destination SSA value.
        dst: ValueId,
        /// Input value.
        x: ValueId,
        /// Minimum bound.
        lo: ValueId,
        /// Maximum bound.
        hi: ValueId,
    },
    /// Branchless select: `if cond { on_true } else { on_false }`.
    Select {
        /// Destination SSA value.
        dst: ValueId,
        /// Boolean condition.
        cond: ValueId,
        /// Value selected when `cond` is `true`.
        on_true: ValueId,
        /// Value selected when `cond` is `false`.
        on_false: ValueId,
    },
    /// Comparison producing `ScalarType::Bool`.
    Compare {
        /// Destination SSA value (`bool`).
        dst: ValueId,
        /// Comparison operator.
        op: CompareOp,
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// Logical binary operation (`&&` or `||`) over `bool`.
    Logical {
        /// Destination SSA value (`bool`).
        dst: ValueId,
        /// Logical operator.
        op: LogicalOp,
        /// Left operand (`bool`).
        lhs: ValueId,
        /// Right operand (`bool`).
        rhs: ValueId,
    },
    /// Numeric type conversion (`i32 <-> u32 <-> f32 <-> f64 <-> f16`).
    Cast {
        /// Destination SSA value.
        dst: ValueId,
        /// Source value.
        src: ValueId,
        /// Target scalar type.
        to: ScalarType,
    },
    /// Reinterpret bit pattern across same-width scalar types (`f32 <-> u32`, `i32 <-> u32`).
    Bitcast {
        /// Destination SSA value.
        dst: ValueId,
        /// Source value.
        src: ValueId,
        /// Target scalar type (must have identical bit width to `src`).
        to: ScalarType,
    },
    /// Construct a 2/3/4-lane vector from scalar lanes.
    VecConstruct {
        /// Destination vector SSA value.
        dst: ValueId,
        /// Vector type (`Vec2`, `Vec3`, or `Vec4`).
        ty: IrType,
        /// Component scalar values (first `ty.lanes()` entries are used).
        elems: [ValueId; 4],
    },
    /// Extract a scalar lane (`0..lanes`) from a vector value.
    VecExtract {
        /// Destination scalar SSA value.
        dst: ValueId,
        /// Source vector value.
        vec: ValueId,
        /// Zero-based lane index.
        lane: u8,
    },
    /// Workgroup execution and shared-memory barrier.
    WorkgroupBarrier,
    /// Structured conditional start: executes following instructions while `cond` is true.
    If {
        /// Boolean condition.
        cond: ValueId,
    },
    /// Optional else branch of the innermost open [`Inst::If`].
    Else,
    /// End of the innermost open [`Inst::If`].
    EndIf,
    /// Structured counted loop `for (var = start; var < end; var += step)`.
    ForRange {
        /// Integer induction variable handle.
        var: VarId,
        /// Initial value (same integer type as `var`).
        start: ValueId,
        /// Exclusive upper bound (same integer type as `var`).
        end: ValueId,
        /// Positive increment per iteration (same integer type as `var`).
        step: ValueId,
    },
    /// End of the innermost open [`Inst::ForRange`].
    EndFor,
    /// Structured general loop start (exited via [`Inst::BreakIf`]).
    Loop,
    /// Break out of the innermost [`Inst::Loop`] when `cond` is true.
    BreakIf {
        /// Boolean exit condition.
        cond: ValueId,
    },
    /// End of the innermost open [`Inst::Loop`].
    EndLoop,
    /// Return immediately from the compute entry point.
    Return,
}

/// Complete, immutable, arena-backed compute shader IR module.
///
/// All symbol strings live in one 64-byte-aligned [`IrStringTable`] backed by
/// `mnemosyne-arena`; all instructions, values, bindings, and variables live in
/// flat contiguous slices for cache-friendly validation and single-pass lowering.
#[derive(Clone, Debug)]
pub struct ComputeModule {
    pub(crate) entry_point: StrRef,
    pub(crate) workgroup_size: WorkgroupSize,
    pub(crate) strings: IrStringTable,
    pub(crate) bindings: Vec<BindingDecl>,
    pub(crate) uniform_fields: Vec<UniformField>,
    pub(crate) shared: Vec<SharedDecl>,
    pub(crate) vars: Vec<VarDecl>,
    pub(crate) value_types: Vec<IrType>,
    pub(crate) insts: Vec<Inst>,
    pub(crate) capabilities: IrCapabilities,
    pub(crate) metrics: ModuleMetrics,
    pub(crate) content_hash: IrModuleHash,
}

impl ComputeModule {
    /// Entry-point function name (zero-copy slice into `mnemosyne-arena` string table).
    #[inline]
    #[must_use]
    pub fn entry_point(&self) -> &str {
        self.strings.get(self.entry_point)
    }

    /// Workgroup dimensions `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn workgroup_size(&self) -> WorkgroupSize {
        self.workgroup_size
    }

    /// Borrow an interned identifier string with zero allocation.
    #[inline]
    #[must_use]
    pub fn str(&self, r: StrRef) -> &str {
        self.strings.get(r)
    }

    /// Resource bindings declared by this kernel.
    #[inline]
    #[must_use]
    pub fn bindings(&self) -> &[BindingDecl] {
        &self.bindings
    }

    /// Uniform struct fields for a uniform binding.
    #[inline]
    #[must_use]
    pub fn uniform_fields(&self, binding: BindingId) -> &[UniformField] {
        match self.bindings.get(binding.0 as usize).map(|b| b.kind) {
            Some(BindingKind::Uniform {
                field_start,
                field_count,
                ..
            }) => {
                let start = field_start as usize;
                let end = start + (field_count as usize);
                &self.uniform_fields[start..end]
            }
            _ => &[],
        }
    }

    /// Workgroup shared-memory arrays declared by this kernel.
    #[inline]
    #[must_use]
    pub fn shared_arrays(&self) -> &[SharedDecl] {
        &self.shared
    }

    /// Function-local mutable variables declared by this kernel.
    #[inline]
    #[must_use]
    pub fn vars(&self) -> &[VarDecl] {
        &self.vars
    }

    /// Value type of SSA value `id`.
    #[inline]
    #[must_use]
    pub fn value_type(&self, id: ValueId) -> IrType {
        self.value_types[id.0 as usize]
    }

    /// Number of SSA values produced in this module.
    #[inline]
    #[must_use]
    pub fn value_count(&self) -> usize {
        self.value_types.len()
    }

    /// Flat instruction stream in execution order.
    #[inline]
    #[must_use]
    pub fn instructions(&self) -> &[Inst] {
        &self.insts
    }

    /// Inferred hardware/language capabilities required by this kernel.
    #[inline]
    #[must_use]
    pub const fn capabilities(&self) -> IrCapabilities {
        self.capabilities
    }

    /// Static module metrics computed during validation.
    #[inline]
    #[must_use]
    pub const fn metrics(&self) -> ModuleMetrics {
        self.metrics
    }

    /// Deterministic 128-bit content hash for zero-copy cache lookups.
    #[inline]
    #[must_use]
    pub const fn content_hash(&self) -> IrModuleHash {
        self.content_hash
    }

    /// Range of uniform fields for `binding` if it is a uniform block.
    #[inline]
    #[must_use]
    pub(crate) fn uniform_field_range(&self, binding: BindingId) -> Option<Range<usize>> {
        match self.bindings.get(binding.0 as usize).map(|b| b.kind) {
            Some(BindingKind::Uniform {
                field_start,
                field_count,
                ..
            }) => {
                let start = field_start as usize;
                Some(start..start + (field_count as usize))
            }
            _ => None,
        }
    }
}

/// Ergonomic builder for constructing and validating a [`ComputeModule`].
///
/// Supports both compile-time typed [`TypedValue<T>`] methods (zero-cost
/// `PhantomData<T>` handles) and untyped [`ValueId`] methods for dynamic IR
/// generators.
pub struct ComputeBuilder {
    entry_point: StrRef,
    workgroup_size: WorkgroupSize,
    strings: IrStringTable,
    bindings: Vec<BindingDecl>,
    uniform_fields: Vec<UniformField>,
    shared: Vec<SharedDecl>,
    vars: Vec<VarDecl>,
    value_types: Vec<IrType>,
    insts: Vec<Inst>,
}

impl ComputeBuilder {
    /// Start building a new compute module with `entry_point` and `workgroup_size`.
    #[must_use]
    pub fn new(entry_point: &str, workgroup_size: WorkgroupSize) -> Self {
        let mut strings = IrStringTable::with_capacity(256);
        let entry_ref = strings.push(entry_point);
        Self {
            entry_point: entry_ref,
            workgroup_size,
            strings,
            bindings: Vec::with_capacity(8),
            uniform_fields: Vec::with_capacity(16),
            shared: Vec::with_capacity(4),
            vars: Vec::with_capacity(8),
            value_types: Vec::with_capacity(64),
            insts: Vec::with_capacity(64),
        }
    }

    /// Reset this builder for a new kernel while retaining all arena/vector capacities.
    pub fn reset(&mut self, entry_point: &str, workgroup_size: WorkgroupSize) {
        self.strings.clear();
        self.entry_point = self.strings.push(entry_point);
        self.workgroup_size = workgroup_size;
        self.bindings.clear();
        self.uniform_fields.clear();
        self.shared.clear();
        self.vars.clear();
        self.value_types.clear();
        self.insts.clear();
    }

    /// Declare a storage buffer binding with scalar element type `T`.
    ///
    /// # Panics
    /// Panics if more than `u16::MAX` bindings are declared.
    pub fn storage_buffer<T: IrScalar>(
        &mut self,
        name: &str,
        group: u32,
        binding: u32,
        access: BufferAccess,
    ) -> BindingId {
        self.storage_buffer_ty(name, group, binding, IrType::Scalar(T::SCALAR_TYPE), access)
    }

    /// Declare a storage buffer binding with arbitrary scalar or vector [`IrType`].
    ///
    /// # Panics
    /// Panics if more than `u16::MAX` bindings are declared.
    pub fn storage_buffer_ty(
        &mut self,
        name: &str,
        group: u32,
        binding: u32,
        elem_type: IrType,
        access: BufferAccess,
    ) -> BindingId {
        let id = u16::try_from(self.bindings.len()).expect("too many bindings");
        let name_ref = self.strings.push(name);
        self.bindings.push(BindingDecl {
            name: name_ref,
            group,
            binding,
            kind: BindingKind::Storage { elem_type, access },
        });
        BindingId(id)
    }

    /// Declare a uniform buffer struct binding from `(field_name, field_type)` pairs.
    ///
    /// Field byte offsets follow natural std140/WGSL alignment and the total
    /// struct byte size is rounded up to a multiple of 16 bytes.
    ///
    /// # Panics
    /// Panics if field or binding counts exceed their integer limits.
    pub fn uniform_buffer(
        &mut self,
        name: &str,
        group: u32,
        binding: u32,
        fields: &[(&str, IrType)],
    ) -> BindingId {
        let id = u16::try_from(self.bindings.len()).expect("too many bindings");
        let name_ref = self.strings.push(name);
        let field_start = u32::try_from(self.uniform_fields.len()).expect("too many fields");
        let field_count = u16::try_from(fields.len()).expect("too many fields in uniform");
        let mut offset = 0u32;
        for &(fname, fty) in fields {
            let align = fty.alignment().max(4);
            offset = (offset + align - 1) & !(align - 1);
            let fname_ref = self.strings.push(fname);
            self.uniform_fields.push(UniformField {
                name: fname_ref,
                ty: fty,
                offset,
            });
            offset += fty.byte_size();
        }
        let byte_size = if offset == 0 { 16 } else { (offset + 15) & !15 };
        self.bindings.push(BindingDecl {
            name: name_ref,
            group,
            binding,
            kind: BindingKind::Uniform {
                field_start,
                field_count,
                byte_size,
            },
        });
        BindingId(id)
    }

    /// Declare a workgroup shared-memory array of `len` elements of scalar type `T`.
    ///
    /// # Panics
    /// Panics if more than `u16::MAX` shared arrays are declared.
    pub fn shared_array<T: IrScalar>(&mut self, name: &str, len: u32) -> SharedId {
        self.shared_array_ty(name, T::SCALAR_TYPE, len)
    }

    /// Declare a workgroup shared-memory array with runtime [`ScalarType`].
    ///
    /// # Panics
    /// Panics if more than `u16::MAX` shared arrays are declared.
    pub fn shared_array_ty(&mut self, name: &str, elem_type: ScalarType, len: u32) -> SharedId {
        let id = u16::try_from(self.shared.len()).expect("too many shared arrays");
        let name_ref = self.strings.push(name);
        self.shared.push(SharedDecl {
            name: name_ref,
            elem_type,
            len,
        });
        SharedId(id)
    }

    /// Declare a function-local mutable variable of type `ty` initialized to `init`.
    ///
    /// # Panics
    /// Panics if more than `u16::MAX` local variables are declared.
    pub fn declare_var_ty(&mut self, ty: IrType, init: ValueId) -> VarId {
        let id = u16::try_from(self.vars.len()).expect("too many local variables");
        self.vars.push(VarDecl { ty });
        let var = VarId(id);
        self.insts.push(Inst::StoreVar { var, value: init });
        var
    }

    /// Declare a function-local mutable variable of scalar type `T` initialized to `init`.
    pub fn declare_var<T: IrScalar>(&mut self, init: TypedValue<T>) -> VarId {
        self.declare_var_ty(IrType::Scalar(T::SCALAR_TYPE), init.raw())
    }

    /// Declare a zero-initialized local variable (e.g. for a `ForRange` induction counter
    /// or conditional accumulator). All targets deterministically zero-initialize every
    /// declared `VarId` at entry-point start.
    ///
    /// # Panics
    /// Panics if more than `u16::MAX` local variables are declared.
    pub fn alloc_var_ty(&mut self, ty: IrType) -> VarId {
        let id = u16::try_from(self.vars.len()).expect("too many local variables");
        self.vars.push(VarDecl { ty });
        VarId(id)
    }

    #[inline]
    fn alloc_value(&mut self, ty: IrType) -> ValueId {
        let id = u32::try_from(self.value_types.len()).expect("too many SSA values");
        self.value_types.push(ty);
        ValueId(id)
    }

    // ── Constants ────────────────────────────────────────────────────────────

    /// Emit a boolean constant.
    pub fn const_bool(&mut self, val: bool) -> TypedValue<bool> {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::Bool));
        self.insts.push(Inst::ConstBool { dst, val });
        TypedValue::from_raw(dst)
    }

    /// Emit an `i32` constant.
    pub fn const_i32(&mut self, val: i32) -> TypedValue<i32> {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::I32));
        self.insts.push(Inst::ConstI32 { dst, val });
        TypedValue::from_raw(dst)
    }

    /// Emit a `u32` constant.
    pub fn const_u32(&mut self, val: u32) -> TypedValue<u32> {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::U32));
        self.insts.push(Inst::ConstU32 { dst, val });
        TypedValue::from_raw(dst)
    }

    /// Emit an `f32` constant.
    pub fn const_f32(&mut self, val: f32) -> TypedValue<f32> {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::F32));
        self.insts.push(Inst::ConstF32 {
            dst,
            bits: val.to_bits(),
        });
        TypedValue::from_raw(dst)
    }

    /// Emit an `f64` constant.
    pub fn const_f64(&mut self, val: f64) -> TypedValue<f64> {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::F64));
        self.insts.push(Inst::ConstF64 {
            dst,
            bits: val.to_bits(),
        });
        TypedValue::from_raw(dst)
    }

    // ── Builtins ─────────────────────────────────────────────────────────────

    /// Read a built-in compute thread/workgroup coordinate (`u32`).
    pub fn builtin(&mut self, builtin: BuiltinId) -> TypedValue<u32> {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::U32));
        self.insts.push(Inst::Builtin { dst, builtin });
        TypedValue::from_raw(dst)
    }

    // ── Memory operations ────────────────────────────────────────────────────

    /// Load an element from storage buffer `binding` at `index`.
    pub fn load_storage_raw(&mut self, binding: BindingId, index: ValueId) -> ValueId {
        let ty = match self.bindings.get(binding.0 as usize).map(|b| b.kind) {
            Some(BindingKind::Storage { elem_type, .. }) => elem_type,
            _ => IrType::Scalar(ScalarType::F32),
        };
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::LoadStorage {
            dst,
            binding,
            index,
        });
        dst
    }

    /// Load a typed scalar element `T` from storage buffer `binding` at `index`.
    pub fn load_storage<T: IrScalar>(
        &mut self,
        binding: BindingId,
        index: TypedValue<u32>,
    ) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::LoadStorage {
            dst,
            binding,
            index: index.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Store `value` into writable storage buffer `binding` at `index`.
    pub fn store_storage_raw(&mut self, binding: BindingId, index: ValueId, value: ValueId) {
        self.insts.push(Inst::StoreStorage {
            binding,
            index,
            value,
        });
    }

    /// Store a typed scalar `value` into writable storage buffer `binding` at `index`.
    pub fn store_storage<T: IrScalar>(
        &mut self,
        binding: BindingId,
        index: TypedValue<u32>,
        value: TypedValue<T>,
    ) {
        self.insts.push(Inst::StoreStorage {
            binding,
            index: index.raw(),
            value: value.raw(),
        });
    }

    /// Load field `field` from uniform buffer `binding` (untyped).
    pub fn load_uniform_raw(&mut self, binding: BindingId, field: u16) -> ValueId {
        let ty = match self.bindings.get(binding.0 as usize).map(|b| b.kind) {
            Some(BindingKind::Uniform {
                field_start,
                field_count,
                ..
            }) if field < field_count => {
                self.uniform_fields[field_start as usize + field as usize].ty
            }
            _ => IrType::Scalar(ScalarType::U32),
        };
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::LoadUniform {
            dst,
            binding,
            field,
        });
        dst
    }

    /// Load typed scalar field `field` from uniform buffer `binding`.
    pub fn load_uniform<T: IrScalar>(&mut self, binding: BindingId, field: u16) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::LoadUniform {
            dst,
            binding,
            field,
        });
        TypedValue::from_raw(dst)
    }

    /// Load element `shared[index]` from workgroup shared memory.
    pub fn load_shared_raw(&mut self, shared: SharedId, index: ValueId) -> ValueId {
        let ty = self
            .shared
            .get(shared.0 as usize)
            .map_or(IrType::Scalar(ScalarType::F32), |s| {
                IrType::Scalar(s.elem_type)
            });
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::LoadShared { dst, shared, index });
        dst
    }

    /// Load typed scalar element `shared[index]` from workgroup shared memory.
    pub fn load_shared<T: IrScalar>(
        &mut self,
        shared: SharedId,
        index: TypedValue<u32>,
    ) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::LoadShared {
            dst,
            shared,
            index: index.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Store `value` into workgroup shared memory `shared[index]`.
    pub fn store_shared_raw(&mut self, shared: SharedId, index: ValueId, value: ValueId) {
        self.insts.push(Inst::StoreShared {
            shared,
            index,
            value,
        });
    }

    /// Store typed scalar `value` into workgroup shared memory `shared[index]`.
    pub fn store_shared<T: IrScalar>(
        &mut self,
        shared: SharedId,
        index: TypedValue<u32>,
        value: TypedValue<T>,
    ) {
        self.insts.push(Inst::StoreShared {
            shared,
            index: index.raw(),
            value: value.raw(),
        });
    }

    /// Load current value of local variable `var`.
    pub fn load_var_raw(&mut self, var: VarId) -> ValueId {
        let ty = self
            .vars
            .get(var.0 as usize)
            .map_or(IrType::Scalar(ScalarType::U32), |v| v.ty);
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::LoadVar { dst, var });
        dst
    }

    /// Load typed scalar value of local variable `var`.
    pub fn load_var<T: IrScalar>(&mut self, var: VarId) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::LoadVar { dst, var });
        TypedValue::from_raw(dst)
    }

    /// Write `value` into local variable `var`.
    pub fn store_var_raw(&mut self, var: VarId, value: ValueId) {
        self.insts.push(Inst::StoreVar { var, value });
    }

    /// Write typed scalar `value` into local variable `var`.
    pub fn store_var<T: IrScalar>(&mut self, var: VarId, value: TypedValue<T>) {
        self.insts.push(Inst::StoreVar {
            var,
            value: value.raw(),
        });
    }

    // ── Arithmetic, math, comparisons, casts ─────────────────────────────────

    /// Emit a binary operation (untyped).
    pub fn binary_raw(&mut self, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self
            .value_types
            .get(lhs.0 as usize)
            .copied()
            .unwrap_or(IrType::Scalar(ScalarType::F32));
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::Binary { dst, op, lhs, rhs });
        dst
    }

    /// Emit a compile-time type-checked binary operation over `T`.
    pub fn binary<T: IrScalar>(
        &mut self,
        op: BinaryOp,
        lhs: TypedValue<T>,
        rhs: TypedValue<T>,
    ) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::Binary {
            dst,
            op,
            lhs: lhs.raw(),
            rhs: rhs.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Shorthand for `binary(BinaryOp::Add, lhs, rhs)`.
    pub fn add<T: IrScalar>(&mut self, lhs: TypedValue<T>, rhs: TypedValue<T>) -> TypedValue<T> {
        self.binary(BinaryOp::Add, lhs, rhs)
    }

    /// Shorthand for `binary(BinaryOp::Sub, lhs, rhs)`.
    pub fn sub<T: IrScalar>(&mut self, lhs: TypedValue<T>, rhs: TypedValue<T>) -> TypedValue<T> {
        self.binary(BinaryOp::Sub, lhs, rhs)
    }

    /// Shorthand for `binary(BinaryOp::Mul, lhs, rhs)`.
    pub fn mul<T: IrScalar>(&mut self, lhs: TypedValue<T>, rhs: TypedValue<T>) -> TypedValue<T> {
        self.binary(BinaryOp::Mul, lhs, rhs)
    }

    /// Shorthand for `binary(BinaryOp::Div, lhs, rhs)`.
    pub fn div<T: IrScalar>(&mut self, lhs: TypedValue<T>, rhs: TypedValue<T>) -> TypedValue<T> {
        self.binary(BinaryOp::Div, lhs, rhs)
    }

    /// Emit a unary operation (untyped).
    pub fn unary_raw(&mut self, op: UnaryOp, src: ValueId) -> ValueId {
        let ty = self
            .value_types
            .get(src.0 as usize)
            .copied()
            .unwrap_or(IrType::Scalar(ScalarType::F32));
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::Unary { dst, op, src });
        dst
    }

    /// Emit a compile-time type-checked unary operation over `T`.
    pub fn unary<T: IrScalar>(&mut self, op: UnaryOp, src: TypedValue<T>) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::Unary {
            dst,
            op,
            src: src.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Emit fused multiply-add `a * b + c` (untyped).
    pub fn fma_raw(&mut self, a: ValueId, b: ValueId, c: ValueId) -> ValueId {
        let ty = self
            .value_types
            .get(a.0 as usize)
            .copied()
            .unwrap_or(IrType::Scalar(ScalarType::F32));
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::Fma { dst, a, b, c });
        dst
    }

    /// Emit compile-time type-checked fused multiply-add `a * b + c`.
    pub fn fma<T: IrScalar>(
        &mut self,
        a: TypedValue<T>,
        b: TypedValue<T>,
        c: TypedValue<T>,
    ) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::Fma {
            dst,
            a: a.raw(),
            b: b.raw(),
            c: c.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Clamp `x` to `[lo, hi]` (typed).
    pub fn clamp<T: IrScalar>(
        &mut self,
        x: TypedValue<T>,
        lo: TypedValue<T>,
        hi: TypedValue<T>,
    ) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::Clamp {
            dst,
            x: x.raw(),
            lo: lo.raw(),
            hi: hi.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Branchless select `if cond { on_true } else { on_false }` (untyped; supports scalars and vectors).
    pub fn select_raw(&mut self, cond: ValueId, on_true: ValueId, on_false: ValueId) -> ValueId {
        let ty = self
            .value_types
            .get(on_true.0 as usize)
            .copied()
            .unwrap_or(IrType::Scalar(ScalarType::F32));
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::Select {
            dst,
            cond,
            on_true,
            on_false,
        });
        dst
    }

    /// Branchless select `if cond { on_true } else { on_false }` (typed).
    pub fn select<T: IrScalar>(
        &mut self,
        cond: TypedValue<bool>,
        on_true: TypedValue<T>,
        on_false: TypedValue<T>,
    ) -> TypedValue<T> {
        let dst = self.alloc_value(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::Select {
            dst,
            cond: cond.raw(),
            on_true: on_true.raw(),
            on_false: on_false.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Compare two values (untyped) producing a `bool` SSA value.
    pub fn compare_raw(&mut self, op: CompareOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::Bool));
        self.insts.push(Inst::Compare { dst, op, lhs, rhs });
        dst
    }

    /// Compare two typed values producing `TypedValue<bool>`.
    pub fn compare<T: IrScalar>(
        &mut self,
        op: CompareOp,
        lhs: TypedValue<T>,
        rhs: TypedValue<T>,
    ) -> TypedValue<bool> {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::Bool));
        self.insts.push(Inst::Compare {
            dst,
            op,
            lhs: lhs.raw(),
            rhs: rhs.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Logical binary operation (`&&` or `||`) over `bool`.
    pub fn logical(
        &mut self,
        op: LogicalOp,
        lhs: TypedValue<bool>,
        rhs: TypedValue<bool>,
    ) -> TypedValue<bool> {
        let dst = self.alloc_value(IrType::Scalar(ScalarType::Bool));
        self.insts.push(Inst::Logical {
            dst,
            op,
            lhs: lhs.raw(),
            rhs: rhs.raw(),
        });
        TypedValue::from_raw(dst)
    }

    /// Cast scalar value `src` to scalar type `Dst`.
    pub fn cast<Src: IrScalar, Dst: IrScalar>(&mut self, src: TypedValue<Src>) -> TypedValue<Dst> {
        let dst = self.alloc_value(IrType::Scalar(Dst::SCALAR_TYPE));
        self.insts.push(Inst::Cast {
            dst,
            src: src.raw(),
            to: Dst::SCALAR_TYPE,
        });
        TypedValue::from_raw(dst)
    }

    /// Untyped scalar cast.
    pub fn cast_raw(&mut self, src: ValueId, to: ScalarType) -> ValueId {
        let dst = self.alloc_value(IrType::Scalar(to));
        self.insts.push(Inst::Cast { dst, src, to });
        dst
    }

    /// Reinterpret bit pattern from `Src` to same-width `Dst`.
    pub fn bitcast<Src: IrScalar, Dst: IrScalar>(
        &mut self,
        src: TypedValue<Src>,
    ) -> TypedValue<Dst> {
        let dst = self.alloc_value(IrType::Scalar(Dst::SCALAR_TYPE));
        self.insts.push(Inst::Bitcast {
            dst,
            src: src.raw(),
            to: Dst::SCALAR_TYPE,
        });
        TypedValue::from_raw(dst)
    }

    /// Construct a vector value of type `ty` (`Vec2`, `Vec3`, or `Vec4`) from scalar lanes.
    pub fn vec_construct(&mut self, ty: IrType, elems: &[ValueId]) -> ValueId {
        let mut packed = [ValueId(0); 4];
        for (slot, &v) in packed.iter_mut().zip(elems.iter().take(4)) {
            *slot = v;
        }
        let dst = self.alloc_value(ty);
        self.insts.push(Inst::VecConstruct {
            dst,
            ty,
            elems: packed,
        });
        dst
    }

    /// Extract scalar lane `lane` from vector value `vec`.
    pub fn vec_extract(&mut self, vec: ValueId, lane: u8) -> ValueId {
        let scalar = self
            .value_types
            .get(vec.0 as usize)
            .map_or(ScalarType::F32, |t| t.scalar());
        let dst = self.alloc_value(IrType::Scalar(scalar));
        self.insts.push(Inst::VecExtract { dst, vec, lane });
        dst
    }

    // ── Barriers and structured control flow ─────────────────────────────────

    /// Emit a workgroup shared-memory and execution barrier.
    pub fn workgroup_barrier(&mut self) {
        self.insts.push(Inst::WorkgroupBarrier);
    }

    /// Emit an `if cond { then_fn }` block.
    pub fn if_then(&mut self, cond: TypedValue<bool>, then_fn: impl FnOnce(&mut Self)) {
        self.insts.push(Inst::If { cond: cond.raw() });
        then_fn(self);
        self.insts.push(Inst::EndIf);
    }

    /// Emit an `if cond { then_fn } else { else_fn }` block.
    pub fn if_else(
        &mut self,
        cond: TypedValue<bool>,
        then_fn: impl FnOnce(&mut Self),
        else_fn: impl FnOnce(&mut Self),
    ) {
        self.insts.push(Inst::If { cond: cond.raw() });
        then_fn(self);
        self.insts.push(Inst::Else);
        else_fn(self);
        self.insts.push(Inst::EndIf);
    }

    /// Emit a counted `for (var = start; var < end; var += step)` loop.
    pub fn for_range<T: IrScalar>(
        &mut self,
        start: TypedValue<T>,
        end: TypedValue<T>,
        step: TypedValue<T>,
        body: impl FnOnce(&mut Self, TypedValue<T>),
    ) {
        let var = self.alloc_var_ty(IrType::Scalar(T::SCALAR_TYPE));
        self.insts.push(Inst::ForRange {
            var,
            start: start.raw(),
            end: end.raw(),
            step: step.raw(),
        });
        let iter_val = self.load_var::<T>(var);
        body(self, iter_val);
        self.insts.push(Inst::EndFor);
    }

    /// Emit a general loop exited via [`Self::break_if`].
    pub fn loop_block(&mut self, body: impl FnOnce(&mut Self)) {
        self.insts.push(Inst::Loop);
        body(self);
        self.insts.push(Inst::EndLoop);
    }

    /// Break out of the innermost [`Self::loop_block`] when `cond` is true.
    pub fn break_if(&mut self, cond: TypedValue<bool>) {
        self.insts.push(Inst::BreakIf { cond: cond.raw() });
    }

    /// Return immediately from the compute entry point.
    pub fn ret(&mut self) {
        self.insts.push(Inst::Return);
    }

    /// Push a raw [`Inst`] directly (useful for programmatic IR transformations and negative tests).
    pub fn push_raw_inst(&mut self, inst: Inst) {
        self.insts.push(inst);
    }

    /// Validate and finalize this builder into an immutable [`ComputeModule`].
    ///
    /// # Errors
    /// Returns [`crate::IrError`] if any identifier, workgroup bound, binding slot,
    /// SSA reference, operand type, write permission, or control-flow structure is invalid.
    pub fn build(self) -> Result<ComputeModule> {
        let mut module = ComputeModule {
            entry_point: self.entry_point,
            workgroup_size: self.workgroup_size,
            strings: self.strings,
            bindings: self.bindings,
            uniform_fields: self.uniform_fields,
            shared: self.shared,
            vars: self.vars,
            value_types: self.value_types,
            insts: self.insts,
            capabilities: IrCapabilities::default(),
            metrics: ModuleMetrics::default(),
            content_hash: IrModuleHash::ZERO,
        };
        let (caps, metrics, hash) = validate_module(&module)?;
        module.capabilities = caps;
        module.metrics = metrics;
        module.content_hash = hash;
        Ok(module)
    }
}
