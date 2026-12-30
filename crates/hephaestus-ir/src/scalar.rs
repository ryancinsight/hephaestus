//! Typed scalar/vector vocabulary, compile-time [`TypedValue<T>`] handles, and
//! zero-sized [`KernelDialect`] + [`DialectScalar`] target markers.

use core::marker::PhantomData;

use hephaestus_core::{DialectScalar, KernelDialect};

/// Primitive scalar types supported by the compute IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ScalarType {
    /// Boolean predicate (`bool`).
    Bool = 0,
    /// Signed 32-bit two's-complement integer (`i32`).
    I32 = 1,
    /// Unsigned 32-bit integer (`u32`).
    U32 = 2,
    /// IEEE-754 binary16 half-precision float (`f16`).
    F16 = 3,
    /// Brain floating-point 16-bit (`bf16`).
    Bf16 = 4,
    /// IEEE-754 binary32 single-precision float (`f32`).
    F32 = 5,
    /// IEEE-754 binary64 double-precision float (`f64`).
    F64 = 6,
}

impl ScalarType {
    /// Storage size in bytes for buffer/struct layout calculations.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::Bool | Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// Natural alignment in bytes under std430 / WGSL / MSL buffer rules.
    #[must_use]
    pub const fn alignment(self) -> u32 {
        self.byte_size()
    }

    /// Whether this scalar is a floating-point type.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32 | Self::F64)
    }

    /// Whether this scalar is a signed integer.
    #[must_use]
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::I32)
    }

    /// Whether this scalar is an unsigned integer.
    #[must_use]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U32)
    }

    /// Whether this scalar is any integer type (`i32` or `u32`).
    #[must_use]
    pub const fn is_int(self) -> bool {
        matches!(self, Self::I32 | Self::U32)
    }

    /// Whether this scalar is numeric (integer or floating-point).
    #[must_use]
    pub const fn is_numeric(self) -> bool {
        !matches!(self, Self::Bool)
    }

    /// Canonical WGSL type token.
    #[must_use]
    pub const fn wgsl_token(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I32 => "i32",
            Self::U32 | Self::Bf16 => "u32",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// Canonical Metal MSL 2.3 type token.
    #[must_use]
    pub const fn msl_token(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I32 => "int",
            Self::U32 => "uint",
            Self::F16 => "half",
            Self::Bf16 => "bfloat",
            Self::F32 => "float",
            Self::F64 => "double",
        }
    }

    /// Canonical DX12 HLSL SM 6.0 type token.
    #[must_use]
    pub const fn hlsl_token(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I32 => "int",
            Self::U32 | Self::Bf16 => "uint",
            Self::F16 => "float16_t",
            Self::F32 => "float",
            Self::F64 => "double",
        }
    }

    /// Canonical NVIDIA PTX 7.8 register/memory type suffix.
    #[must_use]
    pub const fn ptx_token(self) -> &'static str {
        match self {
            Self::Bool => ".pred",
            Self::I32 => ".s32",
            Self::U32 => ".u32",
            Self::F16 | Self::Bf16 => ".b16",
            Self::F32 => ".f32",
            Self::F64 => ".f64",
        }
    }
}

/// Value type carried by an SSA node or buffer element (scalar or 2/3/4-lane vector).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IrType {
    /// Single scalar value.
    Scalar(ScalarType),
    /// 2-component vector.
    Vec2(ScalarType),
    /// 3-component vector.
    Vec3(ScalarType),
    /// 4-component vector.
    Vec4(ScalarType),
}

impl IrType {
    /// Underlying scalar element type.
    #[must_use]
    pub const fn scalar(self) -> ScalarType {
        match self {
            Self::Scalar(s) | Self::Vec2(s) | Self::Vec3(s) | Self::Vec4(s) => s,
        }
    }

    /// Number of scalar lanes (`1`, `2`, `3`, or `4`).
    #[must_use]
    pub const fn lanes(self) -> u8 {
        match self {
            Self::Scalar(_) => 1,
            Self::Vec2(_) => 2,
            Self::Vec3(_) => 3,
            Self::Vec4(_) => 4,
        }
    }

    /// Construct a vector or scalar [`IrType`] from scalar and lane count (`1..=4`).
    #[must_use]
    pub const fn from_lanes(scalar: ScalarType, lanes: u8) -> Option<Self> {
        match lanes {
            1 => Some(Self::Scalar(scalar)),
            2 => Some(Self::Vec2(scalar)),
            3 => Some(Self::Vec3(scalar)),
            4 => Some(Self::Vec4(scalar)),
            _ => None,
        }
    }

    /// Storage size in bytes under std430 / WGSL rules.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        self.scalar().byte_size() * (self.lanes() as u32)
    }

    /// Alignment in bytes under std430 / WGSL rules (`vec3` aligns to `4 * scalar`).
    #[must_use]
    pub const fn alignment(self) -> u32 {
        let s = self.scalar().alignment();
        match self {
            Self::Scalar(_) => s,
            Self::Vec2(_) => s * 2,
            Self::Vec3(_) | Self::Vec4(_) => s * 4,
        }
    }
}

/// Maps a host Rust scalar type to its compile-time [`ScalarType`] tag.
pub trait IrScalar: Copy + Send + Sync + 'static {
    /// Compute IR scalar descriptor for `Self`.
    const SCALAR_TYPE: ScalarType;
}

impl IrScalar for bool {
    const SCALAR_TYPE: ScalarType = ScalarType::Bool;
}
impl IrScalar for i32 {
    const SCALAR_TYPE: ScalarType = ScalarType::I32;
}
impl IrScalar for u32 {
    const SCALAR_TYPE: ScalarType = ScalarType::U32;
}
impl IrScalar for eunomia::F16 {
    const SCALAR_TYPE: ScalarType = ScalarType::F16;
}
impl IrScalar for eunomia::Bf16 {
    const SCALAR_TYPE: ScalarType = ScalarType::Bf16;
}
impl IrScalar for f32 {
    const SCALAR_TYPE: ScalarType = ScalarType::F32;
}
impl IrScalar for f64 {
    const SCALAR_TYPE: ScalarType = ScalarType::F64;
}

/// Compact 4-byte untyped SSA value handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct ValueId(pub u32);

/// Zero-cost compile-time typed wrapper around [`ValueId`].
///
/// Guarantees `size_of::<TypedValue<T>>() == size_of::<u32>()` while preventing
/// accidental scalar type mixing in Rust kernel builders.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct TypedValue<T: IrScalar> {
    id: ValueId,
    _marker: PhantomData<T>,
}

impl<T: IrScalar> core::fmt::Debug for TypedValue<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "TypedValue<{:?}>({})", T::SCALAR_TYPE, self.id.0)
    }
}

impl<T: IrScalar> TypedValue<T> {
    /// Wrap an untyped [`ValueId`] with compile-time scalar marker `T`.
    #[inline]
    #[must_use]
    pub const fn from_raw(id: ValueId) -> Self {
        Self {
            id,
            _marker: PhantomData,
        }
    }

    /// Extract the underlying untyped [`ValueId`].
    #[inline]
    #[must_use]
    pub const fn raw(self) -> ValueId {
        self.id
    }
}

const _: () = assert!(core::mem::size_of::<TypedValue<f32>>() == core::mem::size_of::<u32>());

// ── Zero-sized monomorphized backend dialect markers ─────────────────────────

/// Zero-sized target marker for direct binary SPIR-V 1.3 (Vulkan / OpenCL compute).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SpirvTarget;

/// Zero-sized target marker for Apple Metal Shading Language 2.3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MslTarget;

/// Zero-sized target marker for DirectX 12 HLSL Shader Model 6.0 (DXIL-ready).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HlslTarget;

/// Zero-sized target marker for NVIDIA PTX 7.8 (`sm_75`, 64-bit addressing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PtxTarget;

/// Zero-sized target marker for WebGPU Shading Language (WGSL) emitted directly from IR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WgslIrTarget;

const _: () = {
    assert!(core::mem::size_of::<SpirvTarget>() == 0);
    assert!(core::mem::size_of::<MslTarget>() == 0);
    assert!(core::mem::size_of::<HlslTarget>() == 0);
    assert!(core::mem::size_of::<PtxTarget>() == 0);
    assert!(core::mem::size_of::<WgslIrTarget>() == 0);
};

impl KernelDialect for SpirvTarget {
    const NAME: &'static str = "spirv-1.3";
    const IEEE_SPECIAL_VALUES: bool = true;
}

impl KernelDialect for MslTarget {
    const NAME: &'static str = "msl-2.3";
    const IEEE_SPECIAL_VALUES: bool = true;
}

impl KernelDialect for HlslTarget {
    const NAME: &'static str = "hlsl-sm6.0";
    const IEEE_SPECIAL_VALUES: bool = true;
}

impl KernelDialect for PtxTarget {
    const NAME: &'static str = "ptx-7.8";
    const IEEE_SPECIAL_VALUES: bool = true;
}

impl KernelDialect for WgslIrTarget {
    const NAME: &'static str = "wgsl-ir";
    const IEEE_SPECIAL_VALUES: bool = false;
}

// ── DialectScalar<Target> implementations ────────────────────────────────────

macro_rules! impl_target_scalars {
    ($target:ty => $( $scalar:ty : $token:literal $(, prelude = $prelude:literal)? );+ $(;)?) => {
        $(
            impl DialectScalar<$target> for $scalar {
                const TYPE_TOKEN: &'static str = $token;
                $( const PRELUDE: &'static str = $prelude; )?
            }
        )+
    };
}

impl_target_scalars!(
    SpirvTarget =>
        f32: "OpTypeFloat 32";
        f64: "OpTypeFloat 64", prelude = "OpCapability Float64";
        u32: "OpTypeInt 32 0";
        i32: "OpTypeInt 32 1";
        eunomia::F16: "OpTypeFloat 16", prelude = "OpCapability Float16";
        [f32; 2]: "OpTypeVector f32 2";
        [f32; 3]: "OpTypeVector f32 3";
        [f32; 4]: "OpTypeVector f32 4";
        [u32; 2]: "OpTypeVector u32 2";
        [u32; 3]: "OpTypeVector u32 3";
        [u32; 4]: "OpTypeVector u32 4";
        [i32; 2]: "OpTypeVector i32 2";
        [i32; 3]: "OpTypeVector i32 3";
        [i32; 4]: "OpTypeVector i32 4";
);

impl_target_scalars!(
    MslTarget =>
        f32: "float";
        f64: "double";
        u32: "uint";
        i32: "int";
        eunomia::F16: "half";
        eunomia::Bf16: "bfloat";
        [f32; 2]: "float2";
        [f32; 3]: "float3";
        [f32; 4]: "float4";
        [u32; 2]: "uint2";
        [u32; 3]: "uint3";
        [u32; 4]: "uint4";
        [i32; 2]: "int2";
        [i32; 3]: "int3";
        [i32; 4]: "int4";
);

impl_target_scalars!(
    HlslTarget =>
        f32: "float";
        f64: "double";
        u32: "uint";
        i32: "int";
        eunomia::F16: "float16_t";
        [f32; 2]: "float2";
        [f32; 3]: "float3";
        [f32; 4]: "float4";
        [u32; 2]: "uint2";
        [u32; 3]: "uint3";
        [u32; 4]: "uint4";
        [i32; 2]: "int2";
        [i32; 3]: "int3";
        [i32; 4]: "int4";
);

impl_target_scalars!(
    PtxTarget =>
        f32: ".f32";
        f64: ".f64";
        u32: ".u32";
        i32: ".s32";
        eunomia::F16: ".f16";
        eunomia::Bf16: ".bf16";
        [f32; 2]: ".v2.f32";
        [f32; 4]: ".v4.f32";
        [u32; 2]: ".v2.u32";
        [u32; 4]: ".v4.u32";
        [i32; 2]: ".v2.s32";
        [i32; 4]: ".v4.s32";
);

impl_target_scalars!(
    WgslIrTarget =>
        f32: "f32";
        f64: "f64";
        u32: "u32";
        i32: "i32";
        eunomia::F16: "f16", prelude = "enable f16;\n";
        [f32; 2]: "vec2<f32>";
        [f32; 3]: "vec3<f32>";
        [f32; 4]: "vec4<f32>";
        [f64; 2]: "vec2<f64>";
        [f64; 3]: "vec3<f64>";
        [f64; 4]: "vec4<f64>";
        [u32; 2]: "vec2<u32>";
        [u32; 3]: "vec3<u32>";
        [u32; 4]: "vec4<u32>";
        [i32; 2]: "vec2<i32>";
        [i32; 3]: "vec3<i32>";
        [i32; 4]: "vec4<i32>";
);
