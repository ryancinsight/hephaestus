//! Direct zero-copy DirectX 12 HLSL Shader Model 6.0 (DXIL-ready) emitter
//! over `mnemosyne-arena` [`EmitWorkspace`].

use core::fmt::Write as _;

use crate::arena::{AlignedTextWriter, EmitWorkspace};
use crate::error::{IrError, Result};
use crate::ir::{
    BinaryOp, BindingId, BindingKind, BufferAccess, BuiltinId, CompareOp, ComputeModule, Inst,
    LogicalOp, UnaryOp,
};
use crate::scalar::{IrType, ScalarType};
use crate::targets::UsedBuiltins;

fn fmt_err(e: core::fmt::Error) -> IrError {
    IrError::EmitFailed {
        target: "hlsl-sm6.0",
        detail: e.to_string(),
    }
}

fn write_hlsl_type(w: &mut AlignedTextWriter<'_>, ty: IrType) -> Result<()> {
    let s = ty.scalar();
    if s == ScalarType::Bf16 {
        return Err(IrError::UnsupportedByTarget {
            target: "hlsl-sm6.0",
            detail: "bf16 is not supported in HLSL SM 6.0".to_owned(),
        });
    }
    let tok = s.hlsl_token();
    let res = match ty {
        IrType::Scalar(_) => write!(w, "{tok}"),
        IrType::Vec2(_) => write!(w, "{tok}2"),
        IrType::Vec3(_) => write!(w, "{tok}3"),
        IrType::Vec4(_) => write!(w, "{tok}4"),
    };
    res.map_err(fmt_err)
}

fn write_indent(w: &mut AlignedTextWriter<'_>, depth: usize) {
    for _ in 0..depth {
        w.push_str("    ");
    }
}

fn needs_f16_vec_uint_pack(ty: IrType, comp: u32) -> bool {
    ty.scalar() == ScalarType::F16 && ty.lanes() >= 2 && comp + u32::from(ty.lanes()) > 4
}

fn write_packoffset(w: &mut AlignedTextWriter<'_>, byte_offset: u32) -> Result<()> {
    let reg = byte_offset / 16;
    let comp = (byte_offset % 16) / 4;
    if comp == 0 {
        write!(w, "c{reg}").map_err(fmt_err)
    } else {
        let ch = ["x", "y", "z", "w"][comp as usize];
        write!(w, "c{reg}.{ch}").map_err(fmt_err)
    }
}

fn write_f32_lit(w: &mut AlignedTextWriter<'_>, bits: u32) -> Result<()> {
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        write!(w, "asfloat(0x{bits:08x}u)").map_err(fmt_err)
    } else if v == 0.0 {
        if bits == 0x8000_0000 {
            w.push_str("-0.0f");
        } else {
            w.push_str("0.0f");
        }
        Ok(())
    } else {
        write!(w, "{v:?}f").map_err(fmt_err)
    }
}

/// Emit `module` directly to DirectX 12 HLSL SM 6.0 inside `ws.text_out`,
/// returning a zero-copy `&str`.
///
/// # Errors
/// Returns [`IrError`] if `module` uses unsupported scalars (such as `bf16` or
/// `num_workgroups` without an explicit uniform) or formatting fails.
pub fn emit_hlsl<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<&'a str> {
    if module.capabilities().uses_bf16() {
        return Err(IrError::UnsupportedByTarget {
            target: "hlsl-sm6.0",
            detail: "bf16 is not supported in HLSL SM 6.0".to_owned(),
        });
    }

    let used = UsedBuiltins::scan(module);
    if used.num_workgroups {
        return Err(IrError::UnsupportedByTarget {
            target: "hlsl-sm6.0",
            detail: "NumWorkgroups builtin has no native HLSL SV semantic; pass dispatch dimensions via uniform buffer".to_owned(),
        });
    }

    ws.clear_text();
    let mut w = AlignedTextWriter::new(&mut ws.text_out);

    // 1. Resource declarations with DX12 register(t/u/b, spaceN) bindings
    let mut t_slot = 0u32;
    let mut u_slot = 0u32;
    let mut b_slot = 0u32;
    for (i, b) in module.bindings().iter().enumerate() {
        let name = module.str(b.name);
        match b.kind {
            BindingKind::Storage { elem_type, access } => {
                // HLSL `StructuredBuffer<T3>` uses a tight 3-lane stride (e.g. 12B for `float3`),
                // whereas SPIR-V std430, WGSL, and MSL align `Vec3` arrays to 4 lanes (16B for `float3`).
                // Wrap `Vec3` storage elements in a 4-lane-padded struct so buffer strides match across
                // all targets.
                let is_vec3 = matches!(elem_type, IrType::Vec3(_));
                if is_vec3 {
                    writeln!(w, "struct _StorageElem{i} {{").map_err(fmt_err)?;
                    w.push_str("    ");
                    write_hlsl_type(&mut w, elem_type)?;
                    w.push_str(" value;\n    ");
                    write_hlsl_type(&mut w, IrType::Scalar(elem_type.scalar()))?;
                    w.push_str(" _pad0;\n};\n");
                }
                match access {
                    BufferAccess::ReadOnly => {
                        w.push_str("StructuredBuffer<");
                        if is_vec3 {
                            write!(w, "_StorageElem{i}").map_err(fmt_err)?;
                        } else {
                            write_hlsl_type(&mut w, elem_type)?;
                        }
                        writeln!(w, "> {name} : register(t{t_slot}, space{});", b.group)
                            .map_err(fmt_err)?;
                        t_slot += 1;
                    }
                    BufferAccess::ReadWrite => {
                        w.push_str("RWStructuredBuffer<");
                        if is_vec3 {
                            write!(w, "_StorageElem{i}").map_err(fmt_err)?;
                        } else {
                            write_hlsl_type(&mut w, elem_type)?;
                        }
                        writeln!(w, "> {name} : register(u{u_slot}, space{});", b.group)
                            .map_err(fmt_err)?;
                        u_slot += 1;
                    }
                }
            }
            BindingKind::Uniform { .. } => {
                // Emit explicit `cbuffer` with `packoffset(cN[.y|z|w])` so mixed scalar/vector
                // uniforms (e.g. `f32` followed by `vec2`/`vec3`) match the exact std140/WGSL/
                // SPIR-V/MSL byte offsets instead of HLSL's default 4-byte-aligned cbuffer packing.
                writeln!(
                    w,
                    "cbuffer {name} : register(b{b_slot}, space{}) {{",
                    b.group
                )
                .map_err(fmt_err)?;
                for field in module.uniform_fields(BindingId(u16::try_from(i).unwrap_or(0))) {
                    if !field.offset.is_multiple_of(4) {
                        return Err(IrError::EmitFailed {
                            target: "hlsl-sm6.0",
                            detail: format!(
                                "uniform field '{name}.{}' has non-4-byte-aligned offset {}",
                                module.str(field.name),
                                field.offset
                            ),
                        });
                    }
                    let comp = (field.offset % 16) / 4;
                    let fname = module.str(field.name);
                    if needs_f16_vec_uint_pack(field.ty, comp) {
                        // DXC validates `packoffset` component count against the 4-slot register
                        // width even for 16-bit vectors (rejecting e.g. `float16_t3` at `c0.z`).
                        // Pack into 32-bit `uint` slots at the exact same byte offsets and unpack
                        // bit-exactly via `asfloat16((uint16_t)...)` in `LoadUniform`.
                        write!(w, "    uint _UniformBlock{i}_{fname}_0 : packoffset(")
                            .map_err(fmt_err)?;
                        write_packoffset(&mut w, field.offset)?;
                        w.push_str(");\n");
                        if field.ty.lanes() >= 3 {
                            let next_off =
                                field
                                    .offset
                                    .checked_add(4)
                                    .ok_or_else(|| IrError::EmitFailed {
                                        target: "hlsl-sm6.0",
                                        detail: format!(
                                            "uniform field '{name}.{fname}' offset overflows u32"
                                        ),
                                    })?;
                            write!(w, "    uint _UniformBlock{i}_{fname}_1 : packoffset(")
                                .map_err(fmt_err)?;
                            write_packoffset(&mut w, next_off)?;
                            w.push_str(");\n");
                        }
                    } else {
                        w.push_str("    ");
                        write_hlsl_type(&mut w, field.ty)?;
                        write!(w, " _UniformBlock{i}_{fname} : packoffset(").map_err(fmt_err)?;
                        write_packoffset(&mut w, field.offset)?;
                        w.push_str(");\n");
                    }
                }
                w.push_str("};\n");
                b_slot += 1;
            }
        }
    }

    // 2. Shared memory arrays
    for s in module.shared_arrays() {
        w.push_str("groupshared ");
        write_hlsl_type(&mut w, IrType::Scalar(s.elem_type))?;
        writeln!(w, " {}[{}];", module.str(s.name), s.len).map_err(fmt_err)?;
    }

    // 3. Entry point
    let wg = module.workgroup_size();
    writeln!(w, "\n[numthreads({}, {}, {})]", wg.x, wg.y, wg.z).map_err(fmt_err)?;
    write!(w, "void {}(", module.entry_point()).map_err(fmt_err)?;
    let mut first = true;
    let mut push_sv = |w: &mut AlignedTextWriter<'_>, decl: &str| {
        if !first {
            w.push_str(", ");
        }
        first = false;
        w.push_str(decl);
    };
    if used.global_id {
        push_sv(&mut w, "uint3 _gid : SV_DispatchThreadID");
    }
    if used.local_id {
        push_sv(&mut w, "uint3 _lid : SV_GroupThreadID");
    }
    if used.workgroup_id {
        push_sv(&mut w, "uint3 _wid : SV_GroupID");
    }
    if used.local_index {
        push_sv(&mut w, "uint _lidx : SV_GroupIndex");
    }
    w.push_str(") {\n");

    // 4. Local variables (deterministically zero-initialized)
    for (vi, vdecl) in module.vars().iter().enumerate() {
        w.push_str("    ");
        write_hlsl_type(&mut w, vdecl.ty)?;
        write!(w, " _l{vi} = (").map_err(fmt_err)?;
        write_hlsl_type(&mut w, vdecl.ty)?;
        w.push_str(")0;\n");
    }

    // 5. Flat instruction stream
    let mut indent = 1usize;
    for &inst in module.instructions() {
        match inst {
            Inst::ConstBool { dst, val } => {
                write_indent(&mut w, indent);
                writeln!(w, "const bool _v{} = {val};", dst.0).map_err(fmt_err)?;
            }
            Inst::ConstI32 { dst, val } => {
                write_indent(&mut w, indent);
                if val == i32::MIN {
                    writeln!(w, "const int _v{} = (-2147483647 - 1);", dst.0).map_err(fmt_err)?;
                } else {
                    writeln!(w, "const int _v{} = {val};", dst.0).map_err(fmt_err)?;
                }
            }
            Inst::ConstU32 { dst, val } => {
                write_indent(&mut w, indent);
                writeln!(w, "const uint _v{} = {val}u;", dst.0).map_err(fmt_err)?;
            }
            Inst::ConstF32 { dst, bits } => {
                write_indent(&mut w, indent);
                write!(w, "const float _v{} = ", dst.0).map_err(fmt_err)?;
                write_f32_lit(&mut w, bits)?;
                w.push_str(";\n");
            }
            Inst::ConstF64 { dst, bits } => {
                write_indent(&mut w, indent);
                let v = f64::from_bits(bits);
                if !v.is_finite() {
                    let lo = bits as u32;
                    let hi = (bits >> 32) as u32;
                    writeln!(
                        w,
                        "const double _v{} = asdouble(0x{lo:08x}u, 0x{hi:08x}u);",
                        dst.0
                    )
                    .map_err(fmt_err)?;
                } else if v == 0.0 {
                    if bits == 0x8000_0000_0000_0000 {
                        writeln!(w, "const double _v{} = -0.0;", dst.0).map_err(fmt_err)?;
                    } else {
                        writeln!(w, "const double _v{} = 0.0;", dst.0).map_err(fmt_err)?;
                    }
                } else {
                    writeln!(w, "const double _v{} = {v:?};", dst.0).map_err(fmt_err)?;
                }
            }
            Inst::Builtin { dst, builtin } => {
                write_indent(&mut w, indent);
                let expr = match builtin {
                    BuiltinId::GlobalIdX => "_gid.x",
                    BuiltinId::GlobalIdY => "_gid.y",
                    BuiltinId::GlobalIdZ => "_gid.z",
                    BuiltinId::LocalIdX => "_lid.x",
                    BuiltinId::LocalIdY => "_lid.y",
                    BuiltinId::LocalIdZ => "_lid.z",
                    BuiltinId::WorkgroupIdX => "_wid.x",
                    BuiltinId::WorkgroupIdY => "_wid.y",
                    BuiltinId::WorkgroupIdZ => "_wid.z",
                    BuiltinId::LocalIndex => "_lidx",
                    BuiltinId::NumWorkgroupsX
                    | BuiltinId::NumWorkgroupsY
                    | BuiltinId::NumWorkgroupsZ => unreachable!(),
                };
                writeln!(w, "const uint _v{} = {expr};", dst.0).map_err(fmt_err)?;
            }
            Inst::LoadStorage {
                dst,
                binding,
                index,
            } => {
                write_indent(&mut w, indent);
                let bdecl = &module.bindings()[binding.0 as usize];
                let bname = module.str(bdecl.name);
                let suffix = if matches!(
                    bdecl.kind,
                    BindingKind::Storage {
                        elem_type: IrType::Vec3(_),
                        ..
                    }
                ) {
                    ".value"
                } else {
                    ""
                };
                w.push_str("const ");
                write_hlsl_type(&mut w, module.value_type(dst))?;
                writeln!(w, " _v{} = {bname}[_v{}]{suffix};", dst.0, index.0).map_err(fmt_err)?;
            }
            Inst::StoreStorage {
                binding,
                index,
                value,
            } => {
                write_indent(&mut w, indent);
                let bdecl = &module.bindings()[binding.0 as usize];
                let bname = module.str(bdecl.name);
                let suffix = if matches!(
                    bdecl.kind,
                    BindingKind::Storage {
                        elem_type: IrType::Vec3(_),
                        ..
                    }
                ) {
                    ".value"
                } else {
                    ""
                };
                writeln!(w, "{bname}[_v{}]{suffix} = _v{};", index.0, value.0).map_err(fmt_err)?;
            }
            Inst::LoadUniform {
                dst,
                binding,
                field,
            } => {
                write_indent(&mut w, indent);
                let ufield = &module.uniform_fields(binding)[usize::from(field)];
                let fname = module.str(ufield.name);
                let ty = module.value_type(dst);
                let comp = (ufield.offset % 16) / 4;
                let bi = binding.0;
                w.push_str("const ");
                write_hlsl_type(&mut w, ty)?;
                if needs_f16_vec_uint_pack(ty, comp) {
                    match ty.lanes() {
                        2 => writeln!(
                            w,
                            " _v{} = float16_t2(asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_0 & 0xFFFFu)), asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_0 >> 16)));",
                            dst.0
                        ),
                        3 => writeln!(
                            w,
                            " _v{} = float16_t3(asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_0 & 0xFFFFu)), asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_0 >> 16)), asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_1 & 0xFFFFu)));",
                            dst.0
                        ),
                        _ => writeln!(
                            w,
                            " _v{} = float16_t4(asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_0 & 0xFFFFu)), asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_0 >> 16)), asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_1 & 0xFFFFu)), asfloat16((uint16_t)(_UniformBlock{bi}_{fname}_1 >> 16)));",
                            dst.0
                        ),
                    }
                    .map_err(fmt_err)?;
                } else {
                    writeln!(w, " _v{} = _UniformBlock{bi}_{fname};", dst.0).map_err(fmt_err)?;
                }
            }
            Inst::LoadShared { dst, shared, index } => {
                write_indent(&mut w, indent);
                let sname = module.str(module.shared_arrays()[shared.0 as usize].name);
                w.push_str("const ");
                write_hlsl_type(&mut w, module.value_type(dst))?;
                writeln!(w, " _v{} = {sname}[_v{}];", dst.0, index.0).map_err(fmt_err)?;
            }
            Inst::StoreShared {
                shared,
                index,
                value,
            } => {
                write_indent(&mut w, indent);
                let sname = module.str(module.shared_arrays()[shared.0 as usize].name);
                writeln!(w, "{sname}[_v{}] = _v{};", index.0, value.0).map_err(fmt_err)?;
            }
            Inst::StoreVar { var, value } => {
                write_indent(&mut w, indent);
                writeln!(w, "_l{} = _v{};", var.0, value.0).map_err(fmt_err)?;
            }
            Inst::LoadVar { dst, var } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, module.value_type(dst))?;
                writeln!(w, " _v{} = _l{};", dst.0, var.0).map_err(fmt_err)?;
            }
            Inst::Binary { dst, op, lhs, rhs } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                let ty = module.value_type(dst);
                write_hlsl_type(&mut w, ty)?;
                match op {
                    BinaryOp::Min => {
                        writeln!(w, " _v{} = min(_v{}, _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
                    }
                    BinaryOp::Max => {
                        writeln!(w, " _v{} = max(_v{}, _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
                    }
                    BinaryOp::Rem if ty.scalar() == ScalarType::F64 => {
                        return Err(IrError::UnsupportedByTarget {
                            target: "hlsl-sm6.0",
                            detail: "f64 remainder (fmod) is not supported natively in HLSL SM 6.0"
                                .to_string(),
                        });
                    }
                    BinaryOp::Rem if ty.scalar().is_float() => {
                        writeln!(w, " _v{} = fmod(_v{}, _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
                    }
                    _ => {
                        let sym = match op {
                            BinaryOp::Add => "+",
                            BinaryOp::Sub => "-",
                            BinaryOp::Mul => "*",
                            BinaryOp::Div => "/",
                            BinaryOp::Rem => "%",
                            BinaryOp::BitAnd => "&",
                            BinaryOp::BitOr => "|",
                            BinaryOp::BitXor => "^",
                            BinaryOp::Shl => "<<",
                            BinaryOp::Shr => ">>",
                            BinaryOp::Min | BinaryOp::Max => unreachable!(),
                        };
                        writeln!(w, " _v{} = (_v{} {sym} _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
                    }
                }
            }
            Inst::Unary { dst, op, src } => {
                let sty = module.value_type(src);
                if sty.scalar() == ScalarType::F64
                    && matches!(
                        op,
                        UnaryOp::Sqrt
                            | UnaryOp::Rsqrt
                            | UnaryOp::Exp
                            | UnaryOp::Exp2
                            | UnaryOp::Ln
                            | UnaryOp::Log2
                            | UnaryOp::Sin
                            | UnaryOp::Cos
                            | UnaryOp::Tan
                            | UnaryOp::Tanh
                            | UnaryOp::Floor
                            | UnaryOp::Ceil
                            | UnaryOp::Round
                            | UnaryOp::Trunc
                            | UnaryOp::Fract
                    )
                {
                    return Err(IrError::UnsupportedByTarget {
                        target: "hlsl-sm6.0",
                        detail: format!(
                            "f64 intrinsic {op:?} is not supported natively in HLSL SM 6.0"
                        ),
                    });
                }
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, sty)?;
                match op {
                    UnaryOp::Neg => writeln!(w, " _v{} = (-_v{});", dst.0, src.0),
                    UnaryOp::Not => {
                        if sty.scalar() == ScalarType::Bool {
                            writeln!(w, " _v{} = (!_v{});", dst.0, src.0)
                        } else {
                            writeln!(w, " _v{} = (~_v{});", dst.0, src.0)
                        }
                    }
                    UnaryOp::Abs => writeln!(w, " _v{} = abs(_v{});", dst.0, src.0),
                    UnaryOp::Sqrt => writeln!(w, " _v{} = sqrt(_v{});", dst.0, src.0),
                    UnaryOp::Rsqrt => writeln!(w, " _v{} = rsqrt(_v{});", dst.0, src.0),
                    UnaryOp::Exp => writeln!(w, " _v{} = exp(_v{});", dst.0, src.0),
                    UnaryOp::Exp2 => writeln!(w, " _v{} = exp2(_v{});", dst.0, src.0),
                    UnaryOp::Ln => writeln!(w, " _v{} = log(_v{});", dst.0, src.0),
                    UnaryOp::Log2 => writeln!(w, " _v{} = log2(_v{});", dst.0, src.0),
                    UnaryOp::Sin => writeln!(w, " _v{} = sin(_v{});", dst.0, src.0),
                    UnaryOp::Cos => writeln!(w, " _v{} = cos(_v{});", dst.0, src.0),
                    UnaryOp::Tan => writeln!(w, " _v{} = tan(_v{});", dst.0, src.0),
                    UnaryOp::Tanh => writeln!(w, " _v{} = tanh(_v{});", dst.0, src.0),
                    UnaryOp::Floor => writeln!(w, " _v{} = floor(_v{});", dst.0, src.0),
                    UnaryOp::Ceil => writeln!(w, " _v{} = ceil(_v{});", dst.0, src.0),
                    UnaryOp::Round => writeln!(w, " _v{} = round(_v{});", dst.0, src.0),
                    UnaryOp::Trunc => writeln!(w, " _v{} = trunc(_v{});", dst.0, src.0),
                    UnaryOp::Fract => writeln!(w, " _v{} = frac(_v{});", dst.0, src.0),
                }
                .map_err(fmt_err)?;
            }
            Inst::Fma { dst, a, b, c } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, module.value_type(dst))?;
                writeln!(w, " _v{} = mad(_v{}, _v{}, _v{});", dst.0, a.0, b.0, c.0)
                    .map_err(fmt_err)?;
            }
            Inst::Clamp { dst, x, lo, hi } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, module.value_type(dst))?;
                writeln!(
                    w,
                    " _v{} = clamp(_v{}, _v{}, _v{});",
                    dst.0, x.0, lo.0, hi.0
                )
                .map_err(fmt_err)?;
            }
            Inst::Select {
                dst,
                cond,
                on_true,
                on_false,
            } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, module.value_type(dst))?;
                writeln!(
                    w,
                    " _v{} = (_v{} ? _v{} : _v{});",
                    dst.0, cond.0, on_true.0, on_false.0
                )
                .map_err(fmt_err)?;
            }
            Inst::Compare { dst, op, lhs, rhs } => {
                write_indent(&mut w, indent);
                let sym = match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ne => "!=",
                    CompareOp::Lt => "<",
                    CompareOp::Le => "<=",
                    CompareOp::Gt => ">",
                    CompareOp::Ge => ">=",
                };
                writeln!(
                    w,
                    "const bool _v{} = (_v{} {sym} _v{});",
                    dst.0, lhs.0, rhs.0
                )
                .map_err(fmt_err)?;
            }
            Inst::Logical { dst, op, lhs, rhs } => {
                write_indent(&mut w, indent);
                let sym = match op {
                    LogicalOp::And => "&&",
                    LogicalOp::Or => "||",
                };
                writeln!(
                    w,
                    "const bool _v{} = (_v{} {sym} _v{});",
                    dst.0, lhs.0, rhs.0
                )
                .map_err(fmt_err)?;
            }
            Inst::Cast { dst, src, to } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, IrType::Scalar(to))?;
                write!(w, " _v{} = (", dst.0).map_err(fmt_err)?;
                write_hlsl_type(&mut w, IrType::Scalar(to))?;
                writeln!(w, ")(_v{});", src.0).map_err(fmt_err)?;
            }
            Inst::Bitcast { dst, src, to } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, IrType::Scalar(to))?;
                let helper = match to {
                    ScalarType::F32 => "asfloat",
                    ScalarType::U32 => "asuint",
                    ScalarType::I32 => "asint",
                    _ => {
                        return Err(IrError::UnsupportedByTarget {
                            target: "hlsl-sm6.0",
                            detail: format!("bitcast to {to:?} in HLSL SM 6.0"),
                        });
                    }
                };
                writeln!(w, " _v{} = {helper}(_v{});", dst.0, src.0).map_err(fmt_err)?;
            }
            Inst::VecConstruct { dst, ty, elems } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, ty)?;
                write!(w, " _v{} = ", dst.0).map_err(fmt_err)?;
                write_hlsl_type(&mut w, ty)?;
                w.push_str("(");
                for (lane, elem) in elems.iter().enumerate().take(usize::from(ty.lanes())) {
                    if lane > 0 {
                        w.push_str(", ");
                    }
                    write!(w, "_v{}", elem.0).map_err(fmt_err)?;
                }
                w.push_str(");\n");
            }
            Inst::VecExtract { dst, vec, lane } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_hlsl_type(&mut w, module.value_type(dst))?;
                let comp = ["x", "y", "z", "w"][usize::from(lane)];
                writeln!(w, " _v{} = _v{}.{comp};", dst.0, vec.0).map_err(fmt_err)?;
            }
            Inst::WorkgroupBarrier => {
                write_indent(&mut w, indent);
                w.push_str("GroupMemoryBarrierWithGroupSync();\n");
            }
            Inst::If { cond } => {
                write_indent(&mut w, indent);
                writeln!(w, "if (_v{}) {{", cond.0).map_err(fmt_err)?;
                indent += 1;
            }
            Inst::Else => {
                indent = indent.saturating_sub(1);
                write_indent(&mut w, indent);
                w.push_str("} else {\n");
                indent += 1;
            }
            Inst::EndIf | Inst::EndFor | Inst::EndLoop => {
                indent = indent.saturating_sub(1);
                write_indent(&mut w, indent);
                w.push_str("}\n");
            }
            Inst::ForRange {
                var,
                start,
                end,
                step,
            } => {
                write_indent(&mut w, indent);
                writeln!(
                    w,
                    "for (_l{} = _v{}; _l{} < _v{}; _l{} += _v{}) {{",
                    var.0, start.0, var.0, end.0, var.0, step.0
                )
                .map_err(fmt_err)?;
                indent += 1;
            }
            Inst::Loop => {
                write_indent(&mut w, indent);
                w.push_str("for (;;) {\n");
                indent += 1;
            }
            Inst::BreakIf { cond } => {
                write_indent(&mut w, indent);
                writeln!(w, "if (_v{}) {{ break; }}", cond.0).map_err(fmt_err)?;
            }
            Inst::Return => {
                write_indent(&mut w, indent);
                w.push_str("return;\n");
            }
        }
    }

    w.push_str("}\n");
    Ok(ws.text_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ComputeBuilder, EmitWorkspace, TypedValue, UnaryOp, WorkgroupSize};

    #[test]
    fn rejects_unsupported_f64_rem_and_rounding_intrinsics() {
        for op in [
            UnaryOp::Floor,
            UnaryOp::Ceil,
            UnaryOp::Round,
            UnaryOp::Trunc,
            UnaryOp::Fract,
        ] {
            let mut b = ComputeBuilder::new("f64_unary", WorkgroupSize::new_1d(1));
            let buf = b.storage_buffer::<f64>("buf", 0, 0, BufferAccess::ReadWrite);
            let zero = b.const_u32(0);
            let x = b.load_storage::<f64>(buf, zero);
            let y: TypedValue<f64> = TypedValue::from_raw(b.unary_raw(op, x.raw()));
            b.store_storage(buf, zero, y);
            let module = b.build().expect("valid f64 IR");
            let mut ws = EmitWorkspace::new();
            let err = emit_hlsl(&module, &mut ws).expect_err("hlsl must reject f64 intrinsic");
            assert!(
                matches!(
                    err,
                    IrError::UnsupportedByTarget {
                        target: "hlsl-sm6.0",
                        ..
                    }
                ),
                "unexpected error for {op:?}: {err:?}"
            );
        }

        let mut b = ComputeBuilder::new("f64_rem", WorkgroupSize::new_1d(1));
        let buf = b.storage_buffer::<f64>("buf", 0, 0, BufferAccess::ReadWrite);
        let zero = b.const_u32(0);
        let x = b.load_storage::<f64>(buf, zero);
        let y: TypedValue<f64> =
            TypedValue::from_raw(b.binary_raw(BinaryOp::Rem, x.raw(), x.raw()));
        b.store_storage(buf, zero, y);
        let module = b.build().expect("valid f64 rem IR");
        let mut ws = EmitWorkspace::new();
        let err = emit_hlsl(&module, &mut ws).expect_err("hlsl must reject f64 fmod");
        assert!(matches!(
            err,
            IrError::UnsupportedByTarget {
                target: "hlsl-sm6.0",
                ..
            }
        ));
    }
}
