//! Direct zero-copy Apple Metal Shading Language (MSL 2.3) emitter over
//! `mnemosyne-arena` [`EmitWorkspace`].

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
        target: "msl-2.3",
        detail: e.to_string(),
    }
}

fn write_msl_type(w: &mut AlignedTextWriter<'_>, ty: IrType) -> Result<()> {
    let s = ty.scalar();
    if s == ScalarType::F64 {
        return Err(IrError::UnsupportedByTarget {
            target: "msl-2.3",
            detail: "f64 (double) is not supported in Apple Metal MSL 2.3".to_owned(),
        });
    }
    if s == ScalarType::Bf16 {
        return Err(IrError::UnsupportedByTarget {
            target: "msl-2.3",
            detail: "bf16 (bfloat) requires Metal 3.1 and is not supported in MSL 2.3".to_owned(),
        });
    }
    let tok = s.msl_token();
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

fn write_f32_lit(w: &mut AlignedTextWriter<'_>, bits: u32) -> Result<()> {
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        write!(w, "as_type<float>(0x{bits:08x}u)").map_err(fmt_err)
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

/// Emit `module` directly to Apple Metal Shading Language 2.3 inside `ws.text_out`,
/// returning a zero-copy `&str`.
///
/// # Errors
/// Returns [`IrError`] if `module` uses `f64` or `bf16` (unsupported in MSL 2.3) or formatting fails.
pub fn emit_msl<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<&'a str> {
    if module.capabilities().uses_f64() {
        return Err(IrError::UnsupportedByTarget {
            target: "msl-2.3",
            detail: "f64 is not supported in Metal MSL 2.3".to_owned(),
        });
    }
    if module.capabilities().uses_bf16() {
        return Err(IrError::UnsupportedByTarget {
            target: "msl-2.3",
            detail: "bf16 (bfloat) requires Metal 3.1 and is not supported in MSL 2.3".to_owned(),
        });
    }

    ws.clear_text();
    let mut w = AlignedTextWriter::new(&mut ws.text_out);

    w.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");

    // 1. Uniform structs
    for (i, b) in module.bindings().iter().enumerate() {
        if matches!(b.kind, BindingKind::Uniform { .. }) {
            writeln!(w, "struct _UniformBlock{i} {{").map_err(fmt_err)?;
            for field in module.uniform_fields(BindingId(u16::try_from(i).unwrap_or(0))) {
                w.push_str("    ");
                match field.ty {
                    IrType::Vec3(
                        s @ (ScalarType::F32 | ScalarType::I32 | ScalarType::U32 | ScalarType::F16),
                    ) => {
                        // MSL `float3` has `sizeof == 16`, whereas std140/WGSL/SPIR-V place a
                        // following scalar at offset +12. `alignas(align) packed_<T>3` matches
                        // exact `UniformField::offset` bytes across all targets.
                        write!(
                            w,
                            "alignas({}) packed_{}3",
                            field.ty.alignment(),
                            s.msl_token()
                        )
                        .map_err(fmt_err)?;
                    }
                    ty if ty.alignment() < 4 => {
                        // `ComputeBuilder::uniform_buffer` enforces minimum 4-byte alignment so
                        // sub-4-byte scalars (`half`) match SPIR-V/WGSL/HLSL byte offsets.
                        w.push_str("alignas(4) ");
                        write_msl_type(&mut w, ty)?;
                    }
                    _ => write_msl_type(&mut w, field.ty)?,
                }
                writeln!(w, " {};", module.str(field.name)).map_err(fmt_err)?;
            }
            w.push_str("};\n\n");
        }
    }

    // 2. Kernel signature
    let used = UsedBuiltins::scan(module);
    writeln!(w, "kernel void {}(", module.entry_point()).map_err(fmt_err)?;
    let mut first = true;
    for (i, b) in module.bindings().iter().enumerate() {
        if !first {
            w.push_str(",\n");
        }
        first = false;
        let name = module.str(b.name);
        w.push_str("    ");
        match b.kind {
            BindingKind::Storage { elem_type, access } => {
                match access {
                    BufferAccess::ReadOnly => w.push_str("device const "),
                    BufferAccess::ReadWrite => w.push_str("device "),
                }
                write_msl_type(&mut w, elem_type)?;
                write!(w, "* {name} [[buffer({i})]]").map_err(fmt_err)?;
            }
            BindingKind::Uniform { .. } => {
                write!(w, "constant _UniformBlock{i}& {name} [[buffer({i})]]").map_err(fmt_err)?;
            }
        }
    }
    let mut push_builtin = |w: &mut AlignedTextWriter<'_>, decl: &str| {
        if !first {
            w.push_str(",\n");
        }
        first = false;
        w.push_str("    ");
        w.push_str(decl);
    };
    if used.global_id {
        push_builtin(&mut w, "uint3 _gid [[thread_position_in_grid]]");
    }
    if used.local_id {
        push_builtin(&mut w, "uint3 _lid [[thread_position_in_threadgroup]]");
    }
    if used.workgroup_id {
        push_builtin(&mut w, "uint3 _wid [[threadgroup_position_in_grid]]");
    }
    if used.num_workgroups {
        push_builtin(&mut w, "uint3 _nwg [[threadgroups_per_grid]]");
    }
    if used.local_index {
        push_builtin(&mut w, "uint _lidx [[thread_index_in_threadgroup]]");
    }
    w.push_str("\n) {\n");

    // 3. Workgroup (threadgroup) shared arrays inside kernel body
    for s in module.shared_arrays() {
        w.push_str("    threadgroup ");
        write_msl_type(&mut w, IrType::Scalar(s.elem_type))?;
        writeln!(w, " {}[{}];", module.str(s.name), s.len).map_err(fmt_err)?;
    }

    // 4. Local variables (deterministically zero-initialized)
    for (vi, vdecl) in module.vars().iter().enumerate() {
        w.push_str("    ");
        write_msl_type(&mut w, vdecl.ty)?;
        write!(w, " _l{vi} = ").map_err(fmt_err)?;
        write_msl_type(&mut w, vdecl.ty)?;
        w.push_str("(0);\n");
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
            Inst::ConstF64 { .. } => {
                return Err(IrError::UnsupportedByTarget {
                    target: "msl-2.3",
                    detail: "f64 constant in Metal MSL 2.3".to_owned(),
                });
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
                    BuiltinId::NumWorkgroupsX => "_nwg.x",
                    BuiltinId::NumWorkgroupsY => "_nwg.y",
                    BuiltinId::NumWorkgroupsZ => "_nwg.z",
                    BuiltinId::LocalIndex => "_lidx",
                };
                writeln!(w, "const uint _v{} = {expr};", dst.0).map_err(fmt_err)?;
            }
            Inst::LoadStorage {
                dst,
                binding,
                index,
            } => {
                write_indent(&mut w, indent);
                let bname = module.str(module.bindings()[binding.0 as usize].name);
                w.push_str("const ");
                write_msl_type(&mut w, module.value_type(dst))?;
                writeln!(w, " _v{} = {bname}[_v{}];", dst.0, index.0).map_err(fmt_err)?;
            }
            Inst::StoreStorage {
                binding,
                index,
                value,
            } => {
                write_indent(&mut w, indent);
                let bname = module.str(module.bindings()[binding.0 as usize].name);
                writeln!(w, "{bname}[_v{}] = _v{};", index.0, value.0).map_err(fmt_err)?;
            }
            Inst::LoadUniform {
                dst,
                binding,
                field,
            } => {
                write_indent(&mut w, indent);
                let bname = module.str(module.bindings()[binding.0 as usize].name);
                let fname = module.str(module.uniform_fields(binding)[usize::from(field)].name);
                let dst_ty = module.value_type(dst);
                w.push_str("const ");
                write_msl_type(&mut w, dst_ty)?;
                match dst_ty {
                    IrType::Vec3(
                        ScalarType::F32 | ScalarType::I32 | ScalarType::U32 | ScalarType::F16,
                    ) => {
                        write!(w, " _v{} = ", dst.0).map_err(fmt_err)?;
                        write_msl_type(&mut w, dst_ty)?;
                        writeln!(w, "({bname}.{fname});").map_err(fmt_err)?;
                    }
                    _ => {
                        writeln!(w, " _v{} = {bname}.{fname};", dst.0).map_err(fmt_err)?;
                    }
                }
            }
            Inst::LoadShared { dst, shared, index } => {
                write_indent(&mut w, indent);
                let sname = module.str(module.shared_arrays()[shared.0 as usize].name);
                w.push_str("const ");
                write_msl_type(&mut w, module.value_type(dst))?;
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
                write_msl_type(&mut w, module.value_type(dst))?;
                writeln!(w, " _v{} = _l{};", dst.0, var.0).map_err(fmt_err)?;
            }
            Inst::Binary { dst, op, lhs, rhs } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                let ty = module.value_type(dst);
                write_msl_type(&mut w, ty)?;
                match op {
                    BinaryOp::Min => {
                        writeln!(w, " _v{} = min(_v{}, _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
                    }
                    BinaryOp::Max => {
                        writeln!(w, " _v{} = max(_v{}, _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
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
                write_indent(&mut w, indent);
                let sty = module.value_type(src);
                w.push_str("const ");
                write_msl_type(&mut w, sty)?;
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
                    UnaryOp::Round => writeln!(w, " _v{} = rint(_v{});", dst.0, src.0),
                    UnaryOp::Trunc => writeln!(w, " _v{} = trunc(_v{});", dst.0, src.0),
                    UnaryOp::Fract => writeln!(w, " _v{} = fract(_v{});", dst.0, src.0),
                }
                .map_err(fmt_err)?;
            }
            Inst::Fma { dst, a, b, c } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_msl_type(&mut w, module.value_type(dst))?;
                writeln!(w, " _v{} = fma(_v{}, _v{}, _v{});", dst.0, a.0, b.0, c.0)
                    .map_err(fmt_err)?;
            }
            Inst::Clamp { dst, x, lo, hi } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_msl_type(&mut w, module.value_type(dst))?;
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
                write_msl_type(&mut w, module.value_type(dst))?;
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
                write_msl_type(&mut w, IrType::Scalar(to))?;
                write!(w, " _v{} = static_cast<", dst.0).map_err(fmt_err)?;
                write_msl_type(&mut w, IrType::Scalar(to))?;
                writeln!(w, ">(_v{});", src.0).map_err(fmt_err)?;
            }
            Inst::Bitcast { dst, src, to } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_msl_type(&mut w, IrType::Scalar(to))?;
                write!(w, " _v{} = as_type<", dst.0).map_err(fmt_err)?;
                write_msl_type(&mut w, IrType::Scalar(to))?;
                writeln!(w, ">(_v{});", src.0).map_err(fmt_err)?;
            }
            Inst::VecConstruct { dst, ty, elems } => {
                write_indent(&mut w, indent);
                w.push_str("const ");
                write_msl_type(&mut w, ty)?;
                write!(w, " _v{} = ", dst.0).map_err(fmt_err)?;
                write_msl_type(&mut w, ty)?;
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
                write_msl_type(&mut w, module.value_type(dst))?;
                let comp = ["x", "y", "z", "w"][usize::from(lane)];
                writeln!(w, " _v{} = _v{}.{comp};", dst.0, vec.0).map_err(fmt_err)?;
            }
            Inst::WorkgroupBarrier => {
                write_indent(&mut w, indent);
                w.push_str("threadgroup_barrier(mem_flags::mem_threadgroup);\n");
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
