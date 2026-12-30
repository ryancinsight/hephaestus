//! Direct zero-copy WGSL emitter over `mnemosyne-arena` [`EmitWorkspace`].

use core::fmt::Write as _;

use crate::arena::{AlignedTextWriter, EmitWorkspace};
use crate::error::{IrError, Result};
use crate::ir::{
    BinaryOp, BindingId, BindingKind, BufferAccess, BuiltinId, CompareOp, ComputeModule, Inst,
    LogicalOp, UnaryOp,
};
use crate::scalar::{IrType, ScalarType};
use crate::targets::UsedBuiltins;

fn write_wgsl_type(w: &mut AlignedTextWriter<'_>, ty: IrType) -> Result<()> {
    let s = ty.scalar();
    if s == ScalarType::Bf16 {
        return Err(IrError::UnsupportedByTarget {
            target: "wgsl-ir",
            detail: "native bf16 scalar is not supported in WGSL".to_owned(),
        });
    }
    let tok = s.wgsl_token();
    let res = match ty {
        IrType::Scalar(_) => write!(w, "{tok}"),
        IrType::Vec2(_) => write!(w, "vec2<{tok}>"),
        IrType::Vec3(_) => write!(w, "vec3<{tok}>"),
        IrType::Vec4(_) => write!(w, "vec4<{tok}>"),
    };
    res.map_err(|e| IrError::EmitFailed {
        target: "wgsl-ir",
        detail: e.to_string(),
    })
}

fn write_indent(w: &mut AlignedTextWriter<'_>, depth: usize) {
    for _ in 0..depth {
        w.push_str("    ");
    }
}

fn fmt_err(e: core::fmt::Error) -> IrError {
    IrError::EmitFailed {
        target: "wgsl-ir",
        detail: e.to_string(),
    }
}

fn write_f32_lit(w: &mut AlignedTextWriter<'_>, bits: u32) -> Result<()> {
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        write!(w, "bitcast<f32>(0x{bits:08x}u)").map_err(fmt_err)
    } else if v == 0.0 {
        if bits == 0x8000_0000 {
            w.push_str("-0.0");
        } else {
            w.push_str("0.0");
        }
        Ok(())
    } else {
        write!(w, "{v:?}f").map_err(fmt_err)
    }
}

/// Emit `module` directly to WGSL inside `ws.text_out`, returning a zero-copy `&str`.
///
/// # Errors
/// Returns [`IrError`] if `module` uses a scalar unsupported by standard WGSL (such as `bf16` or `f64`).
pub fn emit_wgsl<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<&'a str> {
    if module.capabilities().uses_bf16() {
        return Err(IrError::UnsupportedByTarget {
            target: "wgsl-ir",
            detail: "bf16 is not supported in WGSL".to_owned(),
        });
    }
    if module.capabilities().uses_f64() {
        return Err(IrError::UnsupportedByTarget {
            target: "wgsl-ir",
            detail: "f64 is not supported in standard WGSL".to_owned(),
        });
    }

    ws.clear_text();
    let mut w = AlignedTextWriter::new(&mut ws.text_out);

    if module.capabilities().uses_f16() {
        w.push_str("enable f16;\n");
    }

    // 1. Uniform structs & bindings
    for (i, b) in module.bindings().iter().enumerate() {
        let name = module.str(b.name);
        match b.kind {
            BindingKind::Storage { elem_type, access } => {
                let acc = match access {
                    BufferAccess::ReadOnly => "read",
                    BufferAccess::ReadWrite => "read_write",
                };
                write!(
                    w,
                    "@group({}) @binding({}) var<storage, {acc}> {name}: array<",
                    b.group, b.binding
                )
                .map_err(fmt_err)?;
                write_wgsl_type(&mut w, elem_type)?;
                w.push_str(">;\n");
            }
            BindingKind::Uniform { .. } => {
                writeln!(w, "struct _UniformBlock{i} {{").map_err(fmt_err)?;
                for field in module.uniform_fields(BindingId(u16::try_from(i).unwrap_or(0))) {
                    // `ComputeBuilder::uniform_buffer` enforces minimum 4-byte alignment so
                    // HLSL `packoffset` and SPIR-V/MSL/WGSL uniform layouts agree byte-for-byte.
                    // Sub-4-byte scalars (`f16`) need explicit `@align(4)` in WGSL.
                    if field.ty.alignment() < 4 {
                        write!(w, "    @align(4) {}: ", module.str(field.name)).map_err(fmt_err)?;
                    } else {
                        write!(w, "    {}: ", module.str(field.name)).map_err(fmt_err)?;
                    }
                    write_wgsl_type(&mut w, field.ty)?;
                    w.push_str(",\n");
                }
                w.push_str("};\n");
                writeln!(
                    w,
                    "@group({}) @binding({}) var<uniform> {name}: _UniformBlock{i};",
                    b.group, b.binding
                )
                .map_err(fmt_err)?;
            }
        }
    }

    // 2. Workgroup shared arrays
    for s in module.shared_arrays() {
        write!(w, "var<workgroup> {}: array<", module.str(s.name)).map_err(fmt_err)?;
        write_wgsl_type(&mut w, IrType::Scalar(s.elem_type))?;
        writeln!(w, ", {}>;", s.len).map_err(fmt_err)?;
    }

    // 3. Entry point signature
    let wg = module.workgroup_size();
    let used = UsedBuiltins::scan(module);
    writeln!(
        w,
        "\n@compute @workgroup_size({}, {}, {})",
        wg.x, wg.y, wg.z
    )
    .map_err(fmt_err)?;
    write!(w, "fn {}(", module.entry_point()).map_err(fmt_err)?;
    let mut first_param = true;
    let mut push_param = |w: &mut AlignedTextWriter<'_>, decl: &str| {
        if !first_param {
            w.push_str(", ");
        }
        first_param = false;
        w.push_str(decl);
    };
    if used.global_id {
        push_param(&mut w, "@builtin(global_invocation_id) _gid: vec3<u32>");
    }
    if used.local_id {
        push_param(&mut w, "@builtin(local_invocation_id) _lid: vec3<u32>");
    }
    if used.workgroup_id {
        push_param(&mut w, "@builtin(workgroup_id) _wid: vec3<u32>");
    }
    if used.num_workgroups {
        push_param(&mut w, "@builtin(num_workgroups) _nwg: vec3<u32>");
    }
    if used.local_index {
        push_param(&mut w, "@builtin(local_invocation_index) _lidx: u32");
    }
    w.push_str(") {\n");

    // 4. Local variable declarations (deterministically zero-initialized)
    for (vi, vdecl) in module.vars().iter().enumerate() {
        write!(w, "    var _l{vi}: ").map_err(fmt_err)?;
        write_wgsl_type(&mut w, vdecl.ty)?;
        w.push_str(" = ");
        write_wgsl_type(&mut w, vdecl.ty)?;
        w.push_str("();\n");
    }

    // 5. Flat instruction stream
    let mut indent = 1usize;
    for &inst in module.instructions() {
        match inst {
            Inst::ConstBool { dst, val } => {
                write_indent(&mut w, indent);
                writeln!(w, "let _v{}: bool = {val};", dst.0).map_err(fmt_err)?;
            }
            Inst::ConstI32 { dst, val } => {
                write_indent(&mut w, indent);
                if val == i32::MIN {
                    writeln!(w, "let _v{}: i32 = (-2147483647i - 1i);", dst.0).map_err(fmt_err)?;
                } else {
                    writeln!(w, "let _v{}: i32 = {val}i;", dst.0).map_err(fmt_err)?;
                }
            }
            Inst::ConstU32 { dst, val } => {
                write_indent(&mut w, indent);
                writeln!(w, "let _v{}: u32 = {val}u;", dst.0).map_err(fmt_err)?;
            }
            Inst::ConstF32 { dst, bits } => {
                write_indent(&mut w, indent);
                write!(w, "let _v{}: f32 = ", dst.0).map_err(fmt_err)?;
                write_f32_lit(&mut w, bits)?;
                w.push_str(";\n");
            }
            Inst::ConstF64 { .. } => {
                return Err(IrError::UnsupportedByTarget {
                    target: "wgsl-ir",
                    detail: "f64 constant is not supported in standard WGSL".to_owned(),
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
                writeln!(w, "let _v{}: u32 = {expr};", dst.0).map_err(fmt_err)?;
            }
            Inst::LoadStorage {
                dst,
                binding,
                index,
            } => {
                write_indent(&mut w, indent);
                let bname = module.str(module.bindings()[binding.0 as usize].name);
                writeln!(w, "let _v{} = {bname}[_v{}];", dst.0, index.0).map_err(fmt_err)?;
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
                writeln!(w, "let _v{} = {bname}.{fname};", dst.0).map_err(fmt_err)?;
            }
            Inst::LoadShared { dst, shared, index } => {
                write_indent(&mut w, indent);
                let sname = module.str(module.shared_arrays()[shared.0 as usize].name);
                writeln!(w, "let _v{} = {sname}[_v{}];", dst.0, index.0).map_err(fmt_err)?;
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
                writeln!(w, "let _v{} = _l{};", dst.0, var.0).map_err(fmt_err)?;
            }
            Inst::Binary { dst, op, lhs, rhs } => {
                write_indent(&mut w, indent);
                let ty = module.value_type(dst);
                match op {
                    BinaryOp::Min => {
                        writeln!(w, "let _v{} = min(_v{}, _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
                    }
                    BinaryOp::Max => {
                        writeln!(w, "let _v{} = max(_v{}, _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
                    }
                    BinaryOp::Shl | BinaryOp::Shr if ty.scalar() == ScalarType::I32 => {
                        // WGSL requires unsigned shift counts (`u32` / `vecN<u32>`) even for `i32` LHS.
                        let sym = if op == BinaryOp::Shl { "<<" } else { ">>" };
                        let u_ty = IrType::from_lanes(ScalarType::U32, ty.lanes())
                            .unwrap_or(IrType::Scalar(ScalarType::U32));
                        write!(w, "let _v{} = (_v{} {sym} ", dst.0, lhs.0).map_err(fmt_err)?;
                        write_wgsl_type(&mut w, u_ty)?;
                        writeln!(w, "(_v{}));", rhs.0).map_err(fmt_err)?;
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
                        writeln!(w, "let _v{} = (_v{} {sym} _v{});", dst.0, lhs.0, rhs.0)
                            .map_err(fmt_err)?;
                    }
                }
            }
            Inst::Unary { dst, op, src } => {
                write_indent(&mut w, indent);
                let sty = module.value_type(src);
                match op {
                    UnaryOp::Neg => writeln!(w, "let _v{} = (-_v{});", dst.0, src.0),
                    UnaryOp::Not => {
                        if sty.scalar() == ScalarType::Bool {
                            writeln!(w, "let _v{} = (!_v{});", dst.0, src.0)
                        } else {
                            writeln!(w, "let _v{} = (~_v{});", dst.0, src.0)
                        }
                    }
                    UnaryOp::Abs => writeln!(w, "let _v{} = abs(_v{});", dst.0, src.0),
                    UnaryOp::Sqrt => writeln!(w, "let _v{} = sqrt(_v{});", dst.0, src.0),
                    UnaryOp::Rsqrt => writeln!(w, "let _v{} = inverseSqrt(_v{});", dst.0, src.0),
                    UnaryOp::Exp => writeln!(w, "let _v{} = exp(_v{});", dst.0, src.0),
                    UnaryOp::Exp2 => writeln!(w, "let _v{} = exp2(_v{});", dst.0, src.0),
                    UnaryOp::Ln => writeln!(w, "let _v{} = log(_v{});", dst.0, src.0),
                    UnaryOp::Log2 => writeln!(w, "let _v{} = log2(_v{});", dst.0, src.0),
                    UnaryOp::Sin => writeln!(w, "let _v{} = sin(_v{});", dst.0, src.0),
                    UnaryOp::Cos => writeln!(w, "let _v{} = cos(_v{});", dst.0, src.0),
                    UnaryOp::Tan => writeln!(w, "let _v{} = tan(_v{});", dst.0, src.0),
                    UnaryOp::Tanh => writeln!(w, "let _v{} = tanh(_v{});", dst.0, src.0),
                    UnaryOp::Floor => writeln!(w, "let _v{} = floor(_v{});", dst.0, src.0),
                    UnaryOp::Ceil => writeln!(w, "let _v{} = ceil(_v{});", dst.0, src.0),
                    UnaryOp::Round => writeln!(w, "let _v{} = round(_v{});", dst.0, src.0),
                    UnaryOp::Trunc => writeln!(w, "let _v{} = trunc(_v{});", dst.0, src.0),
                    UnaryOp::Fract => writeln!(w, "let _v{} = fract(_v{});", dst.0, src.0),
                }
                .map_err(fmt_err)?;
            }
            Inst::Fma { dst, a, b, c } => {
                write_indent(&mut w, indent);
                writeln!(w, "let _v{} = fma(_v{}, _v{}, _v{});", dst.0, a.0, b.0, c.0)
                    .map_err(fmt_err)?;
            }
            Inst::Clamp { dst, x, lo, hi } => {
                write_indent(&mut w, indent);
                writeln!(
                    w,
                    "let _v{} = clamp(_v{}, _v{}, _v{});",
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
                // WGSL `select(f, t, cond)` places false FIRST and true SECOND.
                write_indent(&mut w, indent);
                writeln!(
                    w,
                    "let _v{} = select(_v{}, _v{}, _v{});",
                    dst.0, on_false.0, on_true.0, cond.0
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
                writeln!(w, "let _v{} = (_v{} {sym} _v{});", dst.0, lhs.0, rhs.0)
                    .map_err(fmt_err)?;
            }
            Inst::Logical { dst, op, lhs, rhs } => {
                write_indent(&mut w, indent);
                let sym = match op {
                    LogicalOp::And => "&&",
                    LogicalOp::Or => "||",
                };
                writeln!(w, "let _v{} = (_v{} {sym} _v{});", dst.0, lhs.0, rhs.0)
                    .map_err(fmt_err)?;
            }
            Inst::Cast { dst, src, to } => {
                write_indent(&mut w, indent);
                write!(w, "let _v{} = ", dst.0).map_err(fmt_err)?;
                write_wgsl_type(&mut w, IrType::Scalar(to))?;
                writeln!(w, "(_v{});", src.0).map_err(fmt_err)?;
            }
            Inst::Bitcast { dst, src, to } => {
                write_indent(&mut w, indent);
                write!(w, "let _v{} = bitcast<", dst.0).map_err(fmt_err)?;
                write_wgsl_type(&mut w, IrType::Scalar(to))?;
                writeln!(w, ">(_v{});", src.0).map_err(fmt_err)?;
            }
            Inst::VecConstruct { dst, ty, elems } => {
                write_indent(&mut w, indent);
                write!(w, "let _v{} = ", dst.0).map_err(fmt_err)?;
                write_wgsl_type(&mut w, ty)?;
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
                let comp = ["x", "y", "z", "w"][usize::from(lane)];
                writeln!(w, "let _v{} = _v{}.{comp};", dst.0, vec.0).map_err(fmt_err)?;
            }
            Inst::WorkgroupBarrier => {
                write_indent(&mut w, indent);
                w.push_str("workgroupBarrier();\n");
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
                    "for (_l{} = _v{}; _l{} < _v{}; _l{} = _l{} + _v{}) {{",
                    var.0, start.0, var.0, end.0, var.0, var.0, step.0
                )
                .map_err(fmt_err)?;
                indent += 1;
            }
            Inst::Loop => {
                write_indent(&mut w, indent);
                w.push_str("loop {\n");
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
