//! Direct zero-copy NVIDIA PTX 7.8 (`sm_75`, 64-bit addressing) emitter over
//! `mnemosyne-arena` [`EmitWorkspace`].

use core::fmt::Write as _;

use crate::arena::{AlignedTextWriter, EmitWorkspace};
use crate::error::{IrError, Result};
use crate::ir::{
    BinaryOp, BindingId, BindingKind, BuiltinId, CompareOp, ComputeModule, Inst, LogicalOp,
    UnaryOp, VarId,
};
use crate::scalar::{IrType, ScalarType, ValueId};

fn fmt_err(e: core::fmt::Error) -> IrError {
    IrError::EmitFailed {
        target: "ptx-7.8",
        detail: e.to_string(),
    }
}

fn require_scalar(ty: IrType) -> Result<ScalarType> {
    if ty.lanes() != 1 {
        return Err(IrError::UnsupportedByTarget {
            target: "ptx-7.8",
            detail: format!("vector type {ty:?} in PTX emitter (scalarize lanes first)"),
        });
    }
    Ok(ty.scalar())
}

fn ptx_reg_ty(s: ScalarType) -> Result<&'static str> {
    match s {
        ScalarType::Bool => Ok(".pred"),
        ScalarType::I32 => Ok(".s32"),
        ScalarType::U32 => Ok(".u32"),
        ScalarType::F32 => Ok(".f32"),
        ScalarType::F64 => Ok(".f64"),
        ScalarType::F16 | ScalarType::Bf16 => Err(IrError::UnsupportedByTarget {
            target: "ptx-7.8",
            detail: format!("scalar {s:?} register lowering in baseline PTX emitter"),
        }),
    }
}

fn ptx_reg_prefix(s: ScalarType) -> &'static str {
    match s {
        ScalarType::Bool => "%p_v",
        ScalarType::I32 => "%s_v",
        ScalarType::U32 => "%u_v",
        ScalarType::F32 => "%f_v",
        ScalarType::F64 => "%d_v",
        ScalarType::F16 | ScalarType::Bf16 => "%h_v",
    }
}

fn ptx_local_prefix(s: ScalarType) -> &'static str {
    match s {
        ScalarType::Bool => "%p_l",
        ScalarType::I32 => "%s_l",
        ScalarType::U32 => "%u_l",
        ScalarType::F32 => "%f_l",
        ScalarType::F64 => "%d_l",
        ScalarType::F16 | ScalarType::Bf16 => "%h_l",
    }
}

#[derive(Clone, Copy)]
enum PtxControl {
    If {
        else_label: u32,
        end_label: u32,
        in_else: bool,
    },
    For {
        var: VarId,
        var_scalar: ScalarType,
        step: ValueId,
        head_label: u32,
        end_label: u32,
    },
    Loop {
        head_label: u32,
        end_label: u32,
    },
}

/// Inline stack of up to 16 control-flow frames, spilling to a `Vec` only for deeper nesting.
struct PtxControlStack {
    inline: [Option<PtxControl>; 16],
    inline_len: usize,
    overflow: Vec<PtxControl>,
}

impl PtxControlStack {
    const fn new() -> Self {
        Self {
            inline: [None; 16],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, frame: PtxControl) {
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = Some(frame);
            self.inline_len += 1;
        } else {
            self.overflow.push(frame);
        }
    }

    fn pop(&mut self) -> Option<PtxControl> {
        if let Some(frame) = self.overflow.pop() {
            return Some(frame);
        }
        if self.inline_len > 0 {
            self.inline_len -= 1;
            return self.inline[self.inline_len].take();
        }
        None
    }

    fn last_mut(&mut self) -> Option<&mut PtxControl> {
        if !self.overflow.is_empty() {
            return self.overflow.last_mut();
        }
        if self.inline_len > 0 {
            return self.inline[self.inline_len - 1].as_mut();
        }
        None
    }

    fn find_loop_end(&self) -> Option<u32> {
        for f in self.overflow.iter().rev() {
            if let PtxControl::Loop { end_label, .. } = f {
                return Some(*end_label);
            }
        }
        for slot in self.inline[..self.inline_len].iter().rev() {
            if let Some(PtxControl::Loop { end_label, .. }) = slot {
                return Some(*end_label);
            }
        }
        None
    }
}

/// Emit `module` directly to NVIDIA PTX 7.8 (`sm_75`, 64-bit) inside `ws.text_out`,
/// returning a zero-copy `&str`.
///
/// # Errors
/// Returns [`IrError`] if `module` uses vector or half-precision constructs
/// unsupported by the scalar PTX emitter.
pub fn emit_ptx<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<&'a str> {
    if module.capabilities().uses_vectors() {
        return Err(IrError::UnsupportedByTarget {
            target: "ptx-7.8",
            detail: "vector operations are not supported by the scalar PTX 7.8 emitter".to_owned(),
        });
    }
    if module.capabilities().uses_f16() || module.capabilities().uses_bf16() {
        return Err(IrError::UnsupportedByTarget {
            target: "ptx-7.8",
            detail: "f16/bf16 scalar operations are not yet supported in PTX 7.8 emitter"
                .to_owned(),
        });
    }

    ws.clear_text();
    let mut w = AlignedTextWriter::new(&mut ws.text_out);

    w.push_str(".version 7.8\n.target sm_75\n.address_size 64\n\n");

    // 1. Entry point & kernel parameters (64-bit device pointers for storage & uniform blocks)
    writeln!(w, ".visible .entry {}(", module.entry_point()).map_err(fmt_err)?;
    for (i, b) in module.bindings().iter().enumerate() {
        let comma = if i + 1 < module.bindings().len() {
            ","
        } else {
            ""
        };
        writeln!(w, "    .param .u64 param_{}{comma}", module.str(b.name)).map_err(fmt_err)?;
    }
    w.push_str(")\n{\n");

    // 2. Shared memory declarations (kernel-scoped via `$` separator, which is forbidden
    //    in IR identifiers, guaranteeing zero PTX keyword or multi-kernel link collisions)
    let entry = module.entry_point();
    for s in module.shared_arrays() {
        let bytes = s.len.saturating_mul(s.elem_type.byte_size());
        writeln!(
            w,
            "    .shared .align {} .b8 smem${entry}${}[{bytes}];",
            s.elem_type.alignment().max(4),
            module.str(s.name)
        )
        .map_err(fmt_err)?;
    }

    // 3. Scratch registers + pointer registers + SSA/local registers
    w.push_str("    .reg .pred %p_tmp, %p_tmp1;\n");
    w.push_str("    .reg .u32 %u_tmp0, %u_tmp1, %u_tmp2;\n");
    w.push_str("    .reg .u64 %rd_addr, %rd_off;\n");
    w.push_str("    .reg .s64 %rd_soff;\n");
    w.push_str("    .reg .f32 %f_tmp0, %f_tmp1;\n");
    w.push_str("    .reg .f64 %d_tmp0;\n");

    for (i, _) in module.bindings().iter().enumerate() {
        writeln!(w, "    .reg .u64 %rd_b{i};").map_err(fmt_err)?;
    }
    for (i, _) in module.shared_arrays().iter().enumerate() {
        writeln!(w, "    .reg .u64 %rd_s{i};").map_err(fmt_err)?;
    }
    for vi in 0..module.value_count() {
        let s = require_scalar(module.value_type(ValueId(u32::try_from(vi).unwrap_or(0))))?;
        let rty = ptx_reg_ty(s)?;
        writeln!(w, "    .reg {rty} {}{vi};", ptx_reg_prefix(s)).map_err(fmt_err)?;
    }
    for (li, vdecl) in module.vars().iter().enumerate() {
        let s = require_scalar(vdecl.ty)?;
        let rty = ptx_reg_ty(s)?;
        writeln!(w, "    .reg {rty} {}{li};", ptx_local_prefix(s)).map_err(fmt_err)?;
    }

    // 4. Load parameter base pointers & shared memory base addresses
    for (i, b) in module.bindings().iter().enumerate() {
        writeln!(
            w,
            "    ld.param.u64 %rd_b{i}, [param_{}];",
            module.str(b.name)
        )
        .map_err(fmt_err)?;
    }
    for (i, s) in module.shared_arrays().iter().enumerate() {
        writeln!(
            w,
            "    mov.u64 %rd_s{i}, smem${entry}${};",
            module.str(s.name)
        )
        .map_err(fmt_err)?;
    }

    // 4b. Deterministically zero-initialize all local variable registers
    for (li, vdecl) in module.vars().iter().enumerate() {
        let s = require_scalar(vdecl.ty)?;
        match s {
            ScalarType::Bool => writeln!(
                w,
                "    mov.u32 %u_tmp0, 0;\n    setp.ne.u32 %p_l{li}, %u_tmp0, 0;"
            ),
            ScalarType::I32 => writeln!(w, "    mov.s32 %s_l{li}, 0;"),
            ScalarType::U32 => writeln!(w, "    mov.u32 %u_l{li}, 0;"),
            ScalarType::F32 => writeln!(w, "    mov.f32 %f_l{li}, 0f00000000;"),
            ScalarType::F64 => writeln!(w, "    mov.f64 %d_l{li}, 0d0000000000000000;"),
            ScalarType::F16 | ScalarType::Bf16 => {
                return Err(IrError::UnsupportedByTarget {
                    target: "ptx-7.8",
                    detail: format!("scalar {s:?} register lowering in baseline PTX emitter"),
                });
            }
        }
        .map_err(fmt_err)?;
    }

    let val_reg = |id: ValueId| -> (&'static str, u32) {
        (ptx_reg_prefix(module.value_type(id).scalar()), id.0)
    };

    let mut next_label = 0u32;
    let mut fresh_label = || {
        let l = next_label;
        next_label += 1;
        l
    };
    let mut cf_stack = PtxControlStack::new();

    // 5. Flat instruction stream
    for &inst in module.instructions() {
        match inst {
            Inst::ConstBool { dst, val } => {
                let imm = u32::from(val);
                writeln!(
                    w,
                    "    mov.u32 %u_tmp0, {imm};\n    setp.ne.u32 %p_v{}, %u_tmp0, 0;",
                    dst.0
                )
                .map_err(fmt_err)?;
            }
            Inst::ConstI32 { dst, val } => {
                writeln!(w, "    mov.s32 %s_v{}, {val};", dst.0).map_err(fmt_err)?;
            }
            Inst::ConstU32 { dst, val } => {
                writeln!(w, "    mov.u32 %u_v{}, {val};", dst.0).map_err(fmt_err)?;
            }
            Inst::ConstF32 { dst, bits } => {
                writeln!(w, "    mov.f32 %f_v{}, 0f{bits:08X};", dst.0).map_err(fmt_err)?;
            }
            Inst::ConstF64 { dst, bits } => {
                writeln!(w, "    mov.f64 %d_v{}, 0d{bits:016X};", dst.0).map_err(fmt_err)?;
            }
            Inst::Builtin { dst, builtin } => match builtin {
                BuiltinId::GlobalIdX => {
                    writeln!(
                        w,
                        "    mov.u32 %u_tmp0, %ctaid.x;\n    mov.u32 %u_tmp1, %ntid.x;\n    mov.u32 %u_tmp2, %tid.x;\n    mad.lo.u32 %u_v{}, %u_tmp0, %u_tmp1, %u_tmp2;",
                        dst.0
                    )
                    .map_err(fmt_err)?;
                }
                BuiltinId::GlobalIdY => {
                    writeln!(
                        w,
                        "    mov.u32 %u_tmp0, %ctaid.y;\n    mov.u32 %u_tmp1, %ntid.y;\n    mov.u32 %u_tmp2, %tid.y;\n    mad.lo.u32 %u_v{}, %u_tmp0, %u_tmp1, %u_tmp2;",
                        dst.0
                    )
                    .map_err(fmt_err)?;
                }
                BuiltinId::GlobalIdZ => {
                    writeln!(
                        w,
                        "    mov.u32 %u_tmp0, %ctaid.z;\n    mov.u32 %u_tmp1, %ntid.z;\n    mov.u32 %u_tmp2, %tid.z;\n    mad.lo.u32 %u_v{}, %u_tmp0, %u_tmp1, %u_tmp2;",
                        dst.0
                    )
                    .map_err(fmt_err)?;
                }
                BuiltinId::LocalIdX => {
                    writeln!(w, "    mov.u32 %u_v{}, %tid.x;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::LocalIdY => {
                    writeln!(w, "    mov.u32 %u_v{}, %tid.y;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::LocalIdZ => {
                    writeln!(w, "    mov.u32 %u_v{}, %tid.z;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::WorkgroupIdX => {
                    writeln!(w, "    mov.u32 %u_v{}, %ctaid.x;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::WorkgroupIdY => {
                    writeln!(w, "    mov.u32 %u_v{}, %ctaid.y;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::WorkgroupIdZ => {
                    writeln!(w, "    mov.u32 %u_v{}, %ctaid.z;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::NumWorkgroupsX => {
                    writeln!(w, "    mov.u32 %u_v{}, %nctaid.x;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::NumWorkgroupsY => {
                    writeln!(w, "    mov.u32 %u_v{}, %nctaid.y;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::NumWorkgroupsZ => {
                    writeln!(w, "    mov.u32 %u_v{}, %nctaid.z;", dst.0).map_err(fmt_err)?;
                }
                BuiltinId::LocalIndex => {
                    let wg = module.workgroup_size();
                    writeln!(
                        w,
                        "    mov.u32 %u_tmp0, %tid.z;\n    mul.lo.u32 %u_tmp0, %u_tmp0, {};\n    mov.u32 %u_tmp1, %tid.y;\n    add.u32 %u_tmp0, %u_tmp0, %u_tmp1;\n    mul.lo.u32 %u_tmp0, %u_tmp0, {};\n    mov.u32 %u_tmp2, %tid.x;\n    add.u32 %u_v{}, %u_tmp0, %u_tmp2;",
                        wg.y, wg.x, dst.0
                    )
                    .map_err(fmt_err)?;
                }
            },
            Inst::LoadStorage {
                dst,
                binding,
                index,
            } => {
                let s = require_scalar(module.value_type(dst))?;
                let rty = ptx_reg_ty(s)?;
                let stride = s.byte_size();
                let idx_s = module.value_type(index).scalar();
                let (ip, ii) = val_reg(index);
                let (dp, di) = val_reg(dst);
                if idx_s.is_signed_int() {
                    writeln!(
                        w,
                        "    mul.wide.s32 %rd_soff, {ip}{ii}, {stride};\n    mov.b64 %rd_off, %rd_soff;\n    add.u64 %rd_addr, %rd_b{}, %rd_off;\n    ld.global{rty} {dp}{di}, [%rd_addr];",
                        binding.0
                    )
                    .map_err(fmt_err)?;
                } else {
                    writeln!(
                        w,
                        "    mul.wide.u32 %rd_off, {ip}{ii}, {stride};\n    add.u64 %rd_addr, %rd_b{}, %rd_off;\n    ld.global{rty} {dp}{di}, [%rd_addr];",
                        binding.0
                    )
                    .map_err(fmt_err)?;
                }
            }
            Inst::StoreStorage {
                binding,
                index,
                value,
            } => {
                let s = require_scalar(module.value_type(value))?;
                let rty = ptx_reg_ty(s)?;
                let stride = s.byte_size();
                let idx_s = module.value_type(index).scalar();
                let (ip, ii) = val_reg(index);
                let (vp, vi) = val_reg(value);
                if idx_s.is_signed_int() {
                    writeln!(
                        w,
                        "    mul.wide.s32 %rd_soff, {ip}{ii}, {stride};\n    mov.b64 %rd_off, %rd_soff;\n    add.u64 %rd_addr, %rd_b{}, %rd_off;\n    st.global{rty} [%rd_addr], {vp}{vi};",
                        binding.0
                    )
                    .map_err(fmt_err)?;
                } else {
                    writeln!(
                        w,
                        "    mul.wide.u32 %rd_off, {ip}{ii}, {stride};\n    add.u64 %rd_addr, %rd_b{}, %rd_off;\n    st.global{rty} [%rd_addr], {vp}{vi};",
                        binding.0
                    )
                    .map_err(fmt_err)?;
                }
            }
            Inst::LoadUniform {
                dst,
                binding,
                field,
            } => {
                let s = require_scalar(module.value_type(dst))?;
                let rty = ptx_reg_ty(s)?;
                let off = module.uniform_fields(binding)[usize::from(field)].offset;
                let (dp, di) = val_reg(dst);
                writeln!(
                    w,
                    "    ld.global{rty} {dp}{di}, [%rd_b{}+{off}];",
                    binding.0
                )
                .map_err(fmt_err)?;
            }
            Inst::LoadShared { dst, shared, index } => {
                let s = require_scalar(module.value_type(dst))?;
                let rty = ptx_reg_ty(s)?;
                let stride = s.byte_size();
                let idx_s = module.value_type(index).scalar();
                let (ip, ii) = val_reg(index);
                let (dp, di) = val_reg(dst);
                if idx_s.is_signed_int() {
                    writeln!(
                        w,
                        "    mul.wide.s32 %rd_soff, {ip}{ii}, {stride};\n    mov.b64 %rd_off, %rd_soff;\n    add.u64 %rd_addr, %rd_s{}, %rd_off;\n    ld.shared{rty} {dp}{di}, [%rd_addr];",
                        shared.0
                    )
                    .map_err(fmt_err)?;
                } else {
                    writeln!(
                        w,
                        "    mul.wide.u32 %rd_off, {ip}{ii}, {stride};\n    add.u64 %rd_addr, %rd_s{}, %rd_off;\n    ld.shared{rty} {dp}{di}, [%rd_addr];",
                        shared.0
                    )
                    .map_err(fmt_err)?;
                }
            }
            Inst::StoreShared {
                shared,
                index,
                value,
            } => {
                let s = require_scalar(module.value_type(value))?;
                let rty = ptx_reg_ty(s)?;
                let stride = s.byte_size();
                let idx_s = module.value_type(index).scalar();
                let (ip, ii) = val_reg(index);
                let (vp, vi) = val_reg(value);
                if idx_s.is_signed_int() {
                    writeln!(
                        w,
                        "    mul.wide.s32 %rd_soff, {ip}{ii}, {stride};\n    mov.b64 %rd_off, %rd_soff;\n    add.u64 %rd_addr, %rd_s{}, %rd_off;\n    st.shared{rty} [%rd_addr], {vp}{vi};",
                        shared.0
                    )
                    .map_err(fmt_err)?;
                } else {
                    writeln!(
                        w,
                        "    mul.wide.u32 %rd_off, {ip}{ii}, {stride};\n    add.u64 %rd_addr, %rd_s{}, %rd_off;\n    st.shared{rty} [%rd_addr], {vp}{vi};",
                        shared.0
                    )
                    .map_err(fmt_err)?;
                }
            }
            Inst::StoreVar { var, value } => {
                let s = require_scalar(module.value_type(value))?;
                let rty = ptx_reg_ty(s)?;
                let (vp, vi) = val_reg(value);
                writeln!(
                    w,
                    "    mov{rty} {}{}, {vp}{vi};",
                    ptx_local_prefix(s),
                    var.0
                )
                .map_err(fmt_err)?;
            }
            Inst::LoadVar { dst, var } => {
                let s = require_scalar(module.value_type(dst))?;
                let rty = ptx_reg_ty(s)?;
                let (dp, di) = val_reg(dst);
                writeln!(
                    w,
                    "    mov{rty} {dp}{di}, {}{};",
                    ptx_local_prefix(s),
                    var.0
                )
                .map_err(fmt_err)?;
            }
            Inst::Binary { dst, op, lhs, rhs } => {
                let s = require_scalar(module.value_type(dst))?;
                let rty = ptx_reg_ty(s)?;
                let (dp, di) = val_reg(dst);
                let (lp, li) = val_reg(lhs);
                let (rp, ri) = val_reg(rhs);
                match op {
                    BinaryOp::Add => writeln!(w, "    add{rty} {dp}{di}, {lp}{li}, {rp}{ri};"),
                    BinaryOp::Sub => writeln!(w, "    sub{rty} {dp}{di}, {lp}{li}, {rp}{ri};"),
                    BinaryOp::Mul => {
                        if s.is_float() {
                            writeln!(w, "    mul{rty} {dp}{di}, {lp}{li}, {rp}{ri};")
                        } else {
                            writeln!(w, "    mul.lo{rty} {dp}{di}, {lp}{li}, {rp}{ri};")
                        }
                    }
                    BinaryOp::Div => {
                        if s.is_float() {
                            writeln!(w, "    div.rn{rty} {dp}{di}, {lp}{li}, {rp}{ri};")
                        } else {
                            writeln!(w, "    div{rty} {dp}{di}, {lp}{li}, {rp}{ri};")
                        }
                    }
                    BinaryOp::Rem => {
                        if s.is_float() {
                            // PTX `rem` is integer-only; compute IEEE fmod(a, b) = a - trunc(a / b) * b.
                            let tmp = if s == ScalarType::F64 {
                                "%d_tmp0"
                            } else {
                                "%f_tmp0"
                            };
                            writeln!(
                                w,
                                "    div.rn{rty} {tmp}, {lp}{li}, {rp}{ri};\n    cvt.rzi{rty}{rty} {tmp}, {tmp};\n    neg{rty} {tmp}, {tmp};\n    fma.rn{rty} {dp}{di}, {tmp}, {rp}{ri}, {lp}{li};"
                            )
                        } else {
                            writeln!(w, "    rem{rty} {dp}{di}, {lp}{li}, {rp}{ri};")
                        }
                    }
                    BinaryOp::BitAnd => {
                        writeln!(w, "    and.b32 {dp}{di}, {lp}{li}, {rp}{ri};")
                    }
                    BinaryOp::BitOr => writeln!(w, "    or.b32 {dp}{di}, {lp}{li}, {rp}{ri};"),
                    BinaryOp::BitXor => {
                        writeln!(w, "    xor.b32 {dp}{di}, {lp}{li}, {rp}{ri};")
                    }
                    BinaryOp::Shl => {
                        if s.is_signed_int() {
                            // PTX `shl` requires a `.u32` shift amount operand.
                            writeln!(
                                w,
                                "    mov.b32 %u_tmp0, {rp}{ri};\n    shl.b32 {dp}{di}, {lp}{li}, %u_tmp0;"
                            )
                        } else {
                            writeln!(w, "    shl.b32 {dp}{di}, {lp}{li}, {rp}{ri};")
                        }
                    }
                    BinaryOp::Shr => {
                        if s.is_signed_int() {
                            // PTX `shr.s32` requires a `.u32` shift amount operand.
                            writeln!(
                                w,
                                "    mov.b32 %u_tmp0, {rp}{ri};\n    shr.s32 {dp}{di}, {lp}{li}, %u_tmp0;"
                            )
                        } else {
                            writeln!(w, "    shr.u32 {dp}{di}, {lp}{li}, {rp}{ri};")
                        }
                    }
                    BinaryOp::Min => writeln!(w, "    min{rty} {dp}{di}, {lp}{li}, {rp}{ri};"),
                    BinaryOp::Max => writeln!(w, "    max{rty} {dp}{di}, {lp}{li}, {rp}{ri};"),
                }
                .map_err(fmt_err)?;
            }
            Inst::Unary { dst, op, src } => {
                let s = require_scalar(module.value_type(dst))?;
                if s == ScalarType::F64
                    && matches!(
                        op,
                        UnaryOp::Exp
                            | UnaryOp::Exp2
                            | UnaryOp::Ln
                            | UnaryOp::Log2
                            | UnaryOp::Sin
                            | UnaryOp::Cos
                            | UnaryOp::Tan
                            | UnaryOp::Tanh
                    )
                {
                    return Err(IrError::UnsupportedByTarget {
                        target: "ptx-7.8",
                        detail: format!(
                            "f64 transcendental {op:?} has no native PTX instruction (requires libdevice)"
                        ),
                    });
                }
                let rty = ptx_reg_ty(s)?;
                let (dp, di) = val_reg(dst);
                let (sp, si) = val_reg(src);
                match op {
                    UnaryOp::Neg => writeln!(w, "    neg{rty} {dp}{di}, {sp}{si};"),
                    UnaryOp::Not => {
                        if s == ScalarType::Bool {
                            writeln!(w, "    not.pred {dp}{di}, {sp}{si};")
                        } else {
                            writeln!(w, "    not.b32 {dp}{di}, {sp}{si};")
                        }
                    }
                    UnaryOp::Abs => writeln!(w, "    abs{rty} {dp}{di}, {sp}{si};"),
                    UnaryOp::Sqrt => writeln!(w, "    sqrt.rn{rty} {dp}{di}, {sp}{si};"),
                    UnaryOp::Rsqrt => writeln!(w, "    rsqrt.approx{rty} {dp}{di}, {sp}{si};"),
                    UnaryOp::Exp2 => writeln!(w, "    ex2.approx.f32 {dp}{di}, {sp}{si};"),
                    UnaryOp::Log2 => writeln!(w, "    lg2.approx.f32 {dp}{di}, {sp}{si};"),
                    UnaryOp::Exp => {
                        // exp(x) = exp2(x * log2(e))
                        writeln!(
                            w,
                            "    mul.f32 %f_tmp0, {sp}{si}, 0f3FB8AA3B;\n    ex2.approx.f32 {dp}{di}, %f_tmp0;"
                        )
                    }
                    UnaryOp::Ln => {
                        // ln(x) = log2(x) * ln(2)
                        writeln!(
                            w,
                            "    lg2.approx.f32 %f_tmp0, {sp}{si};\n    mul.f32 {dp}{di}, %f_tmp0, 0f3F317218;"
                        )
                    }
                    UnaryOp::Sin => writeln!(w, "    sin.approx.f32 {dp}{di}, {sp}{si};"),
                    UnaryOp::Cos => writeln!(w, "    cos.approx.f32 {dp}{di}, {sp}{si};"),
                    UnaryOp::Tan => writeln!(
                        w,
                        "    sin.approx.f32 %f_tmp0, {sp}{si};\n    cos.approx.f32 %f_tmp1, {sp}{si};\n    div.rn.f32 {dp}{di}, %f_tmp0, %f_tmp1;"
                    ),
                    UnaryOp::Tanh => writeln!(w, "    tanh.approx.f32 {dp}{di}, {sp}{si};"),
                    UnaryOp::Floor => writeln!(w, "    cvt.rmi{rty}{rty} {dp}{di}, {sp}{si};"),
                    UnaryOp::Ceil => writeln!(w, "    cvt.rpi{rty}{rty} {dp}{di}, {sp}{si};"),
                    UnaryOp::Round => writeln!(w, "    cvt.rni{rty}{rty} {dp}{di}, {sp}{si};"),
                    UnaryOp::Trunc => writeln!(w, "    cvt.rzi{rty}{rty} {dp}{di}, {sp}{si};"),
                    UnaryOp::Fract => {
                        let tmp = if s == ScalarType::F64 {
                            "%d_tmp0"
                        } else {
                            "%f_tmp0"
                        };
                        writeln!(
                            w,
                            "    cvt.rmi{rty}{rty} {tmp}, {sp}{si};\n    sub{rty} {dp}{di}, {sp}{si}, {tmp};"
                        )
                    }
                }
                .map_err(fmt_err)?;
            }
            Inst::Fma { dst, a, b, c } => {
                let s = require_scalar(module.value_type(dst))?;
                let rty = ptx_reg_ty(s)?;
                let (dp, di) = val_reg(dst);
                let (ap, ai) = val_reg(a);
                let (bp, bi) = val_reg(b);
                let (cp, ci) = val_reg(c);
                writeln!(w, "    fma.rn{rty} {dp}{di}, {ap}{ai}, {bp}{bi}, {cp}{ci};")
                    .map_err(fmt_err)?;
            }
            Inst::Clamp { dst, x, lo, hi } => {
                let s = require_scalar(module.value_type(dst))?;
                let rty = ptx_reg_ty(s)?;
                let (dp, di) = val_reg(dst);
                let (xp, xi) = val_reg(x);
                let (lp, li) = val_reg(lo);
                let (hp, hi_i) = val_reg(hi);
                writeln!(
                    w,
                    "    max{rty} {dp}{di}, {xp}{xi}, {lp}{li};\n    min{rty} {dp}{di}, {dp}{di}, {hp}{hi_i};"
                )
                .map_err(fmt_err)?;
            }
            Inst::Select {
                dst,
                cond,
                on_true,
                on_false,
            } => {
                let s = require_scalar(module.value_type(dst))?;
                let (dp, di) = val_reg(dst);
                let (tp, ti) = val_reg(on_true);
                let (fp, fi) = val_reg(on_false);
                if s == ScalarType::Bool {
                    // PTX `selp` does not accept `.pred`; lower via boolean predicate algebra.
                    writeln!(
                        w,
                        "    and.pred %p_tmp, %p_v{}, {tp}{ti};\n    not.pred %p_tmp1, %p_v{};\n    and.pred %p_tmp1, %p_tmp1, {fp}{fi};\n    or.pred {dp}{di}, %p_tmp, %p_tmp1;",
                        cond.0, cond.0
                    )
                    .map_err(fmt_err)?;
                } else {
                    let rty = ptx_reg_ty(s)?;
                    writeln!(
                        w,
                        "    selp{rty} {dp}{di}, {tp}{ti}, {fp}{fi}, %p_v{};",
                        cond.0
                    )
                    .map_err(fmt_err)?;
                }
            }
            Inst::Compare { dst, op, lhs, rhs } => {
                let s = require_scalar(module.value_type(lhs))?;
                let (lp, li) = val_reg(lhs);
                let (rp, ri) = val_reg(rhs);
                if s == ScalarType::Bool {
                    // PTX `setp` does not accept `.pred`; use predicate XOR (+ NOT for Eq).
                    match op {
                        CompareOp::Eq => writeln!(
                            w,
                            "    xor.pred %p_tmp, {lp}{li}, {rp}{ri};\n    not.pred %p_v{}, %p_tmp;",
                            dst.0
                        )
                        .map_err(fmt_err)?,
                        CompareOp::Ne => {
                            writeln!(w, "    xor.pred %p_v{}, {lp}{li}, {rp}{ri};", dst.0)
                                .map_err(fmt_err)?;
                        }
                        _ => {
                            return Err(IrError::TypeMismatch {
                                inst_index: 0,
                                detail: format!("ordering compare {op:?} on bool in PTX"),
                            });
                        }
                    }
                } else {
                    let rty = ptx_reg_ty(s)?;
                    let cmp = match op {
                        CompareOp::Eq => "eq",
                        // IEEE 754 float `!=` is unordered (`neu` returns true when either operand is NaN).
                        CompareOp::Ne if s.is_float() => "neu",
                        CompareOp::Ne => "ne",
                        CompareOp::Lt => "lt",
                        CompareOp::Le => "le",
                        CompareOp::Gt => "gt",
                        CompareOp::Ge => "ge",
                    };
                    writeln!(w, "    setp.{cmp}{rty} %p_v{}, {lp}{li}, {rp}{ri};", dst.0)
                        .map_err(fmt_err)?;
                }
            }
            Inst::Logical { dst, op, lhs, rhs } => {
                let opc = match op {
                    LogicalOp::And => "and.pred",
                    LogicalOp::Or => "or.pred",
                };
                writeln!(w, "    {opc} %p_v{}, %p_v{}, %p_v{};", dst.0, lhs.0, rhs.0)
                    .map_err(fmt_err)?;
            }
            Inst::Cast { dst, src, to } => {
                let from = require_scalar(module.value_type(src))?;
                let from_ty = ptx_reg_ty(from)?;
                let to_ty = ptx_reg_ty(to)?;
                let (dp, di) = val_reg(dst);
                let (sp, si) = val_reg(src);
                if from == to {
                    writeln!(w, "    mov{to_ty} {dp}{di}, {sp}{si};").map_err(fmt_err)?;
                } else {
                    // PTX forbids rounding modifiers on widening float-to-float (`f32 -> f64`)
                    // and requires `.rn` on int->float and narrowing float->float (`f64 -> f32`).
                    let round = if to.is_float() && from.is_float() {
                        if to.byte_size() < from.byte_size() {
                            ".rn"
                        } else {
                            ""
                        }
                    } else if to.is_float() {
                        ".rn"
                    } else if from.is_float() {
                        ".rzi"
                    } else {
                        ""
                    };
                    writeln!(w, "    cvt{round}{to_ty}{from_ty} {dp}{di}, {sp}{si};")
                        .map_err(fmt_err)?;
                }
            }
            Inst::Bitcast { dst, src, to } => {
                let bits_ty = match to.byte_size() {
                    4 => ".b32",
                    8 => ".b64",
                    _ => ".b16",
                };
                let (dp, di) = val_reg(dst);
                let (sp, si) = val_reg(src);
                writeln!(w, "    mov{bits_ty} {dp}{di}, {sp}{si};").map_err(fmt_err)?;
            }
            Inst::VecConstruct { .. } | Inst::VecExtract { .. } => {
                return Err(IrError::UnsupportedByTarget {
                    target: "ptx-7.8",
                    detail: "vector instructions require scalarized IR in PTX 7.8 emitter"
                        .to_owned(),
                });
            }
            Inst::WorkgroupBarrier => {
                w.push_str("    bar.sync 0;\n");
            }
            Inst::If { cond } => {
                let else_label = fresh_label();
                let end_label = fresh_label();
                writeln!(w, "    @!%p_v{} bra L_{else_label};", cond.0).map_err(fmt_err)?;
                cf_stack.push(PtxControl::If {
                    else_label,
                    end_label,
                    in_else: false,
                });
            }
            Inst::Else => {
                if let Some(PtxControl::If {
                    else_label,
                    end_label,
                    in_else,
                }) = cf_stack.last_mut()
                {
                    writeln!(w, "    bra L_{end_label};\nL_{else_label}:").map_err(fmt_err)?;
                    *in_else = true;
                }
            }
            Inst::EndIf => {
                if let Some(PtxControl::If {
                    else_label,
                    end_label,
                    in_else,
                }) = cf_stack.pop()
                {
                    if !in_else {
                        writeln!(w, "L_{else_label}:").map_err(fmt_err)?;
                    }
                    writeln!(w, "L_{end_label}:").map_err(fmt_err)?;
                }
            }
            Inst::ForRange {
                var,
                start,
                end,
                step,
            } => {
                let s = require_scalar(module.vars()[var.0 as usize].ty)?;
                let rty = ptx_reg_ty(s)?;
                let lp = ptx_local_prefix(s);
                let (sp, si) = val_reg(start);
                let (ep, ei) = val_reg(end);
                let head_label = fresh_label();
                let end_label = fresh_label();
                writeln!(
                    w,
                    "    mov{rty} {lp}{}, {sp}{si};\nL_{head_label}:\n    setp.ge{rty} %p_tmp, {lp}{}, {ep}{ei};\n    @%p_tmp bra L_{end_label};",
                    var.0, var.0
                )
                .map_err(fmt_err)?;
                cf_stack.push(PtxControl::For {
                    var,
                    var_scalar: s,
                    step,
                    head_label,
                    end_label,
                });
            }
            Inst::EndFor => {
                if let Some(PtxControl::For {
                    var,
                    var_scalar,
                    step,
                    head_label,
                    end_label,
                }) = cf_stack.pop()
                {
                    let rty = ptx_reg_ty(var_scalar)?;
                    let lp = ptx_local_prefix(var_scalar);
                    let (stp, sti) = val_reg(step);
                    writeln!(
                        w,
                        "    add{rty} {lp}{}, {lp}{}, {stp}{sti};\n    bra L_{head_label};\nL_{end_label}:",
                        var.0, var.0
                    )
                    .map_err(fmt_err)?;
                }
            }
            Inst::Loop => {
                let head_label = fresh_label();
                let end_label = fresh_label();
                writeln!(w, "L_{head_label}:").map_err(fmt_err)?;
                cf_stack.push(PtxControl::Loop {
                    head_label,
                    end_label,
                });
            }
            Inst::BreakIf { cond } => {
                if let Some(lbl) = cf_stack.find_loop_end() {
                    writeln!(w, "    @%p_v{} bra L_{lbl};", cond.0).map_err(fmt_err)?;
                }
            }
            Inst::EndLoop => {
                if let Some(PtxControl::Loop {
                    head_label,
                    end_label,
                }) = cf_stack.pop()
                {
                    writeln!(w, "    bra L_{head_label};\nL_{end_label}:").map_err(fmt_err)?;
                }
            }
            Inst::Return => {
                w.push_str("    ret;\n");
            }
        }
    }

    let _ = BindingId(0);
    let _ = BindingKind::Storage {
        elem_type: IrType::Scalar(ScalarType::F32),
        access: crate::ir::BufferAccess::ReadOnly,
    };
    w.push_str("    ret;\n}\n");
    Ok(ws.text_str())
}
