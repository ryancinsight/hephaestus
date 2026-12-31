//! Direct zero-copy binary SPIR-V 1.3 emitter + structural binary verifier
//! writing directly into `mnemosyne-arena` [`EmitWorkspace`] word buffers
//! with zero `naga` dependency.

use mnemosyne_arena::AlignedVec;

use crate::arena::EmitWorkspace;
use crate::error::{IrError, Result};
use crate::ir::{
    BinaryOp, BindingId, BindingKind, BufferAccess, BuiltinId, CompareOp, ComputeModule, Inst,
    LogicalOp, UnaryOp, VarId,
};
use crate::scalar::{IrType, ScalarType, ValueId};
use crate::targets::UsedBuiltins;

/// SPIR-V 1.3 magic number (`0x0723_0203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.3 version word (`1.3.0`).
pub const SPIRV_VERSION_1_3: u32 = 0x0001_0300;
/// Atlas/Hephaestus generator tag.
pub const HEPHAESTUS_SPIRV_GENERATOR: u32 = 0x0048_4550;

// ── SPIR-V Opcodes ───────────────────────────────────────────────────────────
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_F_CONVERT: u16 = 115;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_F_NEGATE: u16 = 127;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 137;
const OP_S_REM: u16 = 138;
const OP_F_REM: u16 = 140;
const OP_LOGICAL_EQUAL: u16 = 164;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_S_LESS_THAN_EQUAL: u16 = 179;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// ── SPIR-V Constants ─────────────────────────────────────────────────────────
const CAP_SHADER: u32 = 1;
const CAP_FLOAT64: u32 = 10;
const CAP_FLOAT16: u32 = 9;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4434;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL450: u32 = 1;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;

const SCOPE_WORKGROUP: u32 = 2;
const MEM_SEM_WORKGROUP_ACQ_REL: u32 = 0x108; // AcquireRelease (0x8) | WorkgroupMemory (0x100)

// GLSL.std.450 instruction numbers
const GLSL_ROUND: u32 = 1;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_SABS: u32 = 5;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_TAN: u32 = 15;
const GLSL_TANH: u32 = 21;
const GLSL_EXP: u32 = 27;
const GLSL_LOG: u32 = 28;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INV_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FCLAMP: u32 = 43;
const GLSL_UCLAMP: u32 = 44;
const GLSL_SCLAMP: u32 = 45;
const GLSL_FMA: u32 = 50;

#[inline]
fn encode_op(buf: &mut AlignedVec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = u32::try_from(operands.len() + 1).expect("SPIR-V instruction too long");
    buf.push((word_count << 16) | u32::from(opcode));
    buf.extend_from_slice(operands);
}

fn encode_op_str(buf: &mut AlignedVec<u32>, opcode: u16, prefix: &[u32], s: &str, suffix: &[u32]) {
    let bytes = s.as_bytes();
    let str_words_len = bytes.len() / 4 + 1;
    let word_count = u32::try_from(1 + prefix.len() + str_words_len + suffix.len())
        .expect("SPIR-V string instruction too long");
    buf.push((word_count << 16) | u32::from(opcode));
    buf.extend_from_slice(prefix);
    let mut i = 0;
    while i < bytes.len() {
        let mut word = 0u32;
        for b in 0..4 {
            if i + b < bytes.len() {
                word |= u32::from(bytes[i + b]) << (b * 8);
            }
        }
        buf.push(word);
        i += 4;
    }
    if bytes.len().is_multiple_of(4) {
        buf.push(0);
    }
    buf.extend_from_slice(suffix);
}

struct SpirvEmitter<'a> {
    next_id: u32,
    /// Section 0: Capabilities, ExtInstImport, MemoryModel, EntryPoint, ExecutionMode
    sec_header: &'a mut AlignedVec<u32>,
    /// Debug names (`OpName`, `OpMemberName`)
    sec_debug: &'a mut AlignedVec<u32>,
    /// Section 1: Annotations (`OpDecorate`, `OpMemberDecorate`)
    sec_annot: &'a mut AlignedVec<u32>,
    /// Section 2: Types, Constants, Global Variables
    sec_types: &'a mut AlignedVec<u32>,
    /// Section 3: Function body
    sec_body: &'a mut AlignedVec<u32>,

    // Deduplicated type/constant caches (reused from EmitWorkspace; zero HashMap overhead)
    void_ty: u32,
    scalar_tys: [(ScalarType, u32); 7],
    scalar_ty_len: usize,
    vec_tys: &'a mut Vec<(IrType, u32)>,
    ptr_tys: &'a mut Vec<(u32, u32, u32)>, // (storage_class, pointee_ty, ptr_ty_id)
    const_u32s: &'a mut Vec<(u32, u32)>,   // (val, id)
    const_i32s: &'a mut Vec<(i32, u32)>,
    const_f32s: &'a mut Vec<(u32, u32)>,
    const_f64s: &'a mut Vec<(u64, u32)>,
    const_nulls: &'a mut Vec<(u32, u32)>, // (ty_id, null_id)
    const_true: Option<u32>,
    const_false: Option<u32>,
}

impl<'a> SpirvEmitter<'a> {
    #[expect(
        clippy::too_many_arguments,
        reason = "borrows disjoint reusable EmitWorkspace scratch slices for zero-alloc emission"
    )]
    fn new(
        sec_header: &'a mut AlignedVec<u32>,
        sec_debug: &'a mut AlignedVec<u32>,
        sec_annot: &'a mut AlignedVec<u32>,
        sec_types: &'a mut AlignedVec<u32>,
        sec_body: &'a mut AlignedVec<u32>,
        vec_tys: &'a mut Vec<(IrType, u32)>,
        ptr_tys: &'a mut Vec<(u32, u32, u32)>,
        const_u32s: &'a mut Vec<(u32, u32)>,
        const_i32s: &'a mut Vec<(i32, u32)>,
        const_f32s: &'a mut Vec<(u32, u32)>,
        const_f64s: &'a mut Vec<(u64, u32)>,
        const_nulls: &'a mut Vec<(u32, u32)>,
    ) -> Self {
        let mut this = Self {
            next_id: 1,
            sec_header,
            sec_debug,
            sec_annot,
            sec_types,
            sec_body,
            void_ty: 0,
            scalar_tys: [(ScalarType::Bool, 0); 7],
            scalar_ty_len: 0,
            vec_tys,
            ptr_tys,
            const_u32s,
            const_i32s,
            const_f32s,
            const_f64s,
            const_nulls,
            const_true: None,
            const_false: None,
        };
        let void_id = this.fresh_id();
        encode_op(this.sec_types, OP_TYPE_VOID, &[void_id]);
        this.void_ty = void_id;
        this
    }

    #[inline]
    fn fresh_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn scalar_ty(&mut self, s: ScalarType) -> Result<u32> {
        for &(k, id) in &self.scalar_tys[..self.scalar_ty_len] {
            if k == s {
                return Ok(id);
            }
        }
        let id = self.fresh_id();
        match s {
            ScalarType::Bool => encode_op(self.sec_types, OP_TYPE_BOOL, &[id]),
            ScalarType::I32 => encode_op(self.sec_types, OP_TYPE_INT, &[id, 32, 1]),
            ScalarType::U32 => encode_op(self.sec_types, OP_TYPE_INT, &[id, 32, 0]),
            ScalarType::F16 => encode_op(self.sec_types, OP_TYPE_FLOAT, &[id, 16]),
            ScalarType::F32 => encode_op(self.sec_types, OP_TYPE_FLOAT, &[id, 32]),
            ScalarType::F64 => encode_op(self.sec_types, OP_TYPE_FLOAT, &[id, 64]),
            ScalarType::Bf16 => {
                return Err(IrError::UnsupportedByTarget {
                    target: "spirv-1.3",
                    detail: "bf16 requires SPV_KHR_bfloat16 extension beyond baseline SPIR-V 1.3"
                        .to_owned(),
                });
            }
        }
        self.scalar_tys[self.scalar_ty_len] = (s, id);
        self.scalar_ty_len += 1;
        Ok(id)
    }

    fn ir_ty(&mut self, ty: IrType) -> Result<u32> {
        if let IrType::Scalar(s) = ty {
            self.scalar_ty(s)
        } else {
            for &(k, id) in self.vec_tys.iter() {
                if k == ty {
                    return Ok(id);
                }
            }
            let elem_id = self.scalar_ty(ty.scalar())?;
            let id = self.fresh_id();
            encode_op(
                self.sec_types,
                OP_TYPE_VECTOR,
                &[id, elem_id, u32::from(ty.lanes())],
            );
            self.vec_tys.push((ty, id));
            Ok(id)
        }
    }

    fn ptr_ty(&mut self, storage_class: u32, pointee_ty: u32) -> u32 {
        for &(sc, pt, id) in self.ptr_tys.iter() {
            if sc == storage_class && pt == pointee_ty {
                return id;
            }
        }
        let id = self.fresh_id();
        encode_op(
            self.sec_types,
            OP_TYPE_POINTER,
            &[id, storage_class, pointee_ty],
        );
        self.ptr_tys.push((storage_class, pointee_ty, id));
        id
    }

    fn const_bool(&mut self, v: bool) -> Result<u32> {
        if v {
            if let Some(id) = self.const_true {
                return Ok(id);
            }
            let bty = self.scalar_ty(ScalarType::Bool)?;
            let id = self.fresh_id();
            encode_op(self.sec_types, OP_CONSTANT_TRUE, &[bty, id]);
            self.const_true = Some(id);
            Ok(id)
        } else {
            if let Some(id) = self.const_false {
                return Ok(id);
            }
            let bty = self.scalar_ty(ScalarType::Bool)?;
            let id = self.fresh_id();
            encode_op(self.sec_types, OP_CONSTANT_FALSE, &[bty, id]);
            self.const_false = Some(id);
            Ok(id)
        }
    }

    fn const_u32(&mut self, v: u32) -> Result<u32> {
        for &(k, id) in self.const_u32s.iter() {
            if k == v {
                return Ok(id);
            }
        }
        let ty = self.scalar_ty(ScalarType::U32)?;
        let id = self.fresh_id();
        encode_op(self.sec_types, OP_CONSTANT, &[ty, id, v]);
        self.const_u32s.push((v, id));
        Ok(id)
    }

    fn const_i32(&mut self, v: i32) -> Result<u32> {
        for &(k, id) in self.const_i32s.iter() {
            if k == v {
                return Ok(id);
            }
        }
        let ty = self.scalar_ty(ScalarType::I32)?;
        let id = self.fresh_id();
        encode_op(self.sec_types, OP_CONSTANT, &[ty, id, v.cast_unsigned()]);
        self.const_i32s.push((v, id));
        Ok(id)
    }

    fn const_f32(&mut self, bits: u32) -> Result<u32> {
        for &(k, id) in self.const_f32s.iter() {
            if k == bits {
                return Ok(id);
            }
        }
        let ty = self.scalar_ty(ScalarType::F32)?;
        let id = self.fresh_id();
        encode_op(self.sec_types, OP_CONSTANT, &[ty, id, bits]);
        self.const_f32s.push((bits, id));
        Ok(id)
    }

    fn const_f64(&mut self, bits: u64) -> Result<u32> {
        for &(k, id) in self.const_f64s.iter() {
            if k == bits {
                return Ok(id);
            }
        }
        let ty = self.scalar_ty(ScalarType::F64)?;
        let id = self.fresh_id();
        let lo = bits as u32;
        let hi = (bits >> 32) as u32;
        encode_op(self.sec_types, OP_CONSTANT, &[ty, id, lo, hi]);
        self.const_f64s.push((bits, id));
        Ok(id)
    }

    fn const_null(&mut self, ty_id: u32) -> u32 {
        for &(k, id) in self.const_nulls.iter() {
            if k == ty_id {
                return id;
            }
        }
        let id = self.fresh_id();
        encode_op(self.sec_types, OP_CONSTANT_NULL, &[ty_id, id]);
        self.const_nulls.push((ty_id, id));
        id
    }
}

#[derive(Clone, Copy)]
enum SpvControl {
    If {
        else_label: u32,
        merge_label: u32,
        in_else: bool,
    },
    For {
        var: VarId,
        step: ValueId,
        header_label: u32,
        cont_label: u32,
        merge_label: u32,
    },
    Loop {
        header_label: u32,
        cont_label: u32,
        merge_label: u32,
    },
}

struct SpvControlStack {
    inline: [Option<SpvControl>; 16],
    inline_len: usize,
    overflow: Vec<SpvControl>,
}

impl SpvControlStack {
    const fn new() -> Self {
        Self {
            inline: [None; 16],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, frame: SpvControl) {
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = Some(frame);
            self.inline_len += 1;
        } else {
            self.overflow.push(frame);
        }
    }

    fn pop(&mut self) -> Option<SpvControl> {
        if let Some(frame) = self.overflow.pop() {
            return Some(frame);
        }
        if self.inline_len > 0 {
            self.inline_len -= 1;
            return self.inline[self.inline_len].take();
        }
        None
    }

    fn last_mut(&mut self) -> Option<&mut SpvControl> {
        if !self.overflow.is_empty() {
            return self.overflow.last_mut();
        }
        if self.inline_len > 0 {
            return self.inline[self.inline_len - 1].as_mut();
        }
        None
    }

    fn find_loop_merge(&self) -> Option<u32> {
        for f in self.overflow.iter().rev() {
            if let SpvControl::Loop { merge_label, .. } = f {
                return Some(*merge_label);
            }
        }
        for slot in self.inline[..self.inline_len].iter().rev() {
            if let Some(SpvControl::Loop { merge_label, .. }) = slot {
                return Some(*merge_label);
            }
        }
        None
    }
}

/// Emit `module` directly as a verified binary SPIR-V 1.3 word stream into
/// `ws.spv_out`, returning a zero-copy `&[u32]`.
///
/// # Errors
/// Returns [`IrError`] if `module` uses a scalar unsupported by SPIR-V 1.3 or
/// if the emitted binary fails structural verification.
pub fn emit_spirv<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<&'a [u32]> {
    if module.capabilities().uses_bf16() {
        return Err(IrError::UnsupportedByTarget {
            target: "spirv-1.3",
            detail: "bf16 is not supported in baseline SPIR-V 1.3".to_owned(),
        });
    }

    ws.clear_spirv();
    let [sec_header, sec_annot, sec_types, sec_body] = &mut ws.spv_sections;
    let sec_debug = &mut ws.spv_debug;

    let mut em = SpirvEmitter::new(
        sec_header,
        sec_debug,
        sec_annot,
        sec_types,
        sec_body,
        &mut ws.spv_vec_tys,
        &mut ws.spv_ptr_tys,
        &mut ws.spv_const_u32s,
        &mut ws.spv_const_i32s,
        &mut ws.spv_const_f32s,
        &mut ws.spv_const_f64s,
        &mut ws.spv_const_nulls,
    );

    // 1. Capabilities
    encode_op(em.sec_header, OP_CAPABILITY, &[CAP_SHADER]);
    if module.capabilities().uses_f16() {
        encode_op(em.sec_header, OP_CAPABILITY, &[CAP_FLOAT16]);
        let mut needs_storage_16 = false;
        let mut needs_uniform_16 = false;
        for (i, b) in module.bindings().iter().enumerate() {
            match b.kind {
                BindingKind::Storage { elem_type, .. } if elem_type.scalar() == ScalarType::F16 => {
                    needs_storage_16 = true;
                }
                BindingKind::Uniform { .. } => {
                    let bid = BindingId(u16::try_from(i).unwrap_or(0));
                    if module
                        .uniform_fields(bid)
                        .iter()
                        .any(|f| f.ty.scalar() == ScalarType::F16)
                    {
                        needs_uniform_16 = true;
                    }
                }
                BindingKind::Storage { .. } => {}
            }
        }
        if needs_storage_16 {
            encode_op(
                em.sec_header,
                OP_CAPABILITY,
                &[CAP_STORAGE_BUFFER_16BIT_ACCESS],
            );
        }
        if needs_uniform_16 {
            encode_op(
                em.sec_header,
                OP_CAPABILITY,
                &[CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS],
            );
        }
    }
    if module.capabilities().uses_f64() {
        encode_op(em.sec_header, OP_CAPABILITY, &[CAP_FLOAT64]);
    }

    // 2. ExtInstImport GLSL.std.450
    let glsl_id = em.fresh_id();
    encode_op_str(
        em.sec_header,
        OP_EXT_INST_IMPORT,
        &[glsl_id],
        "GLSL.std.450",
        &[],
    );

    // 3. MemoryModel
    encode_op(
        em.sec_header,
        OP_MEMORY_MODEL,
        &[ADDRESSING_LOGICAL, MEMORY_GLSL450],
    );

    // 4. Builtin input globals (only those used)
    let used = UsedBuiltins::scan(module);
    let mut interface_ids = [0u32; 5];
    let mut interface_len = 0usize;
    let u32_ty = em.scalar_ty(ScalarType::U32)?;
    let vec3_u32_ty = em.ir_ty(IrType::Vec3(ScalarType::U32))?;
    let ptr_in_vec3_u32 = em.ptr_ty(SC_INPUT, vec3_u32_ty);
    let ptr_in_u32 = em.ptr_ty(SC_INPUT, u32_ty);

    let mut mk_builtin = |em: &mut SpirvEmitter<'_>, ptr_ty: u32, builtin_code: u32, name: &str| {
        let var_id = em.fresh_id();
        encode_op(em.sec_types, OP_VARIABLE, &[ptr_ty, var_id, SC_INPUT]);
        encode_op(
            em.sec_annot,
            OP_DECORATE,
            &[var_id, DEC_BUILTIN, builtin_code],
        );
        encode_op_str(em.sec_debug, OP_NAME, &[var_id], name, &[]);
        interface_ids[interface_len] = var_id;
        interface_len += 1;
        var_id
    };

    let gid_var = if used.global_id {
        Some(mk_builtin(
            &mut em,
            ptr_in_vec3_u32,
            BUILTIN_GLOBAL_INVOCATION_ID,
            "_gid",
        ))
    } else {
        None
    };
    let lid_var = if used.local_id {
        Some(mk_builtin(
            &mut em,
            ptr_in_vec3_u32,
            BUILTIN_LOCAL_INVOCATION_ID,
            "_lid",
        ))
    } else {
        None
    };
    let wid_var = if used.workgroup_id {
        Some(mk_builtin(
            &mut em,
            ptr_in_vec3_u32,
            BUILTIN_WORKGROUP_ID,
            "_wid",
        ))
    } else {
        None
    };
    let nwg_var = if used.num_workgroups {
        Some(mk_builtin(
            &mut em,
            ptr_in_vec3_u32,
            BUILTIN_NUM_WORKGROUPS,
            "_nwg",
        ))
    } else {
        None
    };
    let lidx_var = if used.local_index {
        Some(mk_builtin(
            &mut em,
            ptr_in_u32,
            BUILTIN_LOCAL_INVOCATION_INDEX,
            "_lidx",
        ))
    } else {
        None
    };

    // 5. EntryPoint & ExecutionMode
    let main_fn_id = em.fresh_id();
    encode_op_str(
        em.sec_header,
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, main_fn_id],
        module.entry_point(),
        &interface_ids[..interface_len],
    );
    let wg = module.workgroup_size();
    encode_op(
        em.sec_header,
        OP_EXECUTION_MODE,
        &[main_fn_id, EXEC_MODE_LOCAL_SIZE, wg.x, wg.y, wg.z],
    );
    encode_op_str(
        em.sec_debug,
        OP_NAME,
        &[main_fn_id],
        module.entry_point(),
        &[],
    );

    // 6. Resource bindings (storage buffers & uniforms)
    let binding_vars = &mut ws.spv_binding_vars;
    binding_vars.reserve(module.bindings().len()); // (var_id, elem_ptr_ty_or_0)
    let field_ty_ids = &mut ws.spv_field_ty_ids;
    for (i, b) in module.bindings().iter().enumerate() {
        let name = module.str(b.name);
        match b.kind {
            BindingKind::Storage { elem_type, access } => {
                let elem_ty = em.ir_ty(elem_type)?;
                let rarr_ty = em.fresh_id();
                encode_op(em.sec_types, OP_TYPE_RUNTIME_ARRAY, &[rarr_ty, elem_ty]);
                encode_op(
                    em.sec_annot,
                    OP_DECORATE,
                    &[
                        rarr_ty,
                        DEC_ARRAY_STRIDE,
                        elem_type.alignment().max(elem_type.byte_size()),
                    ],
                );
                let struct_ty = em.fresh_id();
                encode_op(em.sec_types, OP_TYPE_STRUCT, &[struct_ty, rarr_ty]);
                encode_op(em.sec_annot, OP_DECORATE, &[struct_ty, DEC_BLOCK]);
                encode_op(
                    em.sec_annot,
                    OP_MEMBER_DECORATE,
                    &[struct_ty, 0, DEC_OFFSET, 0],
                );
                let ptr_struct = em.ptr_ty(SC_STORAGE_BUFFER, struct_ty);
                let ptr_elem = em.ptr_ty(SC_STORAGE_BUFFER, elem_ty);
                let var_id = em.fresh_id();
                encode_op(
                    em.sec_types,
                    OP_VARIABLE,
                    &[ptr_struct, var_id, SC_STORAGE_BUFFER],
                );
                encode_op(
                    em.sec_annot,
                    OP_DECORATE,
                    &[var_id, DEC_DESCRIPTOR_SET, b.group],
                );
                encode_op(em.sec_annot, OP_DECORATE, &[var_id, DEC_BINDING, b.binding]);
                if access == BufferAccess::ReadOnly {
                    encode_op(em.sec_annot, OP_DECORATE, &[var_id, DEC_NON_WRITABLE]);
                }
                encode_op_str(em.sec_debug, OP_NAME, &[var_id], name, &[]);
                binding_vars.push((var_id, ptr_elem));
            }
            BindingKind::Uniform { .. } => {
                let fields = module.uniform_fields(BindingId(u16::try_from(i).unwrap_or(0)));
                field_ty_ids.clear();
                field_ty_ids.reserve(fields.len() + 1);
                let struct_ty = em.fresh_id();
                field_ty_ids.push(struct_ty);
                for f in fields {
                    field_ty_ids.push(em.ir_ty(f.ty)?);
                }
                encode_op(em.sec_types, OP_TYPE_STRUCT, field_ty_ids);
                encode_op(em.sec_annot, OP_DECORATE, &[struct_ty, DEC_BLOCK]);
                for (fi, f) in fields.iter().enumerate() {
                    let fi_u32 = u32::try_from(fi).unwrap_or(0);
                    encode_op(
                        em.sec_annot,
                        OP_MEMBER_DECORATE,
                        &[struct_ty, fi_u32, DEC_OFFSET, f.offset],
                    );
                    encode_op_str(
                        em.sec_debug,
                        OP_MEMBER_NAME,
                        &[struct_ty, fi_u32],
                        module.str(f.name),
                        &[],
                    );
                }
                let ptr_struct = em.ptr_ty(SC_UNIFORM, struct_ty);
                let var_id = em.fresh_id();
                encode_op(em.sec_types, OP_VARIABLE, &[ptr_struct, var_id, SC_UNIFORM]);
                encode_op(
                    em.sec_annot,
                    OP_DECORATE,
                    &[var_id, DEC_DESCRIPTOR_SET, b.group],
                );
                encode_op(em.sec_annot, OP_DECORATE, &[var_id, DEC_BINDING, b.binding]);
                encode_op_str(em.sec_debug, OP_NAME, &[var_id], name, &[]);
                binding_vars.push((var_id, 0));
            }
        }
    }

    // 7. Workgroup shared arrays
    let shared_vars = &mut ws.spv_shared_vars;
    shared_vars.reserve(module.shared_arrays().len());
    for s in module.shared_arrays() {
        let elem_ty = em.scalar_ty(s.elem_type)?;
        let len_const = em.const_u32(s.len)?;
        let arr_ty = em.fresh_id();
        encode_op(em.sec_types, OP_TYPE_ARRAY, &[arr_ty, elem_ty, len_const]);
        let ptr_arr = em.ptr_ty(SC_WORKGROUP, arr_ty);
        let ptr_elem = em.ptr_ty(SC_WORKGROUP, elem_ty);
        let var_id = em.fresh_id();
        encode_op(em.sec_types, OP_VARIABLE, &[ptr_arr, var_id, SC_WORKGROUP]);
        encode_op_str(em.sec_debug, OP_NAME, &[var_id], module.str(s.name), &[]);
        shared_vars.push((var_id, ptr_elem));
    }

    // 8. Function header + Function-scoped local variables
    let fn_ty = em.fresh_id();
    let void_ty = em.void_ty;
    encode_op(em.sec_types, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);

    encode_op(em.sec_body, OP_FUNCTION, &[void_ty, main_fn_id, 0, fn_ty]);
    let entry_label = em.fresh_id();
    encode_op(em.sec_body, OP_LABEL, &[entry_label]);

    let local_vars = &mut ws.spv_local_vars;
    local_vars.reserve(module.vars().len()); // (var_id, val_ty)
    for vdecl in module.vars() {
        let val_ty = em.ir_ty(vdecl.ty)?;
        let ptr_ty = em.ptr_ty(SC_FUNCTION, val_ty);
        let null_init = em.const_null(val_ty);
        let var_id = em.fresh_id();
        encode_op(
            em.sec_body,
            OP_VARIABLE,
            &[ptr_ty, var_id, SC_FUNCTION, null_init],
        );
        local_vars.push((var_id, val_ty));
    }

    // Pre-allocated constants needed during lowering
    let const_zero_u32 = em.const_u32(0)?;
    let barrier_scope = if module.capabilities().uses_barrier() {
        Some((
            em.const_u32(SCOPE_WORKGROUP)?,
            em.const_u32(MEM_SEM_WORKGROUP_ACQ_REL)?,
        ))
    } else {
        None
    };

    // Map IR ValueId -> SPIR-V <id>
    let val_ids = &mut ws.spv_val_ids;
    val_ids.resize(module.value_count(), 0);
    let mut cf_stack = SpvControlStack::new();
    let mut block_terminated = false;
    let mut dead_depth: usize = 0;

    for &inst in module.instructions() {
        // After an early Return inside a structured block, skip dead instructions
        // while tracking nested control-flow depth so inner EndIf/EndFor/EndLoop
        // never pop live outer frames from `cf_stack`.
        if block_terminated {
            match inst {
                Inst::If { .. } | Inst::ForRange { .. } | Inst::Loop => {
                    dead_depth += 1;
                    continue;
                }
                Inst::Else => {
                    if dead_depth > 0 {
                        continue;
                    }
                }
                Inst::EndIf | Inst::EndFor | Inst::EndLoop => {
                    if dead_depth > 0 {
                        dead_depth -= 1;
                        continue;
                    }
                }
                _ => continue,
            }
        }

        match inst {
            Inst::ConstBool { dst, val } => {
                val_ids[dst.0 as usize] = em.const_bool(val)?;
            }
            Inst::ConstI32 { dst, val } => {
                val_ids[dst.0 as usize] = em.const_i32(val)?;
            }
            Inst::ConstU32 { dst, val } => {
                val_ids[dst.0 as usize] = em.const_u32(val)?;
            }
            Inst::ConstF32 { dst, bits } => {
                val_ids[dst.0 as usize] = em.const_f32(bits)?;
            }
            Inst::ConstF64 { dst, bits } => {
                val_ids[dst.0 as usize] = em.const_f64(bits)?;
            }
            Inst::Builtin { dst, builtin } => {
                let res_id = em.fresh_id();
                if builtin == BuiltinId::LocalIndex {
                    let var = lidx_var.unwrap_or(0);
                    encode_op(em.sec_body, OP_LOAD, &[u32_ty, res_id, var]);
                } else {
                    let (var, lane) = match builtin {
                        BuiltinId::GlobalIdX => (gid_var.unwrap_or(0), 0u32),
                        BuiltinId::GlobalIdY => (gid_var.unwrap_or(0), 1u32),
                        BuiltinId::GlobalIdZ => (gid_var.unwrap_or(0), 2u32),
                        BuiltinId::LocalIdX => (lid_var.unwrap_or(0), 0u32),
                        BuiltinId::LocalIdY => (lid_var.unwrap_or(0), 1u32),
                        BuiltinId::LocalIdZ => (lid_var.unwrap_or(0), 2u32),
                        BuiltinId::WorkgroupIdX => (wid_var.unwrap_or(0), 0u32),
                        BuiltinId::WorkgroupIdY => (wid_var.unwrap_or(0), 1u32),
                        BuiltinId::WorkgroupIdZ => (wid_var.unwrap_or(0), 2u32),
                        BuiltinId::NumWorkgroupsX => (nwg_var.unwrap_or(0), 0u32),
                        BuiltinId::NumWorkgroupsY => (nwg_var.unwrap_or(0), 1u32),
                        BuiltinId::NumWorkgroupsZ => (nwg_var.unwrap_or(0), 2u32),
                        BuiltinId::LocalIndex => unreachable!(),
                    };
                    let vec_val = em.fresh_id();
                    encode_op(em.sec_body, OP_LOAD, &[vec3_u32_ty, vec_val, var]);
                    encode_op(
                        em.sec_body,
                        OP_COMPOSITE_EXTRACT,
                        &[u32_ty, res_id, vec_val, lane],
                    );
                }
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::LoadStorage {
                dst,
                binding,
                index,
            } => {
                let (var_id, ptr_elem) = binding_vars[binding.0 as usize];
                let dst_ty = em.ir_ty(module.value_type(dst))?;
                let ptr_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    OP_ACCESS_CHAIN,
                    &[
                        ptr_elem,
                        ptr_id,
                        var_id,
                        const_zero_u32,
                        val_ids[index.0 as usize],
                    ],
                );
                let res_id = em.fresh_id();
                encode_op(em.sec_body, OP_LOAD, &[dst_ty, res_id, ptr_id]);
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::StoreStorage {
                binding,
                index,
                value,
            } => {
                let (var_id, ptr_elem) = binding_vars[binding.0 as usize];
                let ptr_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    OP_ACCESS_CHAIN,
                    &[
                        ptr_elem,
                        ptr_id,
                        var_id,
                        const_zero_u32,
                        val_ids[index.0 as usize],
                    ],
                );
                encode_op(em.sec_body, OP_STORE, &[ptr_id, val_ids[value.0 as usize]]);
            }
            Inst::LoadUniform {
                dst,
                binding,
                field,
            } => {
                let (var_id, _) = binding_vars[binding.0 as usize];
                let dst_ty = em.ir_ty(module.value_type(dst))?;
                let ptr_field_ty = em.ptr_ty(SC_UNIFORM, dst_ty);
                let field_const = em.const_u32(u32::from(field))?;
                let ptr_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_field_ty, ptr_id, var_id, field_const],
                );
                let res_id = em.fresh_id();
                encode_op(em.sec_body, OP_LOAD, &[dst_ty, res_id, ptr_id]);
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::LoadShared { dst, shared, index } => {
                let (var_id, ptr_elem) = shared_vars[shared.0 as usize];
                let dst_ty = em.ir_ty(module.value_type(dst))?;
                let ptr_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_elem, ptr_id, var_id, val_ids[index.0 as usize]],
                );
                let res_id = em.fresh_id();
                encode_op(em.sec_body, OP_LOAD, &[dst_ty, res_id, ptr_id]);
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::StoreShared {
                shared,
                index,
                value,
            } => {
                let (var_id, ptr_elem) = shared_vars[shared.0 as usize];
                let ptr_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_elem, ptr_id, var_id, val_ids[index.0 as usize]],
                );
                encode_op(em.sec_body, OP_STORE, &[ptr_id, val_ids[value.0 as usize]]);
            }
            Inst::StoreVar { var, value } => {
                let (var_id, _) = local_vars[var.0 as usize];
                encode_op(em.sec_body, OP_STORE, &[var_id, val_ids[value.0 as usize]]);
            }
            Inst::LoadVar { dst, var } => {
                let (var_id, val_ty) = local_vars[var.0 as usize];
                let res_id = em.fresh_id();
                encode_op(em.sec_body, OP_LOAD, &[val_ty, res_id, var_id]);
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::Binary { dst, op, lhs, rhs } => {
                let ir_ty = module.value_type(dst);
                let spv_ty = em.ir_ty(ir_ty)?;
                let l = val_ids[lhs.0 as usize];
                let r = val_ids[rhs.0 as usize];
                let res_id = em.fresh_id();
                let s = ir_ty.scalar();
                match op {
                    BinaryOp::Min => {
                        let ext = if s.is_float() {
                            GLSL_FMIN
                        } else if s.is_signed_int() {
                            GLSL_SMIN
                        } else {
                            GLSL_UMIN
                        };
                        encode_op(
                            em.sec_body,
                            OP_EXT_INST,
                            &[spv_ty, res_id, glsl_id, ext, l, r],
                        );
                    }
                    BinaryOp::Max => {
                        let ext = if s.is_float() {
                            GLSL_FMAX
                        } else if s.is_signed_int() {
                            GLSL_SMAX
                        } else {
                            GLSL_UMAX
                        };
                        encode_op(
                            em.sec_body,
                            OP_EXT_INST,
                            &[spv_ty, res_id, glsl_id, ext, l, r],
                        );
                    }
                    _ => {
                        let opcode = match op {
                            BinaryOp::Add => {
                                if s.is_float() {
                                    OP_F_ADD
                                } else {
                                    OP_I_ADD
                                }
                            }
                            BinaryOp::Sub => {
                                if s.is_float() {
                                    OP_F_SUB
                                } else {
                                    OP_I_SUB
                                }
                            }
                            BinaryOp::Mul => {
                                if s.is_float() {
                                    OP_F_MUL
                                } else {
                                    OP_I_MUL
                                }
                            }
                            BinaryOp::Div => {
                                if s.is_float() {
                                    OP_F_DIV
                                } else if s.is_signed_int() {
                                    OP_S_DIV
                                } else {
                                    OP_U_DIV
                                }
                            }
                            BinaryOp::Rem => {
                                if s.is_float() {
                                    OP_F_REM
                                } else if s.is_signed_int() {
                                    OP_S_REM
                                } else {
                                    OP_U_MOD
                                }
                            }
                            BinaryOp::BitAnd => OP_BITWISE_AND,
                            BinaryOp::BitOr => OP_BITWISE_OR,
                            BinaryOp::BitXor => OP_BITWISE_XOR,
                            BinaryOp::Shl => OP_SHIFT_LEFT_LOGICAL,
                            BinaryOp::Shr => {
                                if s.is_signed_int() {
                                    OP_SHIFT_RIGHT_ARITHMETIC
                                } else {
                                    OP_SHIFT_RIGHT_LOGICAL
                                }
                            }
                            BinaryOp::Min | BinaryOp::Max => unreachable!(),
                        };
                        encode_op(em.sec_body, opcode, &[spv_ty, res_id, l, r]);
                    }
                }
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::Unary { dst, op, src } => {
                let ir_ty = module.value_type(dst);
                let spv_ty = em.ir_ty(ir_ty)?;
                let x = val_ids[src.0 as usize];
                let res_id = em.fresh_id();
                let s = ir_ty.scalar();
                match op {
                    UnaryOp::Neg => {
                        let opc = if s.is_float() {
                            OP_F_NEGATE
                        } else {
                            OP_S_NEGATE
                        };
                        encode_op(em.sec_body, opc, &[spv_ty, res_id, x]);
                    }
                    UnaryOp::Not => {
                        let opc = if s == ScalarType::Bool {
                            OP_LOGICAL_NOT
                        } else {
                            OP_NOT
                        };
                        encode_op(em.sec_body, opc, &[spv_ty, res_id, x]);
                    }
                    _ => {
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
                                target: "spirv-1.3",
                                detail: format!(
                                    "GLSL.std.450 transcendental {op:?} does not support f64"
                                ),
                            });
                        }
                        let ext = match op {
                            UnaryOp::Abs => {
                                if s.is_float() {
                                    GLSL_FABS
                                } else {
                                    GLSL_SABS
                                }
                            }
                            UnaryOp::Sqrt => GLSL_SQRT,
                            UnaryOp::Rsqrt => GLSL_INV_SQRT,
                            UnaryOp::Exp => GLSL_EXP,
                            UnaryOp::Exp2 => GLSL_EXP2,
                            UnaryOp::Ln => GLSL_LOG,
                            UnaryOp::Log2 => GLSL_LOG2,
                            UnaryOp::Sin => GLSL_SIN,
                            UnaryOp::Cos => GLSL_COS,
                            UnaryOp::Tan => GLSL_TAN,
                            UnaryOp::Tanh => GLSL_TANH,
                            UnaryOp::Floor => GLSL_FLOOR,
                            UnaryOp::Ceil => GLSL_CEIL,
                            UnaryOp::Round => GLSL_ROUND,
                            UnaryOp::Trunc => GLSL_TRUNC,
                            UnaryOp::Fract => GLSL_FRACT,
                            UnaryOp::Neg | UnaryOp::Not => unreachable!(),
                        };
                        encode_op(em.sec_body, OP_EXT_INST, &[spv_ty, res_id, glsl_id, ext, x]);
                    }
                }
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::Fma { dst, a, b, c } => {
                let spv_ty = em.ir_ty(module.value_type(dst))?;
                let res_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    OP_EXT_INST,
                    &[
                        spv_ty,
                        res_id,
                        glsl_id,
                        GLSL_FMA,
                        val_ids[a.0 as usize],
                        val_ids[b.0 as usize],
                        val_ids[c.0 as usize],
                    ],
                );
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::Clamp { dst, x, lo, hi } => {
                let ir_ty = module.value_type(dst);
                let spv_ty = em.ir_ty(ir_ty)?;
                let res_id = em.fresh_id();
                let ext = if ir_ty.scalar().is_float() {
                    GLSL_FCLAMP
                } else if ir_ty.scalar().is_signed_int() {
                    GLSL_SCLAMP
                } else {
                    GLSL_UCLAMP
                };
                encode_op(
                    em.sec_body,
                    OP_EXT_INST,
                    &[
                        spv_ty,
                        res_id,
                        glsl_id,
                        ext,
                        val_ids[x.0 as usize],
                        val_ids[lo.0 as usize],
                        val_ids[hi.0 as usize],
                    ],
                );
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::Select {
                dst,
                cond,
                on_true,
                on_false,
            } => {
                let dst_ir_ty = module.value_type(dst);
                let spv_ty = em.ir_ty(dst_ir_ty)?;
                let cond_id = if dst_ir_ty.lanes() > 1 {
                    // SPIR-V 1.3 requires OpSelect's Condition to be a boolean vector
                    // matching the lane width of vector Object 1 / Object 2.
                    let lanes = usize::from(dst_ir_ty.lanes());
                    let bvec_ir_ty = IrType::from_lanes(ScalarType::Bool, dst_ir_ty.lanes())
                        .unwrap_or(IrType::Scalar(ScalarType::Bool));
                    let bvec_spv_ty = em.ir_ty(bvec_ir_ty)?;
                    let splat_id = em.fresh_id();
                    let c = val_ids[cond.0 as usize];
                    let mut ops = [0u32; 6];
                    ops[0] = bvec_spv_ty;
                    ops[1] = splat_id;
                    for lane in 0..lanes {
                        ops[2 + lane] = c;
                    }
                    encode_op(em.sec_body, OP_COMPOSITE_CONSTRUCT, &ops[..2 + lanes]);
                    splat_id
                } else {
                    val_ids[cond.0 as usize]
                };
                let res_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    OP_SELECT,
                    &[
                        spv_ty,
                        res_id,
                        cond_id,
                        val_ids[on_true.0 as usize],
                        val_ids[on_false.0 as usize],
                    ],
                );
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::Compare { dst, op, lhs, rhs } => {
                let bool_ty = em.scalar_ty(ScalarType::Bool)?;
                let s = module.value_type(lhs).scalar();
                let opc = if s == ScalarType::Bool {
                    match op {
                        CompareOp::Eq => OP_LOGICAL_EQUAL,
                        CompareOp::Ne => OP_LOGICAL_NOT_EQUAL,
                        _ => {
                            return Err(IrError::TypeMismatch {
                                inst_index: 0,
                                detail: format!("ordering compare {op:?} on bool in SPIR-V"),
                            });
                        }
                    }
                } else {
                    match (s.is_float(), s.is_signed_int(), op) {
                        (true, _, CompareOp::Eq) => OP_F_ORD_EQUAL,
                        (true, _, CompareOp::Ne) => OP_F_UNORD_NOT_EQUAL,
                        (true, _, CompareOp::Lt) => OP_F_ORD_LESS_THAN,
                        (true, _, CompareOp::Le) => OP_F_ORD_LESS_THAN_EQUAL,
                        (true, _, CompareOp::Gt) => OP_F_ORD_GREATER_THAN,
                        (true, _, CompareOp::Ge) => OP_F_ORD_GREATER_THAN_EQUAL,
                        (false, _, CompareOp::Eq) => OP_I_EQUAL,
                        (false, _, CompareOp::Ne) => OP_I_NOT_EQUAL,
                        (false, true, CompareOp::Lt) => OP_S_LESS_THAN,
                        (false, true, CompareOp::Le) => OP_S_LESS_THAN_EQUAL,
                        (false, true, CompareOp::Gt) => OP_S_GREATER_THAN,
                        (false, true, CompareOp::Ge) => OP_S_GREATER_THAN_EQUAL,
                        (false, false, CompareOp::Lt) => OP_U_LESS_THAN,
                        (false, false, CompareOp::Le) => OP_U_LESS_THAN_EQUAL,
                        (false, false, CompareOp::Gt) => OP_U_GREATER_THAN,
                        (false, false, CompareOp::Ge) => OP_U_GREATER_THAN_EQUAL,
                    }
                };
                let res_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    opc,
                    &[
                        bool_ty,
                        res_id,
                        val_ids[lhs.0 as usize],
                        val_ids[rhs.0 as usize],
                    ],
                );
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::Logical { dst, op, lhs, rhs } => {
                let bool_ty = em.scalar_ty(ScalarType::Bool)?;
                let opc = match op {
                    LogicalOp::And => OP_LOGICAL_AND,
                    LogicalOp::Or => OP_LOGICAL_OR,
                };
                let res_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    opc,
                    &[
                        bool_ty,
                        res_id,
                        val_ids[lhs.0 as usize],
                        val_ids[rhs.0 as usize],
                    ],
                );
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::Cast { dst, src, to } => {
                let from = module.value_type(src).scalar();
                let dst_ty = em.scalar_ty(to)?;
                let src_id = val_ids[src.0 as usize];
                if from == to {
                    val_ids[dst.0 as usize] = src_id;
                } else {
                    let res_id = em.fresh_id();
                    let opc = match (
                        from.is_float(),
                        to.is_float(),
                        from.is_signed_int(),
                        to.is_signed_int(),
                    ) {
                        (true, true, _, _) => OP_F_CONVERT,
                        (true, false, _, true) => OP_CONVERT_F_TO_S,
                        (true, false, _, false) => OP_CONVERT_F_TO_U,
                        (false, true, true, _) => OP_CONVERT_S_TO_F,
                        (false, true, false, _) => OP_CONVERT_U_TO_F,
                        // i32 <-> u32 are same width 32-bit ints in SPIR-V
                        (false, false, _, _) => OP_BITCAST,
                    };
                    encode_op(em.sec_body, opc, &[dst_ty, res_id, src_id]);
                    val_ids[dst.0 as usize] = res_id;
                }
            }
            Inst::Bitcast { dst, src, to } => {
                let from = module.value_type(src).scalar();
                let src_id = val_ids[src.0 as usize];
                if from == to {
                    val_ids[dst.0 as usize] = src_id;
                } else {
                    let dst_ty = em.scalar_ty(to)?;
                    let res_id = em.fresh_id();
                    encode_op(em.sec_body, OP_BITCAST, &[dst_ty, res_id, src_id]);
                    val_ids[dst.0 as usize] = res_id;
                }
            }
            Inst::VecConstruct { dst, ty, elems } => {
                let dst_ty = em.ir_ty(ty)?;
                let res_id = em.fresh_id();
                let lanes = usize::from(ty.lanes());
                let mut ops = [0u32; 6];
                ops[0] = dst_ty;
                ops[1] = res_id;
                for lane in 0..lanes {
                    ops[2 + lane] = val_ids[elems[lane].0 as usize];
                }
                encode_op(em.sec_body, OP_COMPOSITE_CONSTRUCT, &ops[..2 + lanes]);
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::VecExtract { dst, vec, lane } => {
                let dst_ty = em.ir_ty(module.value_type(dst))?;
                let res_id = em.fresh_id();
                encode_op(
                    em.sec_body,
                    OP_COMPOSITE_EXTRACT,
                    &[dst_ty, res_id, val_ids[vec.0 as usize], u32::from(lane)],
                );
                val_ids[dst.0 as usize] = res_id;
            }
            Inst::WorkgroupBarrier => {
                if let Some((scope_id, sem_id)) = barrier_scope {
                    encode_op(
                        em.sec_body,
                        OP_CONTROL_BARRIER,
                        &[scope_id, scope_id, sem_id],
                    );
                }
            }
            Inst::If { cond } => {
                let then_label = em.fresh_id();
                let else_label = em.fresh_id();
                let merge_label = em.fresh_id();
                encode_op(em.sec_body, OP_SELECTION_MERGE, &[merge_label, 0]);
                encode_op(
                    em.sec_body,
                    OP_BRANCH_CONDITIONAL,
                    &[val_ids[cond.0 as usize], then_label, else_label],
                );
                encode_op(em.sec_body, OP_LABEL, &[then_label]);
                cf_stack.push(SpvControl::If {
                    else_label,
                    merge_label,
                    in_else: false,
                });
                block_terminated = false;
            }
            Inst::Else => {
                if let Some(SpvControl::If {
                    else_label,
                    merge_label,
                    in_else,
                }) = cf_stack.last_mut()
                {
                    if !block_terminated {
                        encode_op(em.sec_body, OP_BRANCH, &[*merge_label]);
                    }
                    encode_op(em.sec_body, OP_LABEL, &[*else_label]);
                    *in_else = true;
                    block_terminated = false;
                }
            }
            Inst::EndIf => {
                if let Some(SpvControl::If {
                    else_label,
                    merge_label,
                    in_else,
                }) = cf_stack.pop()
                {
                    if !block_terminated {
                        encode_op(em.sec_body, OP_BRANCH, &[merge_label]);
                    }
                    if !in_else {
                        encode_op(em.sec_body, OP_LABEL, &[else_label]);
                        encode_op(em.sec_body, OP_BRANCH, &[merge_label]);
                    }
                    encode_op(em.sec_body, OP_LABEL, &[merge_label]);
                    block_terminated = false;
                }
            }
            Inst::ForRange {
                var,
                start,
                end,
                step,
            } => {
                let (var_id, var_ty) = local_vars[var.0 as usize];
                let bool_ty = em.scalar_ty(ScalarType::Bool)?;
                let is_signed = module.vars()[var.0 as usize].ty.scalar().is_signed_int();

                encode_op(em.sec_body, OP_STORE, &[var_id, val_ids[start.0 as usize]]);
                let header_label = em.fresh_id();
                let body_label = em.fresh_id();
                let cont_label = em.fresh_id();
                let merge_label = em.fresh_id();

                encode_op(em.sec_body, OP_BRANCH, &[header_label]);
                encode_op(em.sec_body, OP_LABEL, &[header_label]);
                let cur_id = em.fresh_id();
                encode_op(em.sec_body, OP_LOAD, &[var_ty, cur_id, var_id]);
                let cond_id = em.fresh_id();
                let cmp_op = if is_signed {
                    OP_S_LESS_THAN
                } else {
                    OP_U_LESS_THAN
                };
                encode_op(
                    em.sec_body,
                    cmp_op,
                    &[bool_ty, cond_id, cur_id, val_ids[end.0 as usize]],
                );
                encode_op(em.sec_body, OP_LOOP_MERGE, &[merge_label, cont_label, 0]);
                encode_op(
                    em.sec_body,
                    OP_BRANCH_CONDITIONAL,
                    &[cond_id, body_label, merge_label],
                );
                encode_op(em.sec_body, OP_LABEL, &[body_label]);
                cf_stack.push(SpvControl::For {
                    var,
                    step,
                    header_label,
                    cont_label,
                    merge_label,
                });
                block_terminated = false;
            }
            Inst::EndFor => {
                if let Some(SpvControl::For {
                    var,
                    step,
                    header_label,
                    cont_label,
                    merge_label,
                }) = cf_stack.pop()
                {
                    if !block_terminated {
                        encode_op(em.sec_body, OP_BRANCH, &[cont_label]);
                    }
                    encode_op(em.sec_body, OP_LABEL, &[cont_label]);
                    let (var_id, var_ty) = local_vars[var.0 as usize];
                    let cur_id = em.fresh_id();
                    encode_op(em.sec_body, OP_LOAD, &[var_ty, cur_id, var_id]);
                    let next_id = em.fresh_id();
                    encode_op(
                        em.sec_body,
                        OP_I_ADD,
                        &[var_ty, next_id, cur_id, val_ids[step.0 as usize]],
                    );
                    encode_op(em.sec_body, OP_STORE, &[var_id, next_id]);
                    encode_op(em.sec_body, OP_BRANCH, &[header_label]);
                    encode_op(em.sec_body, OP_LABEL, &[merge_label]);
                    block_terminated = false;
                }
            }
            Inst::Loop => {
                let header_label = em.fresh_id();
                let body_label = em.fresh_id();
                let cont_label = em.fresh_id();
                let merge_label = em.fresh_id();
                encode_op(em.sec_body, OP_BRANCH, &[header_label]);
                encode_op(em.sec_body, OP_LABEL, &[header_label]);
                encode_op(em.sec_body, OP_LOOP_MERGE, &[merge_label, cont_label, 0]);
                encode_op(em.sec_body, OP_BRANCH, &[body_label]);
                encode_op(em.sec_body, OP_LABEL, &[body_label]);
                cf_stack.push(SpvControl::Loop {
                    header_label,
                    cont_label,
                    merge_label,
                });
                block_terminated = false;
            }
            Inst::BreakIf { cond } => {
                if let Some(merge_label) = cf_stack.find_loop_merge() {
                    let after_label = em.fresh_id();
                    encode_op(em.sec_body, OP_SELECTION_MERGE, &[after_label, 0]);
                    encode_op(
                        em.sec_body,
                        OP_BRANCH_CONDITIONAL,
                        &[val_ids[cond.0 as usize], merge_label, after_label],
                    );
                    encode_op(em.sec_body, OP_LABEL, &[after_label]);
                    block_terminated = false;
                }
            }
            Inst::EndLoop => {
                if let Some(SpvControl::Loop {
                    header_label,
                    cont_label,
                    merge_label,
                }) = cf_stack.pop()
                {
                    if !block_terminated {
                        encode_op(em.sec_body, OP_BRANCH, &[cont_label]);
                    }
                    encode_op(em.sec_body, OP_LABEL, &[cont_label]);
                    encode_op(em.sec_body, OP_BRANCH, &[header_label]);
                    encode_op(em.sec_body, OP_LABEL, &[merge_label]);
                    block_terminated = false;
                }
            }
            Inst::Return => {
                encode_op(em.sec_body, OP_RETURN, &[]);
                block_terminated = true;
            }
        }
    }

    if !block_terminated {
        encode_op(em.sec_body, OP_RETURN, &[]);
    }
    encode_op(em.sec_body, OP_FUNCTION_END, &[]);

    let bound = em.next_id;

    // 9. Assemble final SPIR-V 1.3 binary stream into `ws.spv_out` (strict §2.4 order)
    let _ = SC_UNIFORM_CONSTANT;
    ws.spv_out.extend_from_slice(&[
        SPIRV_MAGIC,
        SPIRV_VERSION_1_3,
        HEPHAESTUS_SPIRV_GENERATOR,
        bound,
        0,
    ]);
    ws.spv_out.extend_from_slice(ws.spv_sections[0].as_slice());
    ws.spv_out.extend_from_slice(ws.spv_debug.as_slice());
    ws.spv_out.extend_from_slice(ws.spv_sections[1].as_slice());
    ws.spv_out.extend_from_slice(ws.spv_sections[2].as_slice());
    ws.spv_out.extend_from_slice(ws.spv_sections[3].as_slice());

    verify_spirv_binary_with_scratch(ws.spv_out.as_slice(), &mut ws.spv_defined_ids)?;
    Ok(ws.spv_out.as_slice())
}

/// Self-contained structural verifier for binary SPIR-V 1.3 streams emitted by
/// [`emit_spirv`].
///
/// Verifies header magic/version/bound/schema, instruction word-count framing,
/// SPIR-V §2.4 logical section monotonicity, unique SSA result IDs within
/// `1..bound`, `OpEntryPoint GLCompute`, and balanced `OpFunction`/`OpFunctionEnd`
/// with properly terminated basic blocks.
///
/// # Errors
/// Returns [`IrError::EmitFailed`] if any structural invariant is violated.
pub fn verify_spirv_binary(words: &[u32]) -> Result<()> {
    let mut defined_ids = Vec::new();
    verify_spirv_binary_with_scratch(words, &mut defined_ids)
}

fn verify_spirv_binary_with_scratch(words: &[u32], defined_ids: &mut Vec<bool>) -> Result<()> {
    if words.len() < 5 {
        return Err(IrError::EmitFailed {
            target: "spirv-1.3",
            detail: "truncated SPIR-V header (< 5 words)".to_owned(),
        });
    }
    if words[0] != SPIRV_MAGIC {
        return Err(IrError::EmitFailed {
            target: "spirv-1.3",
            detail: format!("invalid SPIR-V magic 0x{:08x}", words[0]),
        });
    }
    if words[1] != SPIRV_VERSION_1_3 {
        return Err(IrError::EmitFailed {
            target: "spirv-1.3",
            detail: format!("unexpected SPIR-V version 0x{:08x}", words[1]),
        });
    }
    let bound = words[3];
    if bound < 2 || words[4] != 0 {
        return Err(IrError::EmitFailed {
            target: "spirv-1.3",
            detail: format!(
                "invalid SPIR-V bound ({bound}) or non-zero schema ({})",
                words[4]
            ),
        });
    }

    let mut pos = 5usize;
    let mut section = 0u8;
    let mut seen_entry_point = false;
    let mut seen_memory_model = false;
    let mut in_function = false;
    let mut in_block = false;
    let mut pending_merge: Option<u16> = None;
    defined_ids.clear();
    defined_ids.resize(bound as usize, false);

    while pos < words.len() {
        let header = words[pos];
        let word_count = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        if word_count == 0 || pos + word_count > words.len() {
            return Err(IrError::EmitFailed {
                target: "spirv-1.3",
                detail: format!("truncated instruction at word {pos} (count={word_count})"),
            });
        }
        let operands = &words[pos + 1..pos + word_count];

        let inst_section = match opcode {
            OP_CAPABILITY => 1,
            OP_EXT_INST_IMPORT => 2,
            OP_MEMORY_MODEL => {
                seen_memory_model = true;
                3
            }
            OP_ENTRY_POINT => {
                if operands.first().copied() == Some(EXEC_MODEL_GL_COMPUTE) {
                    seen_entry_point = true;
                }
                4
            }
            OP_EXECUTION_MODE => 5,
            OP_NAME | OP_MEMBER_NAME => 6,
            OP_DECORATE | OP_MEMBER_DECORATE => 7,
            OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_INT
            | OP_TYPE_FLOAT
            | OP_TYPE_VECTOR
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
            | OP_TYPE_POINTER
            | OP_TYPE_FUNCTION
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_NULL => 8,
            OP_VARIABLE if !in_function => 8,
            OP_FUNCTION => {
                if in_function {
                    return Err(IrError::EmitFailed {
                        target: "spirv-1.3",
                        detail: "nested OpFunction".to_owned(),
                    });
                }
                in_function = true;
                9
            }
            OP_FUNCTION_END => {
                if !in_function || in_block {
                    return Err(IrError::EmitFailed {
                        target: "spirv-1.3",
                        detail: "OpFunctionEnd outside function or inside unterminated block"
                            .to_owned(),
                    });
                }
                in_function = false;
                9
            }
            _ => {
                if !in_function {
                    return Err(IrError::EmitFailed {
                        target: "spirv-1.3",
                        detail: format!("body opcode {opcode} outside OpFunction"),
                    });
                }
                9
            }
        };

        if inst_section < section {
            return Err(IrError::EmitFailed {
                target: "spirv-1.3",
                detail: format!(
                    "SPIR-V section order violation at word {pos}: opcode {opcode} (sec {inst_section} < {section})"
                ),
            });
        }
        section = inst_section;

        // Track result IDs for instructions that define a new SSA <id>
        let result_id = match opcode {
            OP_EXT_INST_IMPORT
            | OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_INT
            | OP_TYPE_FLOAT
            | OP_TYPE_VECTOR
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
            | OP_TYPE_POINTER
            | OP_TYPE_FUNCTION
            | OP_LABEL => operands.first().copied(),
            OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_NULL
            | OP_FUNCTION
            | OP_VARIABLE
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_EXT_INST
            | OP_SELECT
            | OP_BITCAST
            | OP_F_CONVERT
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_U_TO_F
            | OP_S_NEGATE
            | OP_F_NEGATE
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | OP_U_DIV
            | OP_S_DIV
            | OP_F_DIV
            | OP_U_MOD
            | OP_S_REM
            | OP_F_REM
            | OP_LOGICAL_EQUAL
            | OP_LOGICAL_NOT_EQUAL
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_GREATER_THAN
            | OP_S_GREATER_THAN
            | OP_U_GREATER_THAN_EQUAL
            | OP_S_GREATER_THAN_EQUAL
            | OP_U_LESS_THAN
            | OP_S_LESS_THAN
            | OP_U_LESS_THAN_EQUAL
            | OP_S_LESS_THAN_EQUAL
            | OP_F_ORD_EQUAL
            | OP_F_UNORD_NOT_EQUAL
            | OP_F_ORD_LESS_THAN
            | OP_F_ORD_GREATER_THAN
            | OP_F_ORD_LESS_THAN_EQUAL
            | OP_F_ORD_GREATER_THAN_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_NOT => operands.get(1).copied(),
            _ => None,
        };

        if let Some(id) = result_id {
            if id == 0 || id >= bound {
                return Err(IrError::EmitFailed {
                    target: "spirv-1.3",
                    detail: format!("result id %{id} out of range 1..{bound}"),
                });
            }
            if defined_ids[id as usize] {
                return Err(IrError::EmitFailed {
                    target: "spirv-1.3",
                    detail: format!("duplicate SSA definition of %{id}"),
                });
            }
            defined_ids[id as usize] = true;
        }

        if let Some(merge_op) = pending_merge.take()
            && !matches!(opcode, OP_BRANCH | OP_BRANCH_CONDITIONAL)
        {
            return Err(IrError::EmitFailed {
                target: "spirv-1.3",
                detail: format!(
                    "merge instruction {merge_op} must immediately precede OpBranch or OpBranchConditional (found opcode {opcode} at word {pos})"
                ),
            });
        }
        if matches!(opcode, OP_LOOP_MERGE | OP_SELECTION_MERGE) {
            pending_merge = Some(opcode);
        }

        if opcode == OP_LABEL {
            if in_block {
                return Err(IrError::EmitFailed {
                    target: "spirv-1.3",
                    detail: format!("OpLabel at word {pos} while previous block was unterminated"),
                });
            }
            in_block = true;
        } else if matches!(opcode, OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_RETURN) {
            if !in_block {
                return Err(IrError::EmitFailed {
                    target: "spirv-1.3",
                    detail: format!("terminator opcode {opcode} outside basic block at word {pos}"),
                });
            }
            in_block = false;
        }

        pos += word_count;
    }

    if in_function || in_block || pending_merge.is_some() || !seen_entry_point || !seen_memory_model
    {
        return Err(IrError::EmitFailed {
            target: "spirv-1.3",
            detail:
                "incomplete SPIR-V module (missing entry point, memory model, or OpFunctionEnd)"
                    .to_owned(),
        });
    }
    Ok(())
}
