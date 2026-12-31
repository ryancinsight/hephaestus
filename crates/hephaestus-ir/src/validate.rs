//! Single-pass `O(N)` compute IR validator, capability inference, and zero-allocation
//! 128-bit streaming content hash (`IrModuleHash`).

use crate::error::{IrError, Result};
use crate::ir::{BinaryOp, BindingKind, BufferAccess, CompareOp, ComputeModule, Inst, UnaryOp};
use crate::scalar::{IrType, ScalarType, ValueId};

/// Default maximum threads per workgroup accepted during validation (Vulkan/Metal/DX12/CUDA portable floor).
pub const MAX_WORKGROUP_INVOCATIONS: u32 = 1024;

/// Compact 1-byte bitflag summarizing optional capabilities required by a [`ComputeModule`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IrCapabilities {
    bits: u8,
}

impl IrCapabilities {
    const F16: u8 = 1 << 0;
    const F64: u8 = 1 << 1;
    const BF16: u8 = 1 << 2;
    const SHARED_MEMORY: u8 = 1 << 3;
    const BARRIER: u8 = 1 << 4;
    const VECTOR_OPS: u8 = 1 << 5;

    /// Whether the kernel uses `f16` values.
    #[inline]
    #[must_use]
    pub const fn uses_f16(self) -> bool {
        self.bits & Self::F16 != 0
    }

    /// Whether the kernel uses `f64` values.
    #[inline]
    #[must_use]
    pub const fn uses_f64(self) -> bool {
        self.bits & Self::F64 != 0
    }

    /// Whether the kernel uses `bf16` values.
    #[inline]
    #[must_use]
    pub const fn uses_bf16(self) -> bool {
        self.bits & Self::BF16 != 0
    }

    /// Whether the kernel declares or accesses workgroup shared memory.
    #[inline]
    #[must_use]
    pub const fn uses_shared_memory(self) -> bool {
        self.bits & Self::SHARED_MEMORY != 0
    }

    /// Whether the kernel issues a workgroup barrier.
    #[inline]
    #[must_use]
    pub const fn uses_barrier(self) -> bool {
        self.bits & Self::BARRIER != 0
    }

    /// Whether the kernel uses 2/3/4-lane vector values.
    #[inline]
    #[must_use]
    pub const fn uses_vectors(self) -> bool {
        self.bits & Self::VECTOR_OPS != 0
    }

    /// Raw packed capability byte.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.bits
    }

    #[inline]
    fn record_type(&mut self, ty: IrType) {
        if ty.lanes() > 1 {
            self.bits |= Self::VECTOR_OPS;
        }
        match ty.scalar() {
            ScalarType::F16 => self.bits |= Self::F16,
            ScalarType::F64 => self.bits |= Self::F64,
            ScalarType::Bf16 => self.bits |= Self::BF16,
            _ => {}
        }
    }
}

/// Static metrics collected during single-pass IR validation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModuleMetrics {
    /// Total instructions in the flat stream.
    pub instruction_count: u32,
    /// Total SSA values defined.
    pub value_count: u32,
    /// Total resource bindings declared.
    pub binding_count: u16,
    /// Total workgroup shared memory bytes across all declared shared arrays.
    pub shared_memory_bytes: u32,
    /// Maximum structured control-flow nesting depth.
    pub max_control_depth: u16,
}

/// Deterministic 128-bit streaming content hash of a validated [`ComputeModule`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IrModuleHash {
    /// Lower 64 hash bits.
    pub lo: u64,
    /// Upper 64 hash bits.
    pub hi: u64,
}

impl IrModuleHash {
    /// Zero sentinel hash used before validation completes.
    pub const ZERO: Self = Self { lo: 0, hi: 0 };
}

struct Hasher128 {
    h1: u64,
    h2: u64,
}

impl Hasher128 {
    const fn new() -> Self {
        Self {
            h1: 0xcbf2_9ce4_8422_2325,
            h2: 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    fn mix_u64(&mut self, x: u64) {
        self.h1 ^= x;
        self.h1 = self.h1.wrapping_mul(0x0100_0000_01b3);
        self.h2 = self
            .h2
            .rotate_left(13)
            .wrapping_add(x.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        self.h2 = self.h2.wrapping_mul(0x94d0_49bb_1331_11eb);
    }

    #[inline]
    fn mix_bytes(&mut self, bytes: &[u8]) {
        self.mix_u64(bytes.len() as u64);
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(chunk);
            self.mix_u64(u64::from_le_bytes(arr));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut arr = [0u8; 8];
            arr[..rem.len()].copy_from_slice(rem);
            self.mix_u64(u64::from_le_bytes(arr));
        }
    }

    #[inline]
    const fn finish(self) -> IrModuleHash {
        IrModuleHash {
            lo: self.h1,
            hi: self.h2,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ControlFrame {
    If { seen_else: bool },
    For,
    Loop,
}

const FLAG_EVER_DEFINED: u8 = 1 << 0;
const FLAG_IN_SCOPE: u8 = 1 << 1;

struct ValFlags {
    inline: [u8; 256],
    len: usize,
    heap: Vec<u8>,
}

impl ValFlags {
    fn new(len: usize) -> Self {
        let heap = if len > 256 { vec![0; len] } else { Vec::new() };
        Self {
            inline: [0; 256],
            len,
            heap,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<u8> {
        if self.len <= 256 {
            (idx < self.len).then(|| self.inline[idx])
        } else {
            self.heap.get(idx).copied()
        }
    }

    #[inline]
    fn get_mut(&mut self, idx: usize) -> Option<&mut u8> {
        if self.len <= 256 {
            (idx < self.len).then(|| &mut self.inline[idx])
        } else {
            self.heap.get_mut(idx)
        }
    }
}

struct InlineStack<T: Copy, const N: usize> {
    inline: [Option<T>; N],
    inline_len: usize,
    overflow: Vec<T>,
}

impl<T: Copy, const N: usize> InlineStack<T, N> {
    const fn new() -> Self {
        Self {
            inline: [None; N],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    #[inline]
    fn push(&mut self, val: T) {
        if self.inline_len < N {
            self.inline[self.inline_len] = Some(val);
            self.inline_len += 1;
        } else {
            self.overflow.push(val);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        if let Some(val) = self.overflow.pop() {
            return Some(val);
        }
        if self.inline_len > 0 {
            self.inline_len -= 1;
            return self.inline[self.inline_len].take();
        }
        None
    }

    #[inline]
    fn last_mut(&mut self) -> Option<&mut T> {
        if !self.overflow.is_empty() {
            return self.overflow.last_mut();
        }
        if self.inline_len > 0 {
            return self.inline[self.inline_len - 1].as_mut();
        }
        None
    }

    fn rfind(&self, pred: impl Fn(&T) -> bool) -> Option<T> {
        for val in self.overflow.iter().rev() {
            if pred(val) {
                return Some(*val);
            }
        }
        for slot in self.inline[..self.inline_len].iter().rev() {
            if let Some(val) = slot
                && pred(val)
            {
                return Some(*val);
            }
        }
        None
    }
}

fn is_reserved_ir_identifier(name: &str) -> bool {
    matches!(name, "_gid" | "_lid" | "_wid" | "_nwg" | "_lidx")
        || name.starts_with("_UniformBlock")
        || name.starts_with("_StorageElem")
        || name
            .strip_prefix("_v")
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        || name
            .strip_prefix("_l")
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn validate_identifier(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(IrError::InvalidIdentifier {
            name: name.to_owned(),
            reason: "identifier must not be empty",
        });
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(IrError::InvalidIdentifier {
            name: name.to_owned(),
            reason: "identifier must start with an ASCII letter or '_'",
        });
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(IrError::InvalidIdentifier {
            name: name.to_owned(),
            reason: "identifier must contain only ASCII alphanumeric characters or '_'",
        });
    }
    if is_reserved_ir_identifier(name) {
        return Err(IrError::InvalidIdentifier {
            name: name.to_owned(),
            reason: "identifier collides with internal codegen symbol",
        });
    }
    Ok(())
}

/// Validate a [`ComputeModule`] in one linear pass and compute its capabilities,
/// metrics, and 128-bit content hash.
///
/// # Errors
/// Returns [`IrError`] on the first structural, typing, resource, or control-flow
/// violation encountered.
pub fn validate_module(
    module: &ComputeModule,
) -> Result<(IrCapabilities, ModuleMetrics, IrModuleHash)> {
    validate_identifier(module.entry_point())?;

    let wg = module.workgroup_size;
    if wg.x == 0 || wg.y == 0 || wg.z == 0 {
        return Err(IrError::InvalidWorkgroupSize {
            x: wg.x,
            y: wg.y,
            z: wg.z,
            reason: "all workgroup dimensions must be >= 1",
        });
    }
    let Some(total_wg) = wg.total_invocations() else {
        return Err(IrError::InvalidWorkgroupSize {
            x: wg.x,
            y: wg.y,
            z: wg.z,
            reason: "workgroup invocation count overflowed u32",
        });
    };
    if total_wg > MAX_WORKGROUP_INVOCATIONS {
        return Err(IrError::InvalidWorkgroupSize {
            x: wg.x,
            y: wg.y,
            z: wg.z,
            reason: "workgroup invocations exceed portable compute limit of 1024",
        });
    }

    let mut caps = IrCapabilities::default();
    let mut hasher = Hasher128::new();
    hasher.mix_bytes(module.entry_point().as_bytes());
    hasher.mix_u64((u64::from(wg.x) << 32) | u64::from(wg.y));
    hasher.mix_u64(u64::from(wg.z));

    // Validate bindings & check for duplicate (group, binding) slots and duplicate symbol names.
    let entry_name = module.entry_point();
    for (i, b) in module.bindings.iter().enumerate() {
        let bname = module.str(b.name);
        validate_identifier(bname)?;
        if bname == entry_name {
            return Err(IrError::InvalidIdentifier {
                name: bname.to_owned(),
                reason: "binding name collides with entry point name",
            });
        }
        for prev in &module.bindings[..i] {
            if prev.group == b.group && prev.binding == b.binding {
                return Err(IrError::DuplicateBinding {
                    group: b.group,
                    binding: b.binding,
                });
            }
            if module.str(prev.name) == bname {
                return Err(IrError::InvalidIdentifier {
                    name: bname.to_owned(),
                    reason: "duplicate binding identifier",
                });
            }
        }
        hasher.mix_bytes(bname.as_bytes());
        hasher.mix_u64((u64::from(b.group) << 32) | u64::from(b.binding));
        match b.kind {
            BindingKind::Storage { elem_type, access } => {
                if elem_type.scalar() == ScalarType::Bool {
                    return Err(IrError::TypeMismatch {
                        inst_index: 0,
                        detail: format!(
                            "storage binding '{bname}' cannot use non-host-shareable bool type"
                        ),
                    });
                }
                caps.record_type(elem_type);
                hasher.mix_u64(
                    0x0100_0000
                        | (u64::from(elem_type.scalar() as u8) << 8)
                        | (u64::from(elem_type.lanes()) << 16)
                        | u64::from(access as u8),
                );
            }
            BindingKind::Uniform {
                field_start,
                field_count,
                byte_size,
            } => {
                if field_count == 0 {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: 0,
                        kind: "uniform block (empty)",
                        handle: u32::try_from(i).unwrap_or(u32::MAX),
                    });
                }
                let start = field_start as usize;
                let end = start + (field_count as usize);
                if end > module.uniform_fields.len() {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: 0,
                        kind: "uniform field",
                        handle: u32::from(field_count),
                    });
                }
                hasher.mix_u64(0x0200_0000 | u64::from(byte_size));
                let fields = &module.uniform_fields[start..end];
                for (fi, f) in fields.iter().enumerate() {
                    let fname = module.str(f.name);
                    validate_identifier(fname)?;
                    for prev_f in &fields[..fi] {
                        if module.str(prev_f.name) == fname {
                            return Err(IrError::InvalidIdentifier {
                                name: fname.to_owned(),
                                reason: "duplicate uniform field identifier",
                            });
                        }
                    }
                    if f.ty.scalar() == ScalarType::Bool {
                        return Err(IrError::TypeMismatch {
                            inst_index: 0,
                            detail: format!(
                                "uniform field '{bname}.{fname}' cannot use non-host-shareable bool type"
                            ),
                        });
                    }
                    let field_end = f.offset.checked_add(f.ty.byte_size());
                    if field_end.is_none_or(|end| end > byte_size) {
                        return Err(IrError::TypeMismatch {
                            inst_index: 0,
                            detail: format!(
                                "uniform field '{bname}.{fname}' (offset {}, size {}) exceeds block byte_size {byte_size}",
                                f.offset,
                                f.ty.byte_size()
                            ),
                        });
                    }
                    caps.record_type(f.ty);
                    hasher.mix_bytes(fname.as_bytes());
                    hasher.mix_u64(
                        (u64::from(f.offset) << 16)
                            | (u64::from(f.ty.scalar() as u8) << 8)
                            | u64::from(f.ty.lanes()),
                    );
                }
            }
        }
    }

    // Validate shared memory declarations.
    let mut shared_bytes = 0u32;
    for (si, s) in module.shared.iter().enumerate() {
        let sname = module.str(s.name);
        validate_identifier(sname)?;
        if sname == entry_name || module.bindings.iter().any(|b| module.str(b.name) == sname) {
            return Err(IrError::InvalidIdentifier {
                name: sname.to_owned(),
                reason: "shared array identifier collides with entry point or binding",
            });
        }
        for prev_s in &module.shared[..si] {
            if module.str(prev_s.name) == sname {
                return Err(IrError::InvalidIdentifier {
                    name: sname.to_owned(),
                    reason: "duplicate shared array identifier",
                });
            }
        }
        if s.len == 0 {
            return Err(IrError::InvalidResourceRef {
                inst_index: 0,
                kind: "shared array (zero length)",
                handle: 0,
            });
        }
        if s.elem_type == ScalarType::Bool {
            return Err(IrError::TypeMismatch {
                inst_index: 0,
                detail: format!("shared array '{sname}' cannot use non-host-shareable bool type"),
            });
        }
        caps.bits |= IrCapabilities::SHARED_MEMORY;
        caps.record_type(IrType::Scalar(s.elem_type));
        shared_bytes = shared_bytes.saturating_add(s.len.saturating_mul(s.elem_type.byte_size()));
        hasher.mix_bytes(sname.as_bytes());
        hasher.mix_u64((u64::from(s.len) << 8) | u64::from(s.elem_type as u8));
    }

    // Record local variable types.
    for v in &module.vars {
        caps.record_type(v.ty);
        hasher.mix_u64((u64::from(v.ty.scalar() as u8) << 8) | u64::from(v.ty.lanes()));
    }

    struct ValidateState<'a> {
        module: &'a ComputeModule,
        val_flags: ValFlags,
        scope_defs: Vec<usize>,
        scope_marks: InlineStack<usize, 16>,
        caps: IrCapabilities,
    }

    impl ValidateState<'_> {
        #[inline]
        fn check_val(&self, inst_index: usize, id: ValueId) -> Result<IrType> {
            let idx = id.0 as usize;
            if self
                .val_flags
                .get(idx)
                .is_none_or(|f| f & FLAG_IN_SCOPE == 0)
            {
                return Err(IrError::InvalidValueRef {
                    inst_index,
                    value_id: id.0,
                });
            }
            Ok(self.module.value_types[idx])
        }

        #[inline]
        fn define_val(&mut self, inst_index: usize, id: ValueId, expected: IrType) -> Result<()> {
            let idx = id.0 as usize;
            let Some(flag) = self.val_flags.get_mut(idx) else {
                return Err(IrError::InvalidValueRef {
                    inst_index,
                    value_id: id.0,
                });
            };
            if *flag & FLAG_EVER_DEFINED != 0 {
                return Err(IrError::InvalidValueRef {
                    inst_index,
                    value_id: id.0,
                });
            }
            if self.module.value_types[idx] != expected {
                return Err(IrError::TypeMismatch {
                    inst_index,
                    detail: format!(
                        "value v{} declared as {:?}, instruction produces {:?}",
                        id.0, self.module.value_types[idx], expected
                    ),
                });
            }
            *flag = FLAG_EVER_DEFINED | FLAG_IN_SCOPE;
            if !self.scope_marks.is_empty() {
                self.scope_defs.push(idx);
            }
            self.caps.record_type(expected);
            Ok(())
        }

        #[inline]
        fn enter_scope(&mut self) {
            self.scope_marks.push(self.scope_defs.len());
        }

        #[inline]
        fn exit_scope(&mut self) {
            if let Some(mark) = self.scope_marks.pop() {
                for v in self.scope_defs.drain(mark..) {
                    if let Some(flag) = self.val_flags.get_mut(v) {
                        *flag &= !FLAG_IN_SCOPE;
                    }
                }
            }
        }
    }

    let mut st = ValidateState {
        module,
        val_flags: ValFlags::new(module.value_types.len()),
        scope_defs: Vec::new(),
        scope_marks: InlineStack::new(),
        caps,
    };
    let mut cf_stack: InlineStack<ControlFrame, 16> = InlineStack::new();
    let mut max_depth: u16 = 0;

    for (idx, &inst) in module.insts.iter().enumerate() {
        hash_inst(&mut hasher, inst);
        match inst {
            Inst::ConstBool { dst, .. } => {
                st.define_val(idx, dst, IrType::Scalar(ScalarType::Bool))?;
            }
            Inst::ConstI32 { dst, .. } => {
                st.define_val(idx, dst, IrType::Scalar(ScalarType::I32))?;
            }
            Inst::ConstU32 { dst, .. } | Inst::Builtin { dst, .. } => {
                st.define_val(idx, dst, IrType::Scalar(ScalarType::U32))?;
            }
            Inst::ConstF32 { dst, .. } => {
                st.define_val(idx, dst, IrType::Scalar(ScalarType::F32))?;
            }
            Inst::ConstF64 { dst, .. } => {
                st.define_val(idx, dst, IrType::Scalar(ScalarType::F64))?;
            }
            Inst::LoadStorage {
                dst,
                binding,
                index,
            } => {
                let idx_ty = st.check_val(idx, index)?;
                if !matches!(idx_ty, IrType::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("storage index must be u32 or i32, got {idx_ty:?}"),
                    });
                }
                let Some(decl) = module.bindings.get(binding.0 as usize) else {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "binding",
                        handle: u32::from(binding.0),
                    });
                };
                let BindingKind::Storage { elem_type, .. } = decl.kind else {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("binding {} is not a storage buffer", binding.0),
                    });
                };
                st.define_val(idx, dst, elem_type)?;
            }
            Inst::StoreStorage {
                binding,
                index,
                value,
            } => {
                let idx_ty = st.check_val(idx, index)?;
                if !matches!(idx_ty, IrType::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("storage index must be u32 or i32, got {idx_ty:?}"),
                    });
                }
                let val_ty = st.check_val(idx, value)?;
                let Some(decl) = module.bindings.get(binding.0 as usize) else {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "binding",
                        handle: u32::from(binding.0),
                    });
                };
                let BindingKind::Storage { elem_type, access } = decl.kind else {
                    return Err(IrError::WriteToReadOnlyBinding {
                        inst_index: idx,
                        binding: binding.0,
                    });
                };
                if access != BufferAccess::ReadWrite {
                    return Err(IrError::WriteToReadOnlyBinding {
                        inst_index: idx,
                        binding: binding.0,
                    });
                }
                if val_ty != elem_type {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("storage write expects {elem_type:?}, got {val_ty:?}"),
                    });
                }
            }
            Inst::LoadUniform {
                dst,
                binding,
                field,
            } => {
                let Some(range) = module.uniform_field_range(binding) else {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "uniform binding",
                        handle: u32::from(binding.0),
                    });
                };
                let fidx = range.start + usize::from(field);
                if fidx >= range.end {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "uniform field",
                        handle: u32::from(field),
                    });
                }
                let fty = module.uniform_fields[fidx].ty;
                st.define_val(idx, dst, fty)?;
            }
            Inst::LoadShared { dst, shared, index } => {
                let idx_ty = st.check_val(idx, index)?;
                if !matches!(idx_ty, IrType::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("shared index must be u32 or i32, got {idx_ty:?}"),
                    });
                }
                let Some(sdecl) = module.shared.get(shared.0 as usize) else {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "shared array",
                        handle: u32::from(shared.0),
                    });
                };
                st.define_val(idx, dst, IrType::Scalar(sdecl.elem_type))?;
            }
            Inst::StoreShared {
                shared,
                index,
                value,
            } => {
                let idx_ty = st.check_val(idx, index)?;
                if !matches!(idx_ty, IrType::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("shared index must be u32 or i32, got {idx_ty:?}"),
                    });
                }
                let val_ty = st.check_val(idx, value)?;
                let Some(sdecl) = module.shared.get(shared.0 as usize) else {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "shared array",
                        handle: u32::from(shared.0),
                    });
                };
                if val_ty != IrType::Scalar(sdecl.elem_type) {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!(
                            "shared write expects {:?}, got {val_ty:?}",
                            sdecl.elem_type
                        ),
                    });
                }
            }
            Inst::StoreVar { var, value } => {
                let val_ty = st.check_val(idx, value)?;
                let Some(vdecl) = module.vars.get(var.0 as usize) else {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "local variable",
                        handle: u32::from(var.0),
                    });
                };
                if val_ty != vdecl.ty {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("var write expects {:?}, got {val_ty:?}", vdecl.ty),
                    });
                }
            }
            Inst::LoadVar { dst, var } => {
                let Some(vdecl) = module.vars.get(var.0 as usize) else {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "local variable",
                        handle: u32::from(var.0),
                    });
                };
                st.define_val(idx, dst, vdecl.ty)?;
            }
            Inst::Binary { dst, op, lhs, rhs } => {
                let lty = st.check_val(idx, lhs)?;
                let rty = st.check_val(idx, rhs)?;
                if lty != rty {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("binary {op:?} operand mismatch: {lty:?} vs {rty:?}"),
                    });
                }
                if !lty.scalar().is_numeric() {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("binary {op:?} requires numeric operands, got {lty:?}"),
                    });
                }
                if matches!(
                    op,
                    BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::Shr
                ) && !lty.scalar().is_int()
                {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("bitwise {op:?} requires integer operands, got {lty:?}"),
                    });
                }
                st.define_val(idx, dst, lty)?;
            }
            Inst::Unary { dst, op, src } => {
                let sty = st.check_val(idx, src)?;
                let ok = match op {
                    UnaryOp::Neg | UnaryOp::Abs => {
                        sty.scalar().is_float() || sty.scalar().is_signed_int()
                    }
                    UnaryOp::Not => sty.scalar() == ScalarType::Bool || sty.scalar().is_int(),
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
                    | UnaryOp::Fract => sty.scalar().is_float(),
                };
                if !ok {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("unary {op:?} does not accept {sty:?}"),
                    });
                }
                st.define_val(idx, dst, sty)?;
            }
            Inst::Fma { dst, a, b, c } => {
                let ta = st.check_val(idx, a)?;
                let tb = st.check_val(idx, b)?;
                let tc = st.check_val(idx, c)?;
                if ta != tb || ta != tc || !ta.scalar().is_float() {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!(
                            "fma requires matching float operands, got ({ta:?}, {tb:?}, {tc:?})"
                        ),
                    });
                }
                st.define_val(idx, dst, ta)?;
            }
            Inst::Clamp { dst, x, lo, hi } => {
                let tx = st.check_val(idx, x)?;
                let tlo = st.check_val(idx, lo)?;
                let thi = st.check_val(idx, hi)?;
                if tx != tlo || tx != thi || !tx.scalar().is_numeric() {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!(
                            "clamp requires matching numeric operands, got ({tx:?}, {tlo:?}, {thi:?})"
                        ),
                    });
                }
                st.define_val(idx, dst, tx)?;
            }
            Inst::Select {
                dst,
                cond,
                on_true,
                on_false,
            } => {
                let tc = st.check_val(idx, cond)?;
                if tc != IrType::Scalar(ScalarType::Bool) {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("select condition must be bool, got {tc:?}"),
                    });
                }
                let tt = st.check_val(idx, on_true)?;
                let tf = st.check_val(idx, on_false)?;
                if tt != tf {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("select arms mismatch: {tt:?} vs {tf:?}"),
                    });
                }
                st.define_val(idx, dst, tt)?;
            }
            Inst::Compare { dst, op, lhs, rhs } => {
                let lty = st.check_val(idx, lhs)?;
                let rty = st.check_val(idx, rhs)?;
                if lty != rty || lty.lanes() != 1 {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!(
                            "compare requires matching scalars, got {lty:?} vs {rty:?}"
                        ),
                    });
                }
                if lty.scalar() == ScalarType::Bool && !matches!(op, CompareOp::Eq | CompareOp::Ne)
                {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("ordering comparison {op:?} is not valid on bool"),
                    });
                }
                st.define_val(idx, dst, IrType::Scalar(ScalarType::Bool))?;
            }
            Inst::Logical { dst, lhs, rhs, .. } => {
                let lty = st.check_val(idx, lhs)?;
                let rty = st.check_val(idx, rhs)?;
                if lty != IrType::Scalar(ScalarType::Bool)
                    || rty != IrType::Scalar(ScalarType::Bool)
                {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("logical op requires bool operands, got {lty:?}, {rty:?}"),
                    });
                }
                st.define_val(idx, dst, IrType::Scalar(ScalarType::Bool))?;
            }
            Inst::Cast { dst, src, to } => {
                let sty = st.check_val(idx, src)?;
                if sty.lanes() != 1 || !sty.scalar().is_numeric() || !to.is_numeric() {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("cast requires numeric scalars: {sty:?} -> {to:?}"),
                    });
                }
                st.define_val(idx, dst, IrType::Scalar(to))?;
            }
            Inst::Bitcast { dst, src, to } => {
                let sty = st.check_val(idx, src)?;
                if sty.lanes() != 1
                    || !sty.scalar().is_numeric()
                    || !to.is_numeric()
                    || sty.scalar().byte_size() != to.byte_size()
                {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!(
                            "bitcast requires equal-width numeric scalars: {sty:?} -> {to:?}"
                        ),
                    });
                }
                st.define_val(idx, dst, IrType::Scalar(to))?;
            }
            Inst::VecConstruct { dst, ty, elems } => {
                let lanes = ty.lanes();
                if lanes < 2 {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: "VecConstruct requires a 2, 3, or 4 lane vector type".to_owned(),
                    });
                }
                let expected_elem = IrType::Scalar(ty.scalar());
                for &e in &elems[..usize::from(lanes)] {
                    let ety = st.check_val(idx, e)?;
                    if ety != expected_elem {
                        return Err(IrError::TypeMismatch {
                            inst_index: idx,
                            detail: format!("VecConstruct expected {expected_elem:?}, got {ety:?}"),
                        });
                    }
                }
                st.define_val(idx, dst, ty)?;
            }
            Inst::VecExtract { dst, vec, lane } => {
                let vty = st.check_val(idx, vec)?;
                if vty.lanes() < 2 || lane >= vty.lanes() {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("VecExtract lane {lane} out of bounds for {vty:?}"),
                    });
                }
                st.define_val(idx, dst, IrType::Scalar(vty.scalar()))?;
            }
            Inst::WorkgroupBarrier => {
                st.caps.bits |= IrCapabilities::BARRIER;
            }
            Inst::If { cond } => {
                let cty = st.check_val(idx, cond)?;
                if cty != IrType::Scalar(ScalarType::Bool) {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("if condition must be bool, got {cty:?}"),
                    });
                }
                cf_stack.push(ControlFrame::If { seen_else: false });
                st.enter_scope();
                max_depth = max_depth.max(u16::try_from(cf_stack.len()).unwrap_or(u16::MAX));
            }
            Inst::Else => match cf_stack.last_mut() {
                Some(ControlFrame::If { seen_else }) if !*seen_else => {
                    *seen_else = true;
                    st.exit_scope();
                    st.enter_scope();
                }
                _ => {
                    return Err(IrError::UnbalancedControlFlow {
                        inst_index: idx,
                        detail: "Else without matching open If",
                    });
                }
            },
            Inst::EndIf => match cf_stack.pop() {
                Some(ControlFrame::If { .. }) => {
                    st.exit_scope();
                }
                _ => {
                    return Err(IrError::UnbalancedControlFlow {
                        inst_index: idx,
                        detail: "EndIf without matching open If",
                    });
                }
            },
            Inst::ForRange {
                var,
                start,
                end,
                step,
            } => {
                let Some(vdecl) = module.vars.get(var.0 as usize) else {
                    return Err(IrError::InvalidResourceRef {
                        inst_index: idx,
                        kind: "local variable",
                        handle: u32::from(var.0),
                    });
                };
                if vdecl.ty.lanes() != 1 || !vdecl.ty.scalar().is_int() {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!(
                            "ForRange induction var must be i32 or u32, got {:?}",
                            vdecl.ty
                        ),
                    });
                }
                let ts = st.check_val(idx, start)?;
                let te = st.check_val(idx, end)?;
                let tp = st.check_val(idx, step)?;
                if ts != vdecl.ty || te != vdecl.ty || tp != vdecl.ty {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!(
                            "ForRange bounds ({ts:?}, {te:?}, {tp:?}) must match var {:?}",
                            vdecl.ty
                        ),
                    });
                }
                cf_stack.push(ControlFrame::For);
                st.enter_scope();
                max_depth = max_depth.max(u16::try_from(cf_stack.len()).unwrap_or(u16::MAX));
            }
            Inst::EndFor => match cf_stack.pop() {
                Some(ControlFrame::For) => {
                    st.exit_scope();
                }
                _ => {
                    return Err(IrError::UnbalancedControlFlow {
                        inst_index: idx,
                        detail: "EndFor without matching open ForRange",
                    });
                }
            },
            Inst::Loop => {
                cf_stack.push(ControlFrame::Loop);
                st.enter_scope();
                max_depth = max_depth.max(u16::try_from(cf_stack.len()).unwrap_or(u16::MAX));
            }
            Inst::BreakIf { cond } => {
                let cty = st.check_val(idx, cond)?;
                if cty != IrType::Scalar(ScalarType::Bool) {
                    return Err(IrError::TypeMismatch {
                        inst_index: idx,
                        detail: format!("BreakIf condition must be bool, got {cty:?}"),
                    });
                }
                let innermost_loop =
                    cf_stack.rfind(|f| matches!(f, ControlFrame::Loop | ControlFrame::For));
                if !matches!(innermost_loop, Some(ControlFrame::Loop)) {
                    return Err(IrError::UnbalancedControlFlow {
                        inst_index: idx,
                        detail: "BreakIf must target an enclosing Loop (not ForRange)",
                    });
                }
            }
            Inst::EndLoop => match cf_stack.pop() {
                Some(ControlFrame::Loop) => {
                    st.exit_scope();
                }
                _ => {
                    return Err(IrError::UnbalancedControlFlow {
                        inst_index: idx,
                        detail: "EndLoop without matching open Loop",
                    });
                }
            },
            Inst::Return => {}
        }
    }

    if !cf_stack.is_empty() {
        return Err(IrError::UnbalancedControlFlow {
            inst_index: module.insts.len(),
            detail: "unclosed If / ForRange / Loop block at end of kernel",
        });
    }

    let metrics = ModuleMetrics {
        instruction_count: u32::try_from(module.insts.len()).unwrap_or(u32::MAX),
        value_count: u32::try_from(module.value_types.len()).unwrap_or(u32::MAX),
        binding_count: u16::try_from(module.bindings.len()).unwrap_or(u16::MAX),
        shared_memory_bytes: shared_bytes,
        max_control_depth: max_depth,
    };

    Ok((st.caps, metrics, hasher.finish()))
}

fn hash_inst(h: &mut Hasher128, inst: Inst) {
    match inst {
        Inst::ConstBool { dst, val } => {
            h.mix_u64(0x01 | (u64::from(dst.0) << 16) | (u64::from(val) << 8));
        }
        Inst::ConstI32 { dst, val } => {
            h.mix_u64(0x02 | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(val.cast_unsigned()));
        }
        Inst::ConstU32 { dst, val } => {
            h.mix_u64(0x03 | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(val));
        }
        Inst::ConstF32 { dst, bits } => {
            h.mix_u64(0x04 | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(bits));
        }
        Inst::ConstF64 { dst, bits } => {
            h.mix_u64(0x05 | (u64::from(dst.0) << 32));
            h.mix_u64(bits);
        }
        Inst::Builtin { dst, builtin } => {
            h.mix_u64(0x06 | (u64::from(builtin as u8) << 8) | (u64::from(dst.0) << 16));
        }
        Inst::LoadStorage {
            dst,
            binding,
            index,
        } => {
            h.mix_u64(0x07 | (u64::from(binding.0) << 16) | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(index.0));
        }
        Inst::StoreStorage {
            binding,
            index,
            value,
        } => {
            h.mix_u64(0x08 | (u64::from(binding.0) << 16) | (u64::from(index.0) << 32));
            h.mix_u64(u64::from(value.0));
        }
        Inst::LoadUniform {
            dst,
            binding,
            field,
        } => {
            h.mix_u64(0x09 | (u64::from(binding.0) << 16) | (u64::from(field) << 32));
            h.mix_u64(u64::from(dst.0));
        }
        Inst::LoadShared { dst, shared, index } => {
            h.mix_u64(0x0a | (u64::from(shared.0) << 16) | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(index.0));
        }
        Inst::StoreShared {
            shared,
            index,
            value,
        } => {
            h.mix_u64(0x0b | (u64::from(shared.0) << 16) | (u64::from(index.0) << 32));
            h.mix_u64(u64::from(value.0));
        }
        Inst::StoreVar { var, value } => {
            h.mix_u64(0x0c | (u64::from(var.0) << 16) | (u64::from(value.0) << 32));
        }
        Inst::LoadVar { dst, var } => {
            h.mix_u64(0x0d | (u64::from(var.0) << 16) | (u64::from(dst.0) << 32));
        }
        Inst::Binary { dst, op, lhs, rhs } => {
            h.mix_u64(0x0e | (u64::from(op as u8) << 8) | (u64::from(dst.0) << 32));
            h.mix_u64((u64::from(lhs.0) << 32) | u64::from(rhs.0));
        }
        Inst::Unary { dst, op, src } => {
            h.mix_u64(0x0f | (u64::from(op as u8) << 8) | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(src.0));
        }
        Inst::Fma { dst, a, b, c } => {
            h.mix_u64(0x10 | (u64::from(dst.0) << 32));
            h.mix_u64((u64::from(a.0) << 32) | u64::from(b.0));
            h.mix_u64(u64::from(c.0));
        }
        Inst::Clamp { dst, x, lo, hi } => {
            h.mix_u64(0x11 | (u64::from(dst.0) << 32));
            h.mix_u64((u64::from(x.0) << 32) | u64::from(lo.0));
            h.mix_u64(u64::from(hi.0));
        }
        Inst::Select {
            dst,
            cond,
            on_true,
            on_false,
        } => {
            h.mix_u64(0x12 | (u64::from(dst.0) << 32));
            h.mix_u64((u64::from(cond.0) << 32) | u64::from(on_true.0));
            h.mix_u64(u64::from(on_false.0));
        }
        Inst::Compare { dst, op, lhs, rhs } => {
            h.mix_u64(0x13 | (u64::from(op as u8) << 8) | (u64::from(dst.0) << 32));
            h.mix_u64((u64::from(lhs.0) << 32) | u64::from(rhs.0));
        }
        Inst::Logical { dst, op, lhs, rhs } => {
            h.mix_u64(0x14 | (u64::from(op as u8) << 8) | (u64::from(dst.0) << 32));
            h.mix_u64((u64::from(lhs.0) << 32) | u64::from(rhs.0));
        }
        Inst::Cast { dst, src, to } => {
            h.mix_u64(0x15 | (u64::from(to as u8) << 8) | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(src.0));
        }
        Inst::Bitcast { dst, src, to } => {
            h.mix_u64(0x16 | (u64::from(to as u8) << 8) | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(src.0));
        }
        Inst::VecConstruct { dst, ty, elems } => {
            h.mix_u64(
                0x17 | (u64::from(ty.scalar() as u8) << 8)
                    | (u64::from(ty.lanes()) << 16)
                    | (u64::from(dst.0) << 32),
            );
            h.mix_u64((u64::from(elems[0].0) << 32) | u64::from(elems[1].0));
            h.mix_u64((u64::from(elems[2].0) << 32) | u64::from(elems[3].0));
        }
        Inst::VecExtract { dst, vec, lane } => {
            h.mix_u64(0x18 | (u64::from(lane) << 8) | (u64::from(dst.0) << 32));
            h.mix_u64(u64::from(vec.0));
        }
        Inst::WorkgroupBarrier => h.mix_u64(0x19),
        Inst::If { cond } => h.mix_u64(0x1a | (u64::from(cond.0) << 32)),
        Inst::Else => h.mix_u64(0x1b),
        Inst::EndIf => h.mix_u64(0x1c),
        Inst::ForRange {
            var,
            start,
            end,
            step,
        } => {
            h.mix_u64(0x1d | (u64::from(var.0) << 16) | (u64::from(start.0) << 32));
            h.mix_u64((u64::from(end.0) << 32) | u64::from(step.0));
        }
        Inst::EndFor => h.mix_u64(0x1e),
        Inst::Loop => h.mix_u64(0x1f),
        Inst::BreakIf { cond } => h.mix_u64(0x20 | (u64::from(cond.0) << 32)),
        Inst::EndLoop => h.mix_u64(0x21),
        Inst::Return => h.mix_u64(0x22),
    }
}
