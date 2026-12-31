//! `mnemosyne-arena`-backed 64-byte aligned symbol table and reusable emission
//! scratch workspace for zero-copy shader code generation.

use core::fmt;

use crate::scalar::IrType;
use mnemosyne_arena::AlignedVec;

/// Compact 8-byte reference into an [`IrStringTable`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StrRef {
    offset: u32,
    len: u32,
}

impl StrRef {
    /// Byte length of the referenced UTF-8 string slice.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Whether the referenced string slice is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Contiguous 64-byte-aligned UTF-8 string arena backed by [`mnemosyne_arena::AlignedVec`].
///
/// Stores all shader identifiers (entry point, buffer bindings, uniform fields,
/// shared arrays) inside one flat allocation so IR construction performs zero
/// per-identifier `String` heap allocations.
pub struct IrStringTable {
    bytes: AlignedVec<u8>,
}

impl Default for IrStringTable {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for IrStringTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrStringTable")
            .field("len_bytes", &self.bytes.len())
            .field("cap_bytes", &self.bytes.capacity())
            .finish()
    }
}

impl Clone for IrStringTable {
    fn clone(&self) -> Self {
        Self {
            bytes: AlignedVec::from_slice(self.bytes.as_slice()),
        }
    }
}

impl IrStringTable {
    /// Create an empty string table without allocating until the first interned symbol.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: AlignedVec::dangling(),
        }
    }

    /// Preallocate a 64-byte aligned symbol buffer of `byte_capacity` bytes.
    #[inline]
    #[must_use]
    pub fn with_capacity(byte_capacity: usize) -> Self {
        Self {
            bytes: AlignedVec::with_capacity(byte_capacity),
        }
    }

    /// Intern `text` into the contiguous arena and return its zero-copy [`StrRef`].
    ///
    /// # Panics
    /// Panics if total interned symbol bytes exceed `u32::MAX`.
    #[inline]
    pub fn push(&mut self, text: &str) -> StrRef {
        let offset = u32::try_from(self.bytes.len()).expect("IrStringTable offset exceeds u32");
        let len = u32::try_from(text.len()).expect("IrStringTable string exceeds u32");
        self.bytes.extend_from_slice(text.as_bytes());
        StrRef { offset, len }
    }

    /// Borrow an interned string slice with zero allocation and zero copying.
    #[inline]
    #[must_use]
    pub fn get(&self, r: StrRef) -> &str {
        let start = r.offset as usize;
        let end = start + (r.len as usize);
        let slice = &self.bytes.as_slice()[start..end];
        core::str::from_utf8(slice).unwrap_or("")
    }

    /// Raw UTF-8 backing bytes for streaming content hashing.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.bytes.as_slice()
    }

    /// Current retained allocation capacity in bytes.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.bytes.capacity()
    }

    /// Reset length to zero while retaining the 64-byte-aligned backing storage.
    #[inline]
    pub fn clear(&mut self) {
        self.bytes.clear();
    }
}

/// Zero-copy [`core::fmt::Write`] adapter writing directly into a 64-byte aligned
/// [`mnemosyne_arena::AlignedVec<u8>`].
pub struct AlignedTextWriter<'a> {
    buf: &'a mut AlignedVec<u8>,
}

impl<'a> AlignedTextWriter<'a> {
    /// Wrap an `AlignedVec<u8>` as a `fmt::Write` sink.
    #[inline]
    pub fn new(buf: &'a mut AlignedVec<u8>) -> Self {
        Self { buf }
    }

    /// Append a `&str` slice directly into the aligned buffer.
    #[inline]
    pub fn push_str(&mut self, s: &str) {
        self.buf.extend_from_slice(s.as_bytes());
    }
}

impl fmt::Write for AlignedTextWriter<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

/// Reusable 64-byte-aligned emission scratch workspace backed by `mnemosyne-arena`.
///
/// Reusing a single `EmitWorkspace` across kernels and targets keeps all SPIR-V
/// section buffers and text output buffers hot in L1/L2 cache with zero heap
/// reallocations after warmup.
pub struct EmitWorkspace {
    /// Final SPIR-V 1.3 binary words (64-byte aligned).
    pub(crate) spv_out: AlignedVec<u32>,
    /// Reusable SPIR-V staging buffers: `[capabilities/ext, annotations, types/globals, func_body]`.
    pub(crate) spv_sections: [AlignedVec<u32>; 4],
    /// Reusable SPIR-V debug-name staging buffer (`OpName` / `OpMemberName`).
    pub(crate) spv_debug: AlignedVec<u32>,
    /// Final UTF-8 text output buffer for WGSL / MSL / HLSL / PTX (64-byte aligned).
    pub(crate) text_out: AlignedVec<u8>,
    /// Secondary text staging buffer (e.g. PTX register declarations vs instruction body).
    pub(crate) text_aux: AlignedVec<u8>,
    /// Reusable SPIR-V emitter dedup and mapping scratch tables.
    pub(crate) spv_vec_tys: Vec<(IrType, u32)>,
    pub(crate) spv_ptr_tys: Vec<(u32, u32, u32)>,
    pub(crate) spv_const_u32s: Vec<(u32, u32)>,
    pub(crate) spv_const_i32s: Vec<(i32, u32)>,
    pub(crate) spv_const_f32s: Vec<(u32, u32)>,
    pub(crate) spv_const_f64s: Vec<(u64, u32)>,
    pub(crate) spv_const_nulls: Vec<(u32, u32)>,
    pub(crate) spv_binding_vars: Vec<(u32, u32)>,
    pub(crate) spv_shared_vars: Vec<(u32, u32)>,
    pub(crate) spv_local_vars: Vec<(u32, u32)>,
    pub(crate) spv_val_ids: Vec<u32>,
    pub(crate) spv_field_ty_ids: Vec<u32>,
    pub(crate) spv_defined_ids: Vec<bool>,
}

impl Default for EmitWorkspace {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for EmitWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmitWorkspace")
            .field("spv_cap_words", &self.spv_out.capacity())
            .field("text_cap_bytes", &self.text_out.capacity())
            .finish_non_exhaustive()
    }
}

impl EmitWorkspace {
    /// Create an empty workspace with zero upfront heap allocation.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            spv_out: AlignedVec::dangling(),
            spv_sections: [
                AlignedVec::dangling(),
                AlignedVec::dangling(),
                AlignedVec::dangling(),
                AlignedVec::dangling(),
            ],
            spv_debug: AlignedVec::dangling(),
            text_out: AlignedVec::dangling(),
            text_aux: AlignedVec::dangling(),
            spv_vec_tys: Vec::new(),
            spv_ptr_tys: Vec::new(),
            spv_const_u32s: Vec::new(),
            spv_const_i32s: Vec::new(),
            spv_const_f32s: Vec::new(),
            spv_const_f64s: Vec::new(),
            spv_const_nulls: Vec::new(),
            spv_binding_vars: Vec::new(),
            spv_shared_vars: Vec::new(),
            spv_local_vars: Vec::new(),
            spv_val_ids: Vec::new(),
            spv_field_ty_ids: Vec::new(),
            spv_defined_ids: Vec::new(),
        }
    }

    /// Create a workspace prewarmed to avoid growth during initial compilations.
    #[must_use]
    pub fn with_capacity(spv_words: usize, text_bytes: usize) -> Self {
        Self {
            spv_out: AlignedVec::with_capacity(spv_words),
            spv_sections: [
                AlignedVec::with_capacity(spv_words / 8),
                AlignedVec::with_capacity(spv_words / 4),
                AlignedVec::with_capacity(spv_words / 2),
                AlignedVec::with_capacity(spv_words),
            ],
            spv_debug: AlignedVec::with_capacity(spv_words / 4),
            text_out: AlignedVec::with_capacity(text_bytes),
            text_aux: AlignedVec::with_capacity(text_bytes / 2),
            spv_vec_tys: Vec::with_capacity(8),
            spv_ptr_tys: Vec::with_capacity(16),
            spv_const_u32s: Vec::with_capacity(16),
            spv_const_i32s: Vec::with_capacity(8),
            spv_const_f32s: Vec::with_capacity(16),
            spv_const_f64s: Vec::with_capacity(4),
            spv_const_nulls: Vec::with_capacity(8),
            spv_binding_vars: Vec::with_capacity(8),
            spv_shared_vars: Vec::with_capacity(4),
            spv_local_vars: Vec::with_capacity(8),
            spv_val_ids: Vec::with_capacity(64),
            spv_field_ty_ids: Vec::with_capacity(16),
            spv_defined_ids: Vec::with_capacity(128),
        }
    }

    /// Clear all text scratch buffers while preserving retained 64-byte-aligned capacities.
    #[inline]
    pub fn clear_text(&mut self) {
        self.text_out.clear();
        self.text_aux.clear();
    }

    /// Clear all SPIR-V word scratch buffers while preserving retained capacities.
    #[inline]
    pub fn clear_spirv(&mut self) {
        self.spv_out.clear();
        for s in &mut self.spv_sections {
            s.clear();
        }
        self.spv_debug.clear();
        self.spv_vec_tys.clear();
        self.spv_ptr_tys.clear();
        self.spv_const_u32s.clear();
        self.spv_const_i32s.clear();
        self.spv_const_f32s.clear();
        self.spv_const_f64s.clear();
        self.spv_const_nulls.clear();
        self.spv_binding_vars.clear();
        self.spv_shared_vars.clear();
        self.spv_local_vars.clear();
        self.spv_val_ids.clear();
        self.spv_field_ty_ids.clear();
        self.spv_defined_ids.clear();
    }

    /// Borrow the last emitted UTF-8 text artifact without copying.
    #[inline]
    #[must_use]
    pub fn text_str(&self) -> &str {
        core::str::from_utf8(self.text_out.as_slice()).unwrap_or("")
    }

    /// Borrow the last emitted SPIR-V word stream without copying.
    #[inline]
    #[must_use]
    pub fn spirv_words(&self) -> &[u32] {
        self.spv_out.as_slice()
    }

    /// Current retained SPIR-V output buffer capacity in 32-bit words.
    #[inline]
    #[must_use]
    pub fn spirv_capacity_words(&self) -> usize {
        self.spv_out.capacity()
    }

    /// Current retained UTF-8 text output buffer capacity in bytes.
    #[inline]
    #[must_use]
    pub fn text_capacity_bytes(&self) -> usize {
        self.text_out.capacity()
    }
}
