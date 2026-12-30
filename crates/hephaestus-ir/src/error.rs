//! Error types for compute IR construction, validation, and target lowering.

use thiserror::Error;

/// Errors returned while validating or lowering a [`ComputeModule`](crate::ComputeModule).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum IrError {
    /// Entry-point name is empty or contains characters invalid in shader identifiers.
    #[error("invalid entry-point identifier '{name}': {reason}")]
    InvalidIdentifier {
        /// The offending identifier text.
        name: String,
        /// Explanation of why the identifier is rejected.
        reason: &'static str,
    },

    /// Workgroup size violates compute bounds (`x == 0`, overflow, or exceeds invocation limit).
    #[error("invalid workgroup size ({x}, {y}, {z}): {reason}")]
    InvalidWorkgroupSize {
        /// X dimension.
        x: u32,
        /// Y dimension.
        y: u32,
        /// Z dimension.
        z: u32,
        /// Failure reason.
        reason: &'static str,
    },

    /// Two resource bindings share the same `(group, binding)` descriptor slot.
    #[error("duplicate resource binding at group {group}, binding {binding}")]
    DuplicateBinding {
        /// Descriptor set / bind group index.
        group: u32,
        /// Binding slot within the group.
        binding: u32,
    },

    /// Referenced SSA value ID is out of bounds or not yet defined at `inst_index`.
    #[error("instruction {inst_index}: invalid or forward-referenced value id {value_id}")]
    InvalidValueRef {
        /// Instruction index in the flat module stream.
        inst_index: usize,
        /// Referenced value handle.
        value_id: u32,
    },

    /// Referenced resource binding, uniform field, local variable, or shared array is out of range.
    #[error("instruction {inst_index}: invalid {kind} handle {handle}")]
    InvalidResourceRef {
        /// Instruction index in the flat module stream.
        inst_index: usize,
        /// Resource kind (`"binding"`, `"uniform field"`, `"local variable"`, `"shared array"`).
        kind: &'static str,
        /// Out-of-bounds handle index.
        handle: u32,
    },

    /// Operand or result type mismatch at `inst_index`.
    #[error("instruction {inst_index}: type mismatch: {detail}")]
    TypeMismatch {
        /// Instruction index.
        inst_index: usize,
        /// Human-readable mismatch description.
        detail: String,
    },

    /// Attempted to store into a `ReadOnly` storage buffer or a uniform buffer.
    #[error("instruction {inst_index}: cannot write to non-writable binding {binding}")]
    WriteToReadOnlyBinding {
        /// Instruction index.
        inst_index: usize,
        /// Binding handle.
        binding: u16,
    },

    /// Structured control-flow markers (`If`/`Else`/`EndIf`, `ForRange`/`EndFor`) are unbalanced.
    #[error("instruction {inst_index}: unbalanced control flow: {detail}")]
    UnbalancedControlFlow {
        /// Instruction index.
        inst_index: usize,
        /// Description of the control-flow mismatch.
        detail: &'static str,
    },

    /// Requested operation or scalar type is unsupported by `target`.
    #[error("target '{target}' does not support {detail}")]
    UnsupportedByTarget {
        /// Target dialect name.
        target: &'static str,
        /// Unsupported construct description.
        detail: String,
    },

    /// Internal formatting or binary verification failure during code emission.
    #[error("target '{target}' emission failed: {detail}")]
    EmitFailed {
        /// Target dialect name.
        target: &'static str,
        /// Failure detail.
        detail: String,
    },
}

/// Convenience result alias for `hephaestus-ir`.
pub type Result<T> = core::result::Result<T, IrError>;
