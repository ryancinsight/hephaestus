//! SPIR-V structural validation with reusable SSA definition storage.
use super::{
    EXEC_MODEL_GL_COMPUTE, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_BITWISE_XOR, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CAPABILITY, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONSTANT_FALSE, OP_CONSTANT_NULL, OP_CONSTANT_TRUE,
    OP_CONVERT_F_TO_S, OP_CONVERT_F_TO_U, OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F, OP_DECORATE,
    OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_F_ADD, OP_F_CONVERT,
    OP_F_DIV, OP_F_MUL, OP_F_NEGATE, OP_F_ORD_EQUAL, OP_F_ORD_GREATER_THAN,
    OP_F_ORD_GREATER_THAN_EQUAL, OP_F_ORD_LESS_THAN, OP_F_ORD_LESS_THAN_EQUAL, OP_F_REM, OP_F_SUB,
    OP_F_UNORD_NOT_EQUAL, OP_FUNCTION, OP_FUNCTION_END, OP_I_ADD, OP_I_EQUAL, OP_I_MUL,
    OP_I_NOT_EQUAL, OP_I_SUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_EQUAL, OP_LOGICAL_NOT,
    OP_LOGICAL_NOT_EQUAL, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_MEMBER_DECORATE, OP_MEMBER_NAME,
    OP_MEMORY_MODEL, OP_NAME, OP_NOT, OP_RETURN, OP_S_DIV, OP_S_GREATER_THAN,
    OP_S_GREATER_THAN_EQUAL, OP_S_LESS_THAN, OP_S_LESS_THAN_EQUAL, OP_S_NEGATE, OP_S_REM,
    OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_ARITHMETIC,
    OP_SHIFT_RIGHT_LOGICAL, OP_TYPE_ARRAY, OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION,
    OP_TYPE_INT, OP_TYPE_POINTER, OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_TYPE_VECTOR,
    OP_TYPE_VOID, OP_U_DIV, OP_U_GREATER_THAN, OP_U_GREATER_THAN_EQUAL, OP_U_LESS_THAN,
    OP_U_LESS_THAN_EQUAL, OP_U_MOD, OP_VARIABLE, SPIRV_MAGIC, SPIRV_VERSION_1_3,
};
use crate::arena::spirv::Definitions;
use crate::error::{IrError, Result};
/// Self-contained structural verifier for binary SPIR-V 1.3 streams emitted by
/// [`super::emit_spirv`].
///
/// Accepts the portable ID bound range `2..=0x003f_ffff`.
/// Verifies header magic/version/bound/schema, instruction word-count framing,
/// SPIR-V §2.4 logical section monotonicity, unique SSA result IDs within
/// `1..bound`, `OpEntryPoint GLCompute`, and balanced `OpFunction`/`OpFunctionEnd`
/// with properly terminated basic blocks.
///
/// # Errors
/// Returns [`IrError::EmitFailed`] if any structural invariant is violated.
pub fn verify_spirv_binary(words: &[u32]) -> Result<()> {
    let mut defined_ids = Definitions::new();
    verify_spirv_binary_with_scratch(words, &mut defined_ids)
}

pub(super) fn verify_spirv_binary_with_scratch(
    words: &[u32],
    defined_ids: &mut Definitions,
) -> Result<()> {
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
    if words[4] != 0 || !Definitions::accepts(bound) {
        return Err(IrError::EmitFailed {
            target: "spirv-1.3",
            detail: format!(
                "invalid SPIR-V bound ({bound}) or non-zero schema ({})",
                words[4]
            ),
        });
    }

    let mut inline = [0; 8];
    let mut defined_ids = defined_ids.start(bound, &mut inline);
    let mut pos = 5usize;
    let mut section = 0u8;
    let mut seen_entry_point = false;
    let mut seen_memory_model = false;
    let mut in_function = false;
    let mut in_block = false;
    let mut pending_merge: Option<u16> = None;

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
            if !defined_ids.insert(id) {
                return Err(IrError::EmitFailed {
                    target: "spirv-1.3",
                    detail: format!("duplicate SSA definition of %{id}"),
                });
            }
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

#[cfg(test)]
mod tests {
    use super::{Definitions, verify_spirv_binary_with_scratch};
    use crate::{EmitWorkspace, IrTarget, SpirvTarget, build_saxpy_f32_kernel};

    #[test]
    fn failed_verification_never_contaminates_retained_bits() {
        let _trace = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_test_writer()
                .without_time()
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
                .finish(),
        );
        let (mut words, mut scratch) = tracing::info_span!("arrange").in_scope(|| {
            let kernel = build_saxpy_f32_kernel(64).expect("kernel");
            let words = SpirvTarget::emit(&kernel, &mut EmitWorkspace::new())
                .expect("valid stream")
                .to_vec();
            (words, Definitions::new())
        });
        let small = words[3];
        words[3] = 1025;
        let last = words.pop().expect("OpFunctionEnd");
        tracing::info_span!("act").in_scope(|| {
            assert!(verify_spirv_binary_with_scratch(&words, &mut scratch).is_err());
            words.push(last);
        });
        tracing::info_span!("assert").in_scope(|| {
            for bound in [1025, small, 513, 1025] {
                words[3] = bound;
                verify_spirv_binary_with_scratch(&words, &mut scratch)
                    .expect("clean definition set");
            }
        });
    }
}
