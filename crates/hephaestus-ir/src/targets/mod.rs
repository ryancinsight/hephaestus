//! Zero-sized monomorphized target emitters (`IrTarget`) for SPIR-V 1.3,
//! WGSL, Metal MSL 2.3, DX12 HLSL SM 6.0, and NVIDIA PTX 7.8.

pub mod hlsl;
pub mod msl;
pub mod ptx;
pub mod spirv;
pub mod wgsl;

use std::sync::Arc;

use hephaestus_core::KernelDialect;

use crate::arena::EmitWorkspace;
use crate::cache::CompiledArtifact;
use crate::error::Result;
use crate::ir::{BuiltinId, ComputeModule, Inst};
use crate::scalar::{HlslTarget, MslTarget, PtxTarget, SpirvTarget, WgslIrTarget};

/// Zero-sized monomorphized compilation target for a [`ComputeModule`].
///
/// Emits directly into a caller-owned [`EmitWorkspace`] backed by
/// `mnemosyne-arena` and returns a zero-copy view (`&'a [u32]` for SPIR-V or
/// `&'a str` for text targets).
pub trait IrTarget: KernelDialect + Copy + Send + Sync + 'static {
    /// Unique compact discriminator folded into [`crate::CompiledKernelKey`].
    const TARGET_ID: u8;

    /// Zero-copy borrowed view into [`EmitWorkspace`].
    type Output<'a>;

    /// Emit `module` into `ws` and return a zero-copy borrowed view.
    ///
    /// # Errors
    /// Returns [`crate::IrError`] if `module` uses constructs unsupported by this target.
    fn emit<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<Self::Output<'a>>;

    /// Emit `module` into `ws` and snapshot it into an immutable [`CompiledArtifact`]
    /// suitable for sharing across threads in [`crate::CompiledKernelCache`].
    ///
    /// # Errors
    /// Returns [`crate::IrError`] if emission fails.
    fn emit_artifact(module: &ComputeModule, ws: &mut EmitWorkspace) -> Result<CompiledArtifact>;
}

impl IrTarget for SpirvTarget {
    const TARGET_ID: u8 = 1;
    type Output<'a> = &'a [u32];

    fn emit<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<Self::Output<'a>> {
        spirv::emit_spirv(module, ws)
    }

    fn emit_artifact(module: &ComputeModule, ws: &mut EmitWorkspace) -> Result<CompiledArtifact> {
        let words = Self::emit(module, ws)?;
        Ok(CompiledArtifact::Spirv(Arc::from(words)))
    }
}

impl IrTarget for WgslIrTarget {
    const TARGET_ID: u8 = 2;
    type Output<'a> = &'a str;

    fn emit<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<Self::Output<'a>> {
        wgsl::emit_wgsl(module, ws)
    }

    fn emit_artifact(module: &ComputeModule, ws: &mut EmitWorkspace) -> Result<CompiledArtifact> {
        let src = Self::emit(module, ws)?;
        Ok(CompiledArtifact::Text(Arc::from(src)))
    }
}

impl IrTarget for MslTarget {
    const TARGET_ID: u8 = 3;
    type Output<'a> = &'a str;

    fn emit<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<Self::Output<'a>> {
        msl::emit_msl(module, ws)
    }

    fn emit_artifact(module: &ComputeModule, ws: &mut EmitWorkspace) -> Result<CompiledArtifact> {
        let src = Self::emit(module, ws)?;
        Ok(CompiledArtifact::Text(Arc::from(src)))
    }
}

impl IrTarget for HlslTarget {
    const TARGET_ID: u8 = 4;
    type Output<'a> = &'a str;

    fn emit<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<Self::Output<'a>> {
        hlsl::emit_hlsl(module, ws)
    }

    fn emit_artifact(module: &ComputeModule, ws: &mut EmitWorkspace) -> Result<CompiledArtifact> {
        let src = Self::emit(module, ws)?;
        Ok(CompiledArtifact::Text(Arc::from(src)))
    }
}

impl IrTarget for PtxTarget {
    const TARGET_ID: u8 = 5;
    type Output<'a> = &'a str;

    fn emit<'a>(module: &ComputeModule, ws: &'a mut EmitWorkspace) -> Result<Self::Output<'a>> {
        ptx::emit_ptx(module, ws)
    }

    fn emit_artifact(module: &ComputeModule, ws: &mut EmitWorkspace) -> Result<CompiledArtifact> {
        let src = Self::emit(module, ws)?;
        Ok(CompiledArtifact::Text(Arc::from(src)))
    }
}

/// Summary report produced by [`compile_all_targets`] when lowering one
/// [`ComputeModule`] across all five portable/native targets using a single
/// reusable [`EmitWorkspace`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultiTargetReport {
    /// Emitted SPIR-V 1.3 word count.
    pub spirv_words: usize,
    /// Emitted WGSL byte length.
    pub wgsl_bytes: usize,
    /// Emitted Metal MSL 2.3 byte length.
    pub msl_bytes: usize,
    /// Emitted DX12 HLSL SM 6.0 byte length.
    pub hlsl_bytes: usize,
    /// Emitted NVIDIA PTX 7.8 byte length.
    pub ptx_bytes: usize,
}

/// Lower `module` directly to SPIR-V 1.3, WGSL, MSL 2.3, HLSL SM 6.0, and PTX 7.8
/// reusing `ws` without any `naga` dependency.
///
/// # Errors
/// Returns the first [`crate::IrError`] reported by any target emitter.
pub fn compile_all_targets(
    module: &ComputeModule,
    ws: &mut EmitWorkspace,
) -> Result<MultiTargetReport> {
    let spirv_words = SpirvTarget::emit(module, ws)?.len();
    let wgsl_bytes = WgslIrTarget::emit(module, ws)?.len();
    let msl_bytes = MslTarget::emit(module, ws)?.len();
    let hlsl_bytes = HlslTarget::emit(module, ws)?.len();
    let ptx_bytes = PtxTarget::emit(module, ws)?.len();
    Ok(MultiTargetReport {
        spirv_words,
        wgsl_bytes,
        msl_bytes,
        hlsl_bytes,
        ptx_bytes,
    })
}

/// Bitmask of builtin coordinate groups actually referenced by a [`ComputeModule`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UsedBuiltins {
    pub global_id: bool,
    pub local_id: bool,
    pub workgroup_id: bool,
    pub num_workgroups: bool,
    pub local_index: bool,
}

impl UsedBuiltins {
    pub(crate) fn scan(module: &ComputeModule) -> Self {
        let mut used = Self::default();
        for inst in module.instructions() {
            if let Inst::Builtin { builtin, .. } = *inst {
                match builtin {
                    BuiltinId::GlobalIdX | BuiltinId::GlobalIdY | BuiltinId::GlobalIdZ => {
                        used.global_id = true;
                    }
                    BuiltinId::LocalIdX | BuiltinId::LocalIdY | BuiltinId::LocalIdZ => {
                        used.local_id = true;
                    }
                    BuiltinId::WorkgroupIdX | BuiltinId::WorkgroupIdY | BuiltinId::WorkgroupIdZ => {
                        used.workgroup_id = true;
                    }
                    BuiltinId::NumWorkgroupsX
                    | BuiltinId::NumWorkgroupsY
                    | BuiltinId::NumWorkgroupsZ => {
                        used.num_workgroups = true;
                    }
                    BuiltinId::LocalIndex => {
                        used.local_index = true;
                    }
                }
            }
        }
        used
    }
}
