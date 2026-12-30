//! Non-SIMT compiled graph/tensor program seam for TPUs, NPUs, and AI ASICs.
//!
//! Unlike [`KernelDevice`](crate::KernelDevice) (which dispatches SIMT shaders
//! in WGSL/CUDA C++/HIP C++), graph-compiled accelerators such as Google TPUs
//! (PJRT / StableHLO), Intel/AMD/Qualcomm NPUs (ONNX IR / MLIR-AIE), and Apple
//! Neural Engine (CoreML MIL) ingest whole tensor subgraphs ahead of time.
//!
//! Like [`KernelDialect`](crate::KernelDialect), [`GraphDialect`](crate::GraphDialect) is **open**
//! so external backend crates can introduce new IR dialects without modifying
//! `hephaestus-core`.

use std::borrow::Cow;

use crate::domain::accelerator_profile::{PrecisionSet, WorkloadKind};
use crate::domain::device::ComputeDevice;
use crate::domain::error::{HephaestusError, Result};
use crate::domain::interface::Access;

/// An ahead-of-time graph/IR dialect accepted by a [`GraphDevice`].
pub trait GraphDialect: Copy + Clone + core::fmt::Debug + Default + Send + Sync + 'static {
    /// Human-readable dialect name for diagnostics.
    const NAME: &'static str;

    /// Whether programs in this dialect require static tensor shapes at compile time.
    const REQUIRES_STATIC_SHAPES: bool;
}

/// StableHLO graph dialect (Google Cloud TPU / PJRT / XLA).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StableHlo;

/// ONNX IR graph dialect (OpenVINO, DirectML, Qualcomm QNN, NPU runtimes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct OnnxIr;

/// CoreML MIL graph dialect (Apple Neural Engine).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CoreMlMil;

/// MLIR-AIE graph dialect (AMD XDNA / Ryzen AI NPUs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MlirAie;

impl GraphDialect for StableHlo {
    const NAME: &'static str = "stablehlo";
    const REQUIRES_STATIC_SHAPES: bool = true;
}

impl GraphDialect for OnnxIr {
    const NAME: &'static str = "onnx-ir";
    const REQUIRES_STATIC_SHAPES: bool = false;
}

impl GraphDialect for CoreMlMil {
    const NAME: &'static str = "coreml-mil";
    const REQUIRES_STATIC_SHAPES: bool = true;
}

impl GraphDialect for MlirAie {
    const NAME: &'static str = "mlir-aie";
    const REQUIRES_STATIC_SHAPES: bool = true;
}

/// Static declaration of one tensor input or output port in a [`GraphInterface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorPortDecl {
    /// Port name matching the compiled artifact signature.
    pub name: &'static str,
    /// Access direction (`ReadOnly` for inputs, `ReadWrite` for outputs).
    pub access: Access,
    /// Precision(s) accepted on this tensor port.
    pub precision: PrecisionSet,
    /// Tensor rank (number of dimensions).
    pub rank: usize,
}

/// Dialect-free signature for a compiled graph program.
pub trait GraphInterface {
    /// Human-readable label for diagnostics and pipeline caches.
    const LABEL: &'static str;

    /// Declared input tensor ports in binding order.
    const INPUTS: &'static [TensorPortDecl];

    /// Declared output tensor ports in binding order.
    const OUTPUTS: &'static [TensorPortDecl];

    /// High-level workload category for Moirai dispatch routing.
    const WORKLOAD: WorkloadKind;
}

/// Graph artifact bound to a specific [`GraphDialect`].
pub trait GraphProgram<L: GraphDialect>: GraphInterface {
    /// Return the serialized IR/bytecode artifact for compilation.
    fn artifact(&self) -> Cow<'_, [u8]>;
}

/// Device seam for ahead-of-time compiled graph accelerators (TPUs, NPUs, ASICs).
pub trait GraphDevice: ComputeDevice {
    /// Graph IR dialect compiled by this device.
    type Dialect: GraphDialect;

    /// Cached compiled executable handle.
    type Compiled<P: GraphProgram<Self::Dialect>>: Clone;

    /// Type-erased device tensor binding handle.
    type BindingHandle<'a>: Copy
    where
        Self: 'a;

    /// Compile `program` into a cached executable handle.
    ///
    /// # Errors
    ///
    /// Returns a typed error when the backend rejects the artifact or cannot
    /// compile for the attached device.
    fn compile_graph<P: GraphProgram<Self::Dialect>>(
        &self,
        program: &P,
    ) -> Result<Self::Compiled<P>>;

    /// Execute a compiled graph with validated input and output bindings.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::LengthMismatch`] when binding counts do not
    /// match [`GraphInterface`], or the backend's typed dispatch failure.
    fn execute_graph<P: GraphProgram<Self::Dialect>>(
        &self,
        compiled: &Self::Compiled<P>,
        inputs: &[Self::BindingHandle<'_>],
        outputs: &[Self::BindingHandle<'_>],
    ) -> Result<()>;
}

/// Validate input and output binding arity against `P`'s [`GraphInterface`].
///
/// # Errors
///
/// Returns [`HephaestusError::LengthMismatch`] when either input or output count
/// differs from the declared port list.
pub fn validate_graph_arity<P: GraphInterface>(
    inputs_len: usize,
    outputs_len: usize,
) -> Result<()> {
    if inputs_len != P::INPUTS.len() {
        return Err(HephaestusError::LengthMismatch {
            host_len: inputs_len,
            device_len: P::INPUTS.len(),
        });
    }
    if outputs_len != P::OUTPUTS.len() {
        return Err(HephaestusError::LengthMismatch {
            host_len: outputs_len,
            device_len: P::OUTPUTS.len(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::buffer::DeviceBuffer;
    use eunomia::Pod;

    #[derive(Clone, Debug)]
    struct DummyBuffer {
        len: usize,
    }

    impl<T: Pod> DeviceBuffer<T> for DummyBuffer {
        fn len(&self) -> usize {
            self.len
        }

        fn tier(&self) -> themis::MemoryTier {
            themis::MemoryTier::Hbm
        }
    }

    #[derive(Default)]
    struct DummyGraphDevice;

    impl ComputeDevice for DummyGraphDevice {
        type Buffer<T: Pod> = DummyBuffer;

        fn backend_name(&self) -> &'static str {
            "dummy-pjrt"
        }

        fn alloc_zeroed_with_hint<T: Pod>(
            &self,
            len: usize,
            _hint: themis::PlacementHint,
        ) -> Result<Self::Buffer<T>> {
            Ok(DummyBuffer { len })
        }

        fn alloc_uninitialized_with_hint<T: Pod>(
            &self,
            len: usize,
            _hint: themis::PlacementHint,
        ) -> Result<Self::Buffer<T>> {
            Ok(DummyBuffer { len })
        }

        fn upload_with_hint<T: Pod>(
            &self,
            host: &[T],
            _hint: themis::PlacementHint,
        ) -> Result<Self::Buffer<T>> {
            Ok(DummyBuffer { len: host.len() })
        }

        fn download<T: Pod>(&self, _buffer: &Self::Buffer<T>, _out: &mut [T]) -> Result<()> {
            Ok(())
        }

        fn write_buffer<T: Pod>(&self, _buffer: &Self::Buffer<T>, _host: &[T]) -> Result<()> {
            Ok(())
        }

        fn write_sub_buffer<T: Pod>(
            &self,
            _buffer: &Self::Buffer<T>,
            _offset: usize,
            _host: &[T],
        ) -> Result<()> {
            Ok(())
        }

        fn copy_buffer<T: Pod>(
            &self,
            _src: &Self::Buffer<T>,
            _dst: &Self::Buffer<T>,
        ) -> Result<()> {
            Ok(())
        }

        fn topology(&self) -> Option<&themis::GpuTopology> {
            None
        }

        fn synchronize(&self) -> Result<()> {
            Ok(())
        }
    }

    struct DummyMatmulGraph;

    impl GraphInterface for DummyMatmulGraph {
        const LABEL: &'static str = "dummy-matmul";
        const INPUTS: &'static [TensorPortDecl] = &[
            TensorPortDecl {
                name: "lhs",
                access: Access::ReadOnly,
                precision: PrecisionSet::BF16,
                rank: 2,
            },
            TensorPortDecl {
                name: "rhs",
                access: Access::ReadOnly,
                precision: PrecisionSet::BF16,
                rank: 2,
            },
        ];
        const OUTPUTS: &'static [TensorPortDecl] = &[TensorPortDecl {
            name: "out",
            access: Access::ReadWrite,
            precision: PrecisionSet::BF16,
            rank: 2,
        }];
        const WORKLOAD: WorkloadKind = WorkloadKind::TensorContraction;
    }

    impl GraphProgram<StableHlo> for DummyMatmulGraph {
        fn artifact(&self) -> Cow<'_, [u8]> {
            Cow::Borrowed(b"module {}")
        }
    }

    struct MockCompiled<P> {
        bytes: usize,
        _program: core::marker::PhantomData<fn() -> P>,
    }

    impl<P> Clone for MockCompiled<P> {
        fn clone(&self) -> Self {
            Self {
                bytes: self.bytes,
                _program: core::marker::PhantomData,
            }
        }
    }

    impl GraphDevice for DummyGraphDevice {
        type Dialect = StableHlo;
        type Compiled<P: GraphProgram<Self::Dialect>> = MockCompiled<P>;
        type BindingHandle<'a> = usize;

        fn compile_graph<P: GraphProgram<Self::Dialect>>(
            &self,
            program: &P,
        ) -> Result<Self::Compiled<P>> {
            Ok(MockCompiled {
                bytes: program.artifact().len(),
                _program: core::marker::PhantomData,
            })
        }

        fn execute_graph<P: GraphProgram<Self::Dialect>>(
            &self,
            compiled: &Self::Compiled<P>,
            inputs: &[Self::BindingHandle<'_>],
            outputs: &[Self::BindingHandle<'_>],
        ) -> Result<()> {
            validate_graph_arity::<P>(inputs.len(), outputs.len())?;
            let _ = compiled.bytes;
            Ok(())
        }
    }

    #[test]
    fn dialect_metadata_and_graph_round_trip() {
        const {
            assert!(StableHlo::REQUIRES_STATIC_SHAPES);
            assert!(!OnnxIr::REQUIRES_STATIC_SHAPES);
        }
        assert_eq!(StableHlo::NAME, "stablehlo");
        assert_eq!(OnnxIr::NAME, "onnx-ir");
        assert_eq!(CoreMlMil::NAME, "coreml-mil");
        assert_eq!(MlirAie::NAME, "mlir-aie");

        let device = DummyGraphDevice;
        let compiled = device
            .compile_graph(&DummyMatmulGraph)
            .expect("compile graph");
        assert_eq!(compiled.bytes, 9);

        let a: DummyBuffer = device.upload(&[1.0_f32, 2.0]).expect("upload a");
        let b: DummyBuffer = device.upload(&[3.0_f32, 4.0]).expect("upload b");
        let out: DummyBuffer = device.alloc_zeroed::<f32>(2).expect("alloc out");

        device
            .execute_graph(
                &compiled,
                &[
                    <DummyBuffer as DeviceBuffer<f32>>::len(&a),
                    <DummyBuffer as DeviceBuffer<f32>>::len(&b),
                ],
                &[<DummyBuffer as DeviceBuffer<f32>>::len(&out)],
            )
            .expect("valid arity");
        assert!(matches!(
            device.execute_graph(
                &compiled,
                &[<DummyBuffer as DeviceBuffer<f32>>::len(&a)],
                &[<DummyBuffer as DeviceBuffer<f32>>::len(&out)],
            ),
            Err(HephaestusError::LengthMismatch {
                host_len: 1,
                device_len: 2
            })
        ));
    }
}
