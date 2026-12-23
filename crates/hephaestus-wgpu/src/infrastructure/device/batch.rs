//! Thread-safe deferred command-encoder batching for [`WgpuDevice`].
//!
//! While one or more [`BatchGuard`] scopes are active on a device (or any
//! clone sharing its queue), compute passes routed through
//! `WgpuDevice::submit_or_batch` accumulate into a single
//! `wgpu::CommandEncoder` and submit together when the outermost guard ends,
//! when the batch hits `BATCH_AUTO_FLUSH_OPS`, or whenever a host-visible
//! barrier (`download`, `write_buffer`, `synchronize`, raw status reset, or
//! `WgpuCommandStream::submit_indexed`) calls [`WgpuDevice::flush_batch`].
//!
//! Pooled uniform buffers bound by recorded passes are retained inside the
//! batch and dropped strictly *after* `queue.submit()` returns, preventing
//! later ops in the same batch from recycling and overwriting uniform bytes
//! before the encoder is submitted. The batch mutex is never held across
//! `queue.submit()`.

use super::WgpuDevice;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::pool::PooledBuffer;
use eunomia::Pod;
use hephaestus_core::{HephaestusError, Result};
use std::sync::{Arc, Mutex};

/// Pooled uniform buffer kept alive until strictly after `queue.submit()`
/// returns.
#[derive(Debug)]
#[expect(
    dead_code,
    reason = "inner pooled buffers are retained solely for Drop ordering after queue.submit()"
)]
pub(crate) enum RetainedUniform {
    Owned(PooledBuffer),
    Shared(Arc<PooledBuffer>),
}

/// Maximum recorded ops before an open batch automatically flushes.
pub(super) const BATCH_AUTO_FLUSH_OPS: usize = 2048;

#[derive(Debug, Default)]
pub(super) struct BatchInner {
    depth: usize,
    // Declared before `encoder` so Drop always ends the active compute pass
    // before the owning command encoder is dropped.
    compute_pass: Option<wgpu::ComputePass<'static>>,
    encoder: Option<wgpu::CommandEncoder>,
    op_count: usize,
    uniforms: Vec<RetainedUniform>,
}

/// Shared deferred command-encoder batching state for a [`WgpuDevice`].
#[derive(Debug, Default)]
pub(super) struct BatchState {
    pub(super) inner: Mutex<BatchInner>,
}

/// Scoped guard keeping a deferred command-encoder batch open on a [`WgpuDevice`].
///
/// Nesting is supported: only closing the outermost guard flushes the
/// accumulated command encoder. Call [`Self::finish`] to observe any flush
/// error; dropping the guard also ends the batch scope and flushes if it was
/// outermost.
#[must_use = "batch guard closes the batch scope when dropped"]
pub struct BatchGuard<'a> {
    device: &'a WgpuDevice,
    closed: bool,
}

impl BatchGuard<'_> {
    /// End this batch scope, flushing the accumulated encoder if this was the
    /// outermost active guard.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by the flush.
    pub fn finish(mut self) -> Result<()> {
        self.closed = true;
        self.device.end_batch()
    }
}

impl Drop for BatchGuard<'_> {
    fn drop(&mut self) {
        if !self.closed {
            let _result = self.device.end_batch();
        }
    }
}

impl WgpuDevice {
    /// Open a deferred command-encoder batching scope on this device.
    ///
    /// Dispatches routed through internal batching while the guard is alive
    /// share a single `wgpu::CommandEncoder` and submit together when the
    /// outermost guard ends (or on auto-flush / explicit flush / readback /
    /// host write barriers).
    #[inline]
    pub fn begin_batch(&self) -> BatchGuard<'_> {
        let mut state = self
            .batch_state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.depth = state.depth.saturating_add(1);
        BatchGuard {
            device: self,
            closed: false,
        }
    }

    /// Flush any pending deferred command-encoder batch without closing active
    /// [`BatchGuard`] scopes.
    ///
    /// Safe and cheap when no batch is open or no commands are buffered.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported when flushing
    /// the accumulated encoder.
    pub fn flush_batch(&self) -> Result<()> {
        let (encoder, uniforms) = {
            let mut state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.encoder.is_none() {
                return Ok(());
            }
            drop(state.compute_pass.take());
            let encoder = state.encoder.take();
            let uniforms = std::mem::take(&mut state.uniforms);
            state.op_count = 0;
            (encoder, uniforms)
        };
        if let Some(encoder) = encoder {
            self.submit_encoder_with_uniforms("hephaestus-batch-flush", encoder, uniforms)?;
        }
        Ok(())
    }

    /// Execute `f` inside a deferred command-encoder batching scope and flush
    /// when `f` completes (if this is the outermost batch scope).
    ///
    /// # Errors
    ///
    /// Returns the error produced by `f`, or the flush error if `f` succeeded
    /// and flushing the outermost batch failed.
    pub fn with_batch<R>(&self, f: impl FnOnce(&Self) -> Result<R>) -> Result<R> {
        let guard = self.begin_batch();
        let result = f(self);
        let end_result = guard.finish();
        let value = result?;
        end_result?;
        Ok(value)
    }

    pub(super) fn end_batch(&self) -> Result<()> {
        let (encoder, uniforms) = {
            let mut state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.depth = state.depth.saturating_sub(1);
            if state.depth > 0 || state.encoder.is_none() {
                return Ok(());
            }
            drop(state.compute_pass.take());
            let encoder = state.encoder.take();
            let uniforms = std::mem::take(&mut state.uniforms);
            state.op_count = 0;
            (encoder, uniforms)
        };
        if let Some(encoder) = encoder {
            self.submit_encoder_with_uniforms("hephaestus-batch-flush", encoder, uniforms)?;
        }
        Ok(())
    }

    fn submit_encoder_with_uniforms(
        &self,
        label: &'static str,
        encoder: wgpu::CommandEncoder,
        uniforms: Vec<RetainedUniform>,
    ) -> Result<()> {
        let submit_result = self.scoped_operation(label, || {
            let _index = self.queue.submit(Some(encoder.finish()));
            Ok(())
        });
        // Drop pooled uniforms only strictly *after* `queue.submit()` returns.
        drop(uniforms);
        submit_result
    }

    /// Encode `encode` into the active deferred batch encoder when a batch
    /// scope is open, or submit immediately when unbatched.
    ///
    /// `uniforms` are retained until *after* `queue.submit()` returns.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_or_batch(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = PooledBuffer>,
        encode: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Result<()> {
        self.submit_or_batch_retained(
            label,
            uniforms.into_iter().map(RetainedUniform::Owned),
            encode,
        )
    }

    /// Variant of [`Self::submit_or_batch`] retaining shared [`Arc`] pooled
    /// uniform handles owned by reusable `Prepared*` dispatch objects.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_or_batch_shared(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = Arc<PooledBuffer>>,
        encode: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Result<()> {
        self.submit_or_batch_retained(
            label,
            uniforms.into_iter().map(RetainedUniform::Shared),
            encode,
        )
    }

    /// Zero the logical copy-aligned range of `dst`, recording onto the active
    /// deferred batch encoder when a batch scope is open.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::DispatchFailed`] if `dst` belongs to another
    /// device or if encoding/submission fails, or
    /// [`HephaestusError::AllocationFailed`] if byte-size padding overflows.
    pub fn clear_buffer_zero<T: Pod>(&self, dst: &WgpuBuffer<T>) -> Result<()> {
        if !dst.belongs_to(&self.pipeline_cache) {
            return Err(HephaestusError::DispatchFailed {
                message: "WGPU clear_buffer_zero destination belongs to a different device"
                    .to_owned(),
            });
        }
        let clear_bytes = Self::padded_size::<T>(dst.len)?;
        if clear_bytes == 0 {
            return Ok(());
        }
        self.submit_or_batch("hephaestus-clear-zero", [], |encoder| {
            encoder.clear_buffer(dst.raw(), 0, Some(clear_bytes));
        })
    }

    /// Encode a single compute dispatch into the shared open batch compute pass
    /// when a batch scope is active, or submit immediately when unbatched.
    ///
    /// `uniforms` are retained until strictly *after* `queue.submit()` returns.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_pass_or_batch(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = PooledBuffer>,
        encode: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) -> Result<()> {
        self.submit_pass_or_batch_retained(
            label,
            uniforms.into_iter().map(RetainedUniform::Owned),
            encode,
        )
    }

    /// Variant of [`Self::submit_pass_or_batch`] retaining shared [`Arc`]
    /// pooled uniform handles owned by reusable `Prepared*` dispatch objects.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_pass_or_batch_shared(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = Arc<PooledBuffer>>,
        encode: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) -> Result<()> {
        self.submit_pass_or_batch_retained(
            label,
            uniforms.into_iter().map(RetainedUniform::Shared),
            encode,
        )
    }

    fn submit_pass_or_batch_retained(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = RetainedUniform>,
        encode: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) -> Result<()> {
        let flush_pair = {
            let mut state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.depth == 0 {
                drop(state);
                let mut encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes: None,
                    });
                    encode(&mut pass);
                }
                let uniforms_vec: Vec<RetainedUniform> = uniforms.into_iter().collect();
                return self.submit_encoder_with_uniforms(label, encoder, uniforms_vec);
            }
            // Move encoder then pass out so an unwind drops `pass` before
            // `encoder` without leaving a half-recorded pass in `BatchState`.
            let mut encoder = state.encoder.take().unwrap_or_else(|| {
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("hephaestus-batch"),
                    })
            });
            let mut pass = state.compute_pass.take().unwrap_or_else(|| {
                encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("hephaestus-batch-pass"),
                        timestamp_writes: None,
                    })
                    .forget_lifetime()
            });
            encode(&mut pass);
            state.op_count = state.op_count.saturating_add(1);
            state.uniforms.extend(uniforms);
            if state.op_count >= BATCH_AUTO_FLUSH_OPS {
                drop(pass);
                let uniforms = std::mem::take(&mut state.uniforms);
                state.op_count = 0;
                Some((encoder, uniforms))
            } else {
                state.compute_pass = Some(pass);
                state.encoder = Some(encoder);
                None
            }
        };
        if let Some((encoder, uniforms)) = flush_pair {
            self.submit_encoder_with_uniforms("hephaestus-batch-flush", encoder, uniforms)?;
        }
        Ok(())
    }

    fn submit_or_batch_retained(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = RetainedUniform>,
        encode: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Result<()> {
        let flush_pair = {
            let mut state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.depth == 0 {
                drop(state);
                let mut encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
                encode(&mut encoder);
                let uniforms_vec: Vec<RetainedUniform> = uniforms.into_iter().collect();
                return self.submit_encoder_with_uniforms(label, encoder, uniforms_vec);
            }
            // Strictly end any open coalesced compute pass before raw encoder
            // commands (`clear_buffer`, `copy_buffer_to_buffer`, nested passes).
            drop(state.compute_pass.take());
            let mut encoder = state.encoder.take().unwrap_or_else(|| {
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("hephaestus-batch"),
                    })
            });
            // Move the encoder out before invoking `encode` so an unwind drops
            // the half-recorded encoder cleanly instead of poisoning `BatchState`.
            encode(&mut encoder);
            state.op_count = state.op_count.saturating_add(1);
            state.uniforms.extend(uniforms);
            if state.op_count >= BATCH_AUTO_FLUSH_OPS {
                let uniforms = std::mem::take(&mut state.uniforms);
                state.op_count = 0;
                Some((encoder, uniforms))
            } else {
                state.encoder = Some(encoder);
                None
            }
        };
        if let Some((encoder, uniforms)) = flush_pair {
            self.submit_encoder_with_uniforms("hephaestus-batch-flush", encoder, uniforms)?;
        }
        Ok(())
    }
}
