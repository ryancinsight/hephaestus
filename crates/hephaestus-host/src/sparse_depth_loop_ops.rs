//! Host reference implementations for [`hephaestus_core::SparseDepthLoopOps`] and
//! [`hephaestus_core::RowIndexedDecodeOps`].

use hephaestus_core::{
    HeadMaskedFlashDecodeConfig, HephaestusError, ModRouteConfig, MolHaltStepConfig, Q4_GROUP_SIZE,
    Q4_WEIGHTS_PER_U32, Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32, Result, RowIndexedDecodeOps,
    SparseDepthLoopOps, validate_flash_decode_row_indexed, validate_gather_scatter_rows,
    validate_mod_route_tokens, validate_moe_down_active_rows, validate_moe_gate_up_active_rows,
    validate_mol_halt_step, validate_quant_gate_up_active_rows,
    validate_quant_head_masked_active_rows, validate_quant_matmul_active_rows,
};

use crate::llm_ops::{HostLlmFloat, q4_dot_row, q8_dot_row};
use crate::{HostBuffer, HostDevice};

/// Host reference implementation of [`SparseDepthLoopOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostSparseDepthLoopOps;

/// Host reference implementation of [`RowIndexedDecodeOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostRowIndexedDecodeOps;

fn dot_row_with_norm<T: HostLlmFloat>(
    row: &[T],
    pre_norm: &[T],
    w: &[f32],
    b: f32,
    eps: f32,
    has_pre_norm: bool,
    norm_feature_weight: f32,
) -> f64 {
    let hidden = row.len();
    let mut sum_sq = 0.0_f64;
    for &v in row {
        let vf = f64::from(v.to_f32_val());
        sum_sq += vf * vf;
    }
    let rms = (sum_sq / (hidden as f64) + f64::from(eps)).sqrt();
    let inv_rms = if rms > 0.0 { 1.0 / rms } else { 0.0 };
    let mut acc = f64::from(b);
    for c in 0..hidden {
        let xv = f64::from(row[c].to_f32_val());
        let nv = if has_pre_norm {
            xv * inv_rms * f64::from(pre_norm[c].to_f32_val())
        } else {
            xv
        };
        acc += nv * f64::from(w[c]);
    }
    if norm_feature_weight != 0.0 {
        acc += f64::from(norm_feature_weight) * (rms + f64::from(eps)).ln();
    }
    acc
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

fn dot_quant_row<T: HostLlmFloat>(
    a_row: &[T],
    q: &[u32],
    sb: &[u32],
    row_idx: usize,
    k: usize,
    is_q8: bool,
) -> f64 {
    let (wpu, gs) = if is_q8 {
        (Q8_WEIGHTS_PER_U32, Q8_GROUP_SIZE)
    } else {
        (Q4_WEIGHTS_PER_U32, Q4_GROUP_SIZE)
    };
    let q_off = row_idx * (k / wpu);
    let sb_off = row_idx * (k / gs);
    let q_s = &q[q_off..q_off + k / wpu];
    let sb_s = &sb[sb_off..sb_off + k / gs];
    let a_f32: Vec<f32> = a_row.iter().map(|v| v.to_f32_val()).collect();
    if is_q8 {
        q8_dot_row(&a_f32, q_s, sb_s, k)
    } else {
        q4_dot_row(&a_f32, q_s, sb_s, k)
    }
}

fn key_visible(ki: usize, kv_len: usize, win: Option<usize>, sink: usize) -> bool {
    match win {
        None => true,
        Some(w) => {
            let sink_end = sink.min(kv_len);
            let win_start = kv_len.saturating_sub(w).max(sink_end);
            ki < sink_end || ki >= win_start
        }
    }
}

fn idx_err(msg: &str) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: msg.to_owned(),
    }
}

macro_rules! impl_host_sparse_depth_loop {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SparseDepthLoopOps<HostDevice, $ty> for HostSparseDepthLoopOps {
                fn mol_halt_step_into(
                    &self,
                    _device: &HostDevice,
                    h_in: &HostBuffer<$ty>,
                    pre_norm_weight: &HostBuffer<$ty>,
                    gate_w: &HostBuffer<f32>,
                    gate_b: f32,
                    remain: &HostBuffer<f32>,
                    cum_halt: &HostBuffer<f32>,
                    active_mask: &HostBuffer<u32>,
                    mol_weighted: &HostBuffer<$ty>,
                    out_active_rows: &HostBuffer<u32>,
                    out_active_count: &HostBuffer<u32>,
                    cfg: MolHaltStepConfig,
                ) -> Result<()> {
                    let hv = h_in.read().to_vec();
                    let nv = pre_norm_weight.read().to_vec();
                    let gw = gate_w.read().to_vec();
                    validate_mol_halt_step(
                        hv.len(),
                        nv.len(),
                        gw.len(),
                        remain.read().len(),
                        cum_halt.read().len(),
                        active_mask.read().len(),
                        mol_weighted.read().len(),
                        out_active_rows.read().len(),
                        out_active_count.read().len(),
                        gate_b,
                        cfg,
                    )?;
                    if cfg.rows == 0 {
                        let mut ac = out_active_count.write();
                        ac[0] = 0;
                        ac[1] = 1;
                        ac[2] = 1;
                        ac[3] = 0;
                        return Ok(());
                    }
                    if remain.aliases(cum_halt)
                        || remain.aliases(active_mask)
                        || remain.aliases(out_active_rows)
                        || remain.aliases(out_active_count)
                        || cum_halt.aliases(active_mask)
                        || cum_halt.aliases(out_active_rows)
                        || cum_halt.aliases(out_active_count)
                        || active_mask.aliases(out_active_rows)
                        || active_mask.aliases(out_active_count)
                        || out_active_rows.aliases(out_active_count)
                    {
                        return Err(HephaestusError::DispatchFailed {
                            message: "mol_halt_step output buffers must not alias each other"
                                .to_string(),
                        });
                    }
                    let mut rem = remain.write();
                    let mut ch = cum_halt.write();
                    let mut am = active_mask.write();
                    let mut mw = mol_weighted.write();
                    let mut ar = out_active_rows.write();
                    let mut n_active = 0_u32;

                    for row in 0..cfg.rows {
                        let h_row = &hv[row * cfg.hidden..(row + 1) * cfg.hidden];
                        let mw_row = &mut mw[row * cfg.hidden..(row + 1) * cfg.hidden];
                        let w_r: f64 = if cfg.is_last_loop {
                            if am[row] == 0 && !cfg.is_first_accum {
                                0.0
                            } else {
                                let w = f64::from(rem[row]);
                                rem[row] = 0.0;
                                am[row] = 0;
                                w
                            }
                        } else if cfg.hard_exit && am[row] == 0 && !cfg.is_first_accum {
                            0.0
                        } else {
                            let logit = dot_row_with_norm(
                                h_row,
                                &nv,
                                &gw,
                                gate_b,
                                cfg.norm_eps,
                                cfg.has_pre_norm,
                                cfg.norm_feature_weight,
                            );
                            let p = sigmoid_f64(logit);
                            let r_cur = f64::from(rem[row]);
                            if cfg.hard_exit {
                                let next_cum = f64::from(ch[row]) + r_cur * p;
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    ch[row] = next_cum as f32;
                                }
                                if cfg.allow_exit && next_cum >= f64::from(cfg.exit_threshold) {
                                    rem[row] = 0.0;
                                    am[row] = 0;
                                    r_cur
                                } else {
                                    let w = r_cur * p;
                                    #[allow(clippy::cast_possible_truncation)]
                                    {
                                        rem[row] = (r_cur * (1.0 - p)) as f32;
                                    }
                                    am[row] = 1;
                                    w
                                }
                            } else {
                                let w = r_cur * p;
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    rem[row] = (r_cur * (1.0 - p)) as f32;
                                }
                                am[row] = 1;
                                w
                            }
                        };

                        if cfg.is_first_accum {
                            for c in 0..cfg.hidden {
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    mw_row[c] = <$ty as HostLlmFloat>::from_f32_val(
                                        (w_r * f64::from(h_row[c].to_f32_val())) as f32,
                                    );
                                }
                            }
                        } else if w_r != 0.0 {
                            for c in 0..cfg.hidden {
                                let prev = f64::from(mw_row[c].to_f32_val());
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    mw_row[c] = <$ty as HostLlmFloat>::from_f32_val(
                                        (prev + w_r * f64::from(h_row[c].to_f32_val())) as f32,
                                    );
                                }
                            }
                        }

                        if am[row] != 0 {
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                ar[n_active as usize] = row as u32;
                            }
                            n_active += 1;
                        }
                    }
                    let mut ac = out_active_count.write();
                    ac[0] = n_active;
                    ac[1] = 1;
                    ac[2] = 1;
                    ac[3] = 0;
                    Ok(())
                }

                fn mod_route_tokens_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    pre_norm_weight: &HostBuffer<$ty>,
                    router_w: &HostBuffer<f32>,
                    router_b: f32,
                    parent_active_mask: &HostBuffer<u32>,
                    out_selected_rows: &HostBuffer<u32>,
                    out_selected_weights: &HostBuffer<f32>,
                    out_active_count: &HostBuffer<u32>,
                    cfg: ModRouteConfig,
                ) -> Result<()> {
                    let xv = x.read().to_vec();
                    let nv = pre_norm_weight.read().to_vec();
                    let rw = router_w.read().to_vec();
                    let pm = parent_active_mask.read().to_vec();
                    validate_mod_route_tokens(
                        xv.len(),
                        nv.len(),
                        rw.len(),
                        pm.len(),
                        out_selected_rows.read().len(),
                        out_selected_weights.read().len(),
                        out_active_count.read().len(),
                        router_b,
                        cfg,
                    )?;
                    if out_selected_rows.aliases(out_active_count)
                        || out_selected_weights.aliases(out_active_count)
                        || out_selected_rows.aliases(out_selected_weights)
                    {
                        return Err(HephaestusError::DispatchFailed {
                            message: "mod_route_tokens output buffers must not alias each other"
                                .to_string(),
                        });
                    }
                    let mut sr = out_selected_rows.write();
                    let mut sw = out_selected_weights.write();
                    let mut n_active = 0usize;

                    for b in 0..cfg.batch {
                        let base = b * cfg.seq_len;
                        if cfg.use_threshold {
                            for s in 0..cfg.seq_len {
                                let row = base + s;
                                if cfg.has_parent_active && pm[row] == 0 {
                                    continue;
                                }
                                let xr = &xv[row * cfg.hidden..(row + 1) * cfg.hidden];
                                let p = sigmoid_f64(dot_row_with_norm(
                                    xr,
                                    &nv,
                                    &rw,
                                    router_b,
                                    cfg.norm_eps,
                                    cfg.has_pre_norm,
                                    cfg.norm_feature_weight,
                                ));
                                if p >= f64::from(cfg.threshold) {
                                    #[allow(clippy::cast_possible_truncation)]
                                    {
                                        sr[n_active] = row as u32;
                                        sw[n_active] = p as f32;
                                    }
                                    n_active += 1;
                                }
                            }
                        } else {
                            let mut scores: Vec<(usize, f64)> = (0..cfg.seq_len)
                                .map(|s| {
                                    let row = base + s;
                                    let p = if cfg.has_parent_active && pm[row] == 0 {
                                        f64::NEG_INFINITY
                                    } else {
                                        let xr = &xv[row * cfg.hidden..(row + 1) * cfg.hidden];
                                        sigmoid_f64(dot_row_with_norm(
                                            xr,
                                            &nv,
                                            &rw,
                                            router_b,
                                            cfg.norm_eps,
                                            cfg.has_pre_norm,
                                            cfg.norm_feature_weight,
                                        ))
                                    };
                                    (row, p)
                                })
                                .collect();
                            scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                            for &(row, p) in scores.iter().take(cfg.capacity) {
                                if !p.is_finite() {
                                    continue;
                                }
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    sr[n_active] = row as u32;
                                    sw[n_active] = p as f32;
                                }
                                n_active += 1;
                            }
                        }
                    }
                    let mut ac = out_active_count.write();
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        ac[0] = n_active as u32;
                    }
                    ac[1] = 1;
                    ac[2] = 1;
                    ac[3] = 0;
                    Ok(())
                }

                fn gather_rows_into(
                    &self,
                    _device: &HostDevice,
                    src: &HostBuffer<$ty>,
                    row_ids: &HostBuffer<u32>,
                    active_count: &HostBuffer<u32>,
                    dst: &HostBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                ) -> Result<()> {
                    let sv = src.read().to_vec();
                    let ids = row_ids.read().to_vec();
                    let ac = active_count.read().to_vec();
                    validate_gather_scatter_rows(
                        sv.len(),
                        ids.len(),
                        None,
                        ac.len(),
                        dst.read().len(),
                        max_rows,
                        hidden,
                        "gather_rows",
                    )?;
                    let n = (ac[0] as usize).min(max_rows);
                    let mut dv = dst.write();
                    for i in 0..n {
                        let src_row = ids[i] as usize;
                        if src_row >= max_rows {
                            return Err(idx_err("gather_rows row_id out of bounds"));
                        }
                        dv[i * hidden..(i + 1) * hidden]
                            .copy_from_slice(&sv[src_row * hidden..(src_row + 1) * hidden]);
                    }
                    Ok(())
                }

                fn scatter_add_weighted_rows_into(
                    &self,
                    device: &HostDevice,
                    src_delta: &HostBuffer<$ty>,
                    row_ids: &HostBuffer<u32>,
                    row_weights: &HostBuffer<f32>,
                    active_count: &HostBuffer<u32>,
                    dst: &HostBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                ) -> Result<()> {
                    self.scatter_add_weighted_scaled_rows_into(
                        device,
                        src_delta,
                        row_ids,
                        row_weights,
                        active_count,
                        dst,
                        max_rows,
                        hidden,
                        1.0,
                    )
                }

                fn init_mol_state_into(
                    &self,
                    _device: &HostDevice,
                    remain: &HostBuffer<f32>,
                    cum_halt: &HostBuffer<f32>,
                    active_mask: &HostBuffer<u32>,
                    active_rows: &HostBuffer<u32>,
                    active_count: &HostBuffer<u32>,
                    batch: usize,
                ) -> Result<()> {
                    let batch_u32 = u32::try_from(batch)
                        .map_err(|_| idx_err("init_mol_state batch exceeds u32::MAX"))?;
                    if remain.read().len() != batch
                        || cum_halt.read().len() != batch
                        || active_mask.read().len() != batch
                        || active_rows.read().len() != batch
                        || active_count.read().len() < 4
                    {
                        return Err(idx_err("init_mol_state buffer length mismatch"));
                    }
                    let ids = [
                        remain.allocation_identity(),
                        cum_halt.allocation_identity(),
                        active_mask.allocation_identity(),
                        active_rows.allocation_identity(),
                        active_count.allocation_identity(),
                    ];
                    for i in 0..ids.len() {
                        for j in (i + 1)..ids.len() {
                            if std::ptr::eq(ids[i], ids[j]) {
                                return Err(idx_err("init_mol_state buffers must not alias"));
                            }
                        }
                    }
                    remain.write().fill(1.0);
                    cum_halt.write().fill(0.0);
                    active_mask.write().fill(1);
                    {
                        let mut ar = active_rows.write();
                        for (i, slot) in ar.iter_mut().enumerate().take(batch) {
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                *slot = i as u32;
                            }
                        }
                    }
                    let mut ac = active_count.write();
                    ac[0] = batch_u32;
                    ac[1] = 1;
                    ac[2] = 1;
                    ac[3] = 0;
                    Ok(())
                }

                fn scatter_add_weighted_scaled_rows_into(
                    &self,
                    _device: &HostDevice,
                    src_delta: &HostBuffer<$ty>,
                    row_ids: &HostBuffer<u32>,
                    row_weights: &HostBuffer<f32>,
                    active_count: &HostBuffer<u32>,
                    dst: &HostBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                    scale: f32,
                ) -> Result<()> {
                    if !scale.is_finite() {
                        return Err(idx_err("scatter_add_weighted_scaled_rows scale must be finite"));
                    }
                    let sv = src_delta.read().to_vec();
                    let ids = row_ids.read().to_vec();
                    let ws = row_weights.read().to_vec();
                    let ac = active_count.read().to_vec();
                    validate_gather_scatter_rows(
                        sv.len(),
                        ids.len(),
                        Some(ws.len()),
                        ac.len(),
                        dst.read().len(),
                        max_rows,
                        hidden,
                        "scatter_add_weighted_scaled_rows",
                    )?;
                    let n = (ac[0] as usize).min(max_rows);
                    let mut dv = dst.write();
                    let scale_f64 = f64::from(scale);
                    for i in 0..n {
                        let dst_row = ids[i] as usize;
                        if dst_row >= max_rows {
                            return Err(idx_err("scatter_add_weighted_rows row_id out of bounds"));
                        }
                        let w = f64::from(ws[i]) * scale_f64;
                        for c in 0..hidden {
                            let cur = f64::from(dv[dst_row * hidden + c].to_f32_val());
                            let add = w * f64::from(sv[i * hidden + c].to_f32_val());
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                dv[dst_row * hidden + c] =
                                    <$ty as HostLlmFloat>::from_f32_val((cur + add) as f32);
                            }
                        }
                    }
                    Ok(())
                }
            }

            impl RowIndexedDecodeOps<HostDevice, $ty> for HostRowIndexedDecodeOps {
                fn flash_decode_row_indexed_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k_cache: &HostBuffer<$ty>,
                    v_cache: &HostBuffer<$ty>,
                    head_weights: &HostBuffer<$ty>,
                    row_ids: &HostBuffer<u32>,
                    active_count: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    max_rows: usize,
                    hm_cfg: HeadMaskedFlashDecodeConfig,
                    head_masked: bool,
                ) -> Result<()> {
                    let qv = q.read().to_vec();
                    let kv = k_cache.read().to_vec();
                    let vv = v_cache.read().to_vec();
                    let hw = head_weights.read().to_vec();
                    let ids = row_ids.read().to_vec();
                    let ac = active_count.read().to_vec();
                    validate_flash_decode_row_indexed(
                        qv.len(),
                        kv.len(),
                        vv.len(),
                        hw.len(),
                        ids.len(),
                        ac.len(),
                        out.read().len(),
                        max_rows,
                        hm_cfg,
                        head_masked,
                    )?;
                    let n = (ac[0] as usize).min(max_rows);
                    let cfg = hm_cfg.base;
                    let n_rep = cfg.n_q / cfg.n_kv;
                    let mut ov = out.write();
                    let mut scores = vec![0.0_f64; cfg.kv_len];
                    for i in 0..n {
                        let b = ids[i] as usize;
                        if b >= cfg.batch {
                            return Err(idx_err("flash_decode_row_indexed row_id >= batch"));
                        }
                        for h in 0..cfg.n_q {
                            let out_base = (i * cfg.n_q + h) * cfg.d_head;
                            let hw_val = if head_masked {
                                hw[i * cfg.n_q + h].to_f32_val()
                            } else {
                                1.0_f32
                            };
                            if head_masked && hw_val == 0.0 {
                                for c in 0..cfg.d_head {
                                    ov[out_base + c] = <$ty as HostLlmFloat>::from_f32_val(0.0);
                                }
                                continue;
                            }
                            let kv_h = h / n_rep;
                            let (win, sink) = if head_masked
                                && kv_h >= hm_cfg.num_shared_kv_heads
                                && hm_cfg.routed_window_size.is_some()
                            {
                                (hm_cfg.routed_window_size, hm_cfg.routed_sink_tokens)
                            } else {
                                (cfg.window_size, cfg.num_sink_tokens)
                            };
                            let kv_base = (b * cfg.n_kv + kv_h) * cfg.kv_stride * cfg.d_head;
                            let mut max_s = f64::NEG_INFINITY;
                            for ki in 0..cfg.kv_len {
                                if !key_visible(ki, cfg.kv_len, win, sink) {
                                    scores[ki] = f64::NEG_INFINITY;
                                    continue;
                                }
                                let mut dot = 0.0_f64;
                                let k_off = kv_base + ki * cfg.d_head;
                                for c in 0..cfg.d_head {
                                    dot += f64::from(qv[out_base + c].to_f32_val())
                                        * f64::from(kv[k_off + c].to_f32_val());
                                }
                                let s = dot * f64::from(cfg.scale);
                                scores[ki] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            if !max_s.is_finite() {
                                for c in 0..cfg.d_head {
                                    ov[out_base + c] = <$ty as HostLlmFloat>::from_f32_val(0.0);
                                }
                                continue;
                            }
                            let mut sum_e = 0.0_f64;
                            for sc in &mut scores {
                                let e = (*sc - max_s).exp();
                                *sc = e;
                                sum_e += e;
                            }
                            let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                            let scale_out = inv * f64::from(hw_val);
                            for c in 0..cfg.d_head {
                                let mut acc = 0.0_f64;
                                for (ki, &p) in scores.iter().enumerate() {
                                    acc += p * f64::from(vv[kv_base + ki * cfg.d_head + c].to_f32_val());
                                }
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    ov[out_base + c] =
                                        <$ty as HostLlmFloat>::from_f32_val((acc * scale_out) as f32);
                                }
                            }
                        }
                    }
                    Ok(())
                }

                fn quant_matmul_active_rows_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    q_weights: &HostBuffer<u32>,
                    scales_biases: &HostBuffer<u32>,
                    active_count: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    max_rows: usize,
                    n: usize,
                    k: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    let av = a.read().to_vec();
                    let qv = q_weights.read().to_vec();
                    let sbv = scales_biases.read().to_vec();
                    let ac = active_count.read().to_vec();
                    validate_quant_matmul_active_rows(
                        av.len(),
                        qv.len(),
                        sbv.len(),
                        out.read().len(),
                        ac.len(),
                        max_rows,
                        n,
                        k,
                        is_q8,
                    )?;
                    let rows = (ac[0] as usize).min(max_rows);
                    let mut ov = out.write();
                    for r in 0..rows {
                        let a_row = &av[r * k..(r + 1) * k];
                        for col in 0..n {
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                ov[r * n + col] = <$ty as HostLlmFloat>::from_f32_val(
                                    dot_quant_row(a_row, &qv, &sbv, col, k, is_q8) as f32,
                                );
                            }
                        }
                    }
                    Ok(())
                }

                fn quant_matmul_head_masked_active_rows_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    q_weights: &HostBuffer<u32>,
                    scales_biases: &HostBuffer<u32>,
                    head_weights: &HostBuffer<$ty>,
                    active_count: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    max_rows: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                    is_q8: bool,
                ) -> Result<()> {
                    let av = a.read().to_vec();
                    let qv = q_weights.read().to_vec();
                    let sbv = scales_biases.read().to_vec();
                    let hw = head_weights.read().to_vec();
                    let ac = active_count.read().to_vec();
                    if ac.len() < 4 {
                        return Err(idx_err("quant_matmul_head_masked_active_rows active_count len < 4"));
                    }
                    validate_quant_head_masked_active_rows(
                        is_q8,
                        av.len(),
                        qv.len(),
                        sbv.len(),
                        hw.len(),
                        out.read().len(),
                        max_rows,
                        n,
                        k,
                        n_heads,
                        d_head,
                        mask_output_heads,
                    )?;
                    let rows = (ac[0] as usize).min(max_rows);
                    let mut ov = out.write();
                    let mut tmp = vec![<$ty as HostLlmFloat>::from_f32_val(0.0); k];
                    for r in 0..rows {
                        let a_row = &av[r * k..(r + 1) * k];
                        if mask_output_heads {
                            for h in 0..n_heads {
                                let active = hw[r * n_heads + h].to_f32_val() != 0.0;
                                for c in 0..d_head {
                                    let col = h * d_head + c;
                                    ov[r * n + col] = if active {
                                        #[allow(clippy::cast_possible_truncation)]
                                        {
                                            <$ty as HostLlmFloat>::from_f32_val(
                                                dot_quant_row(a_row, &qv, &sbv, col, k, is_q8) as f32,
                                            )
                                        }
                                    } else {
                                        <$ty as HostLlmFloat>::from_f32_val(0.0)
                                    };
                                }
                            }
                        } else {
                            for h in 0..n_heads {
                                let keep = hw[r * n_heads + h].to_f32_val() != 0.0;
                                for c in 0..d_head {
                                    tmp[h * d_head + c] = if keep {
                                        a_row[h * d_head + c]
                                    } else {
                                        <$ty as HostLlmFloat>::from_f32_val(0.0)
                                    };
                                }
                            }
                            for col in 0..n {
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    ov[r * n + col] = <$ty as HostLlmFloat>::from_f32_val(
                                        dot_quant_row(&tmp, &qv, &sbv, col, k, is_q8) as f32,
                                    );
                                }
                            }
                        }
                    }
                    Ok(())
                }

                fn quant_gate_up_swiglu_active_rows_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    gate_q: &HostBuffer<u32>,
                    gate_sb: &HostBuffer<u32>,
                    up_q: &HostBuffer<u32>,
                    up_sb: &HostBuffer<u32>,
                    active_count: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    max_rows: usize,
                    inter: usize,
                    hidden: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    let av = a.read().to_vec();
                    let gq = gate_q.read().to_vec();
                    let gsb = gate_sb.read().to_vec();
                    let uq = up_q.read().to_vec();
                    let usb = up_sb.read().to_vec();
                    let ac = active_count.read().to_vec();
                    validate_quant_gate_up_active_rows(
                        av.len(),
                        gq.len(),
                        gsb.len(),
                        uq.len(),
                        usb.len(),
                        out.read().len(),
                        ac.len(),
                        max_rows,
                        inter,
                        hidden,
                        is_q8,
                    )?;
                    let rows = (ac[0] as usize).min(max_rows);
                    let mut ov = out.write();
                    for r in 0..rows {
                        let a_row = &av[r * hidden..(r + 1) * hidden];
                        for col in 0..inter {
                            let g = dot_quant_row(a_row, &gq, &gsb, col, hidden, is_q8);
                            let u = dot_quant_row(a_row, &uq, &usb, col, hidden, is_q8);
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                ov[r * inter + col] =
                                    <$ty as HostLlmFloat>::from_f32_val((silu_f64(g) * u) as f32);
                            }
                        }
                    }
                    Ok(())
                }

                fn quant_moe_gate_up_swiglu_active_rows_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    expert_indices: &HostBuffer<u32>,
                    gate_q: &HostBuffer<u32>,
                    gate_sb: &HostBuffer<u32>,
                    up_q: &HostBuffer<u32>,
                    up_sb: &HostBuffer<u32>,
                    active_count: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    max_rows: usize,
                    num_experts: usize,
                    top_k: usize,
                    inter: usize,
                    hidden: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    let av = a.read().to_vec();
                    let idx = expert_indices.read().to_vec();
                    let gq = gate_q.read().to_vec();
                    let gsb = gate_sb.read().to_vec();
                    let uq = up_q.read().to_vec();
                    let usb = up_sb.read().to_vec();
                    let ac = active_count.read().to_vec();
                    if ac.len() < 4 {
                        return Err(idx_err("quant_moe_gate_up_swiglu_active_rows active_count len < 4"));
                    }
                    validate_moe_gate_up_active_rows(
                        is_q8,
                        av.len(),
                        idx.len(),
                        gq.len(),
                        gsb.len(),
                        uq.len(),
                        usb.len(),
                        out.read().len(),
                        max_rows,
                        num_experts,
                        top_k,
                        inter,
                        hidden,
                    )?;
                    let rows = (ac[0] as usize).min(max_rows);
                    let mut ov = out.write();
                    for r in 0..rows {
                        let a_row = &av[r * hidden..(r + 1) * hidden];
                        for ki in 0..top_k {
                            let e = idx[r * top_k + ki] as usize;
                            if e >= num_experts {
                                return Err(idx_err("expert index out of range"));
                            }
                            let e_row_base = e * inter;
                            let o_base = (r * top_k + ki) * inter;
                            for col in 0..inter {
                                let g = dot_quant_row(
                                    a_row,
                                    &gq,
                                    &gsb,
                                    e_row_base + col,
                                    hidden,
                                    is_q8,
                                );
                                let u = dot_quant_row(
                                    a_row,
                                    &uq,
                                    &usb,
                                    e_row_base + col,
                                    hidden,
                                    is_q8,
                                );
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    ov[o_base + col] =
                                        <$ty as HostLlmFloat>::from_f32_val((silu_f64(g) * u) as f32);
                                }
                            }
                        }
                    }
                    Ok(())
                }

                fn quant_moe_down_reduce_active_rows_into(
                    &self,
                    _device: &HostDevice,
                    mlp_in: &HostBuffer<$ty>,
                    expert_indices: &HostBuffer<u32>,
                    expert_weights: &HostBuffer<f32>,
                    down_q: &HostBuffer<u32>,
                    down_sb: &HostBuffer<u32>,
                    active_count: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    max_rows: usize,
                    num_experts: usize,
                    top_k: usize,
                    hidden: usize,
                    inter: usize,
                    accumulate: bool,
                    is_q8: bool,
                ) -> Result<()> {
                    let mv = mlp_in.read().to_vec();
                    let idx = expert_indices.read().to_vec();
                    let ew = expert_weights.read().to_vec();
                    let dq = down_q.read().to_vec();
                    let dsb = down_sb.read().to_vec();
                    let ac = active_count.read().to_vec();
                    if ac.len() < 4 {
                        return Err(idx_err("quant_moe_down_reduce_active_rows active_count len < 4"));
                    }
                    validate_moe_down_active_rows(
                        is_q8,
                        mv.len(),
                        idx.len(),
                        ew.len(),
                        dq.len(),
                        dsb.len(),
                        out.read().len(),
                        max_rows,
                        num_experts,
                        top_k,
                        hidden,
                        inter,
                    )?;
                    let rows = (ac[0] as usize).min(max_rows);
                    let mut ov = out.write();
                    for r in 0..rows {
                        for col in 0..hidden {
                            let mut acc = if accumulate {
                                f64::from(ov[r * hidden + col].to_f32_val())
                            } else {
                                0.0_f64
                            };
                            for ki in 0..top_k {
                                let w = f64::from(ew[r * top_k + ki]);
                                if w == 0.0 {
                                    continue;
                                }
                                let e = idx[r * top_k + ki] as usize;
                                if e >= num_experts {
                                    return Err(idx_err("expert index out of range"));
                                }
                                let m_base = (r * top_k + ki) * inter;
                                let m_row = &mv[m_base..m_base + inter];
                                acc += w * dot_quant_row(
                                    m_row,
                                    &dq,
                                    &dsb,
                                    e * hidden + col,
                                    inter,
                                    is_q8,
                                );
                            }
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                ov[r * hidden + col] =
                                    <$ty as HostLlmFloat>::from_f32_val(acc as f32);
                            }
                        }
                    }
                    Ok(())
                }
            }
        )+
    };
}

impl_host_sparse_depth_loop!(f32, eunomia::F16);

#[cfg(test)]
mod tests {
    use super::*;
    use hephaestus_core::ComputeDevice;

    #[test]
    fn rejects_aliased_outputs_without_deadlocking() {
        let dev = HostDevice;
        let ops = HostSparseDepthLoopOps;
        let h = dev.upload(&[1.0_f32, 2.0]).expect("h");
        let n = dev.upload(&[1.0_f32, 1.0]).expect("n");
        let gw = dev.upload(&[0.5_f32, 0.5]).expect("gw");
        let shared_f32 = dev.upload(&[1.0_f32, 1.0]).expect("shared_f32");
        let am = dev.upload(&[1_u32]).expect("am");
        let ar = dev.upload(&[0_u32]).expect("ar");
        let ac = dev.upload(&[0_u32; 4]).expect("ac");
        let mw = dev.upload(&[0.0_f32, 0.0]).expect("mw");

        let cfg = MolHaltStepConfig {
            rows: 1,
            hidden: 2,
            has_pre_norm: false,
            norm_eps: 1e-5,
            norm_feature_weight: 0.0,
            hard_exit: false,
            allow_exit: false,
            is_last_loop: false,
            is_first_accum: true,
            exit_threshold: 0.9,
        };
        assert!(
            ops.mol_halt_step_into(
                &dev,
                &h,
                &n,
                &gw,
                0.0,
                &shared_f32,
                &shared_f32,
                &am,
                &mw,
                &ar,
                &ac,
                cfg
            )
            .is_err()
        );

        let rcfg = ModRouteConfig {
            batch: 1,
            seq_len: 1,
            hidden: 2,
            capacity: 1,
            has_pre_norm: false,
            norm_eps: 1e-5,
            norm_feature_weight: 0.0,
            has_parent_active: false,
            use_threshold: false,
            threshold: 0.5,
        };
        let rw = dev.upload(&[0.5_f32, 0.5]).expect("rw");
        let sw = dev.upload(&[0.0_f32]).expect("sw");
        assert!(
            ops.mod_route_tokens_into(&dev, &h, &n, &rw, 0.0, &am, &ac, &sw, &ac, rcfg)
                .is_err()
        );
    }
}
