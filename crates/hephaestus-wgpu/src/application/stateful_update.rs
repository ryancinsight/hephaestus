//! Monomorphized WGSL stateful parameter updates.

use core::marker::PhantomData;

use eunomia::Pod;
use hephaestus_core::{
    BlockWidth, DeviceFeature, DialectScalar, HephaestusError, StatefulUpdateAliasing,
    StatefulUpdateOperands, StatefulUpdateOps, StatefulUpdateRule, UpdateWidth, Wgsl,
    plan_stateful_update,
};

use crate::application::pipeline::{cached_pipeline_with_layout, workgroups};
use crate::application::prepared::validate_buffer_owner;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::{Result, WgpuBuffer, WgpuDevice};

struct StatefulKernel<Rule>(PhantomData<Rule>);

fn parameters_declaration<Rule, T>(ty: &'static str) -> String
where
    Rule: StatefulUpdateRule<Wgsl>,
    T: 'static,
{
    let fields = Rule::parameter_fields_for::<T>()
        .iter()
        .map(|field| format!("    {field}: {ty},\n"))
        .collect::<String>();
    format!("struct Parameters {{\n{fields}}}\n")
}

fn shader_source<Rule, T>(width: BlockWidth, ty: &'static str) -> String
where
    Rule: StatefulUpdateRule<Wgsl>,
    T: 'static,
{
    let state_one_binding = if Rule::STATE_COUNT == 2 {
        format!("@group(0) @binding(5) var<storage, read_write> state_one: array<{ty}>;\n")
    } else {
        String::new()
    };
    let state_one_decode = if Rule::STATE_COUNT == 2 {
        "    var state_one_offset = i32(lmeta.offsets.w);\n"
    } else {
        ""
    };
    let state_one_stride = if Rule::STATE_COUNT == 2 {
        "        state_one_offset = state_one_offset + index * lmeta.strides[3][lane][component];\n"
    } else {
        ""
    };
    let state_one_load = if Rule::STATE_COUNT == 2 {
        "    let state_one_value = state_one[u32(state_one_offset)];\n    var state_one_next = state_one_value;\n"
    } else {
        ""
    };
    let state_one_store = if Rule::STATE_COUNT == 2 {
        "    state_one[u32(state_one_offset)] = state_one_next;\n"
    } else {
        ""
    };
    format!(
        r#"struct Meta {{
    shape: array<vec4<u32>, 2>,
    strides: array<array<vec4<i32>, 2>, 4>,
    offsets: vec4<u32>,
    dispatch: vec4<u32>,
}}
{parameters}
@group(0) @binding(0) var<uniform> lmeta: Meta;
@group(0) @binding(1) var<uniform> parameters: Parameters;
@group(0) @binding(2) var<storage, read_write> parameter: array<{ty}>;
@group(0) @binding(3) var<storage, read> gradient: array<{ty}>;
@group(0) @binding(4) var<storage, read_write> state_zero: array<{ty}>;
{state_one_binding}
@compute @workgroup_size({width})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let linear = gid.x;
    if (linear >= lmeta.dispatch.x) {{ return; }}
    var remainder = linear;
    var parameter_offset = i32(lmeta.offsets.x);
    var gradient_offset = i32(lmeta.offsets.y);
    var state_zero_offset = i32(lmeta.offsets.z);
{state_one_decode}    for (var dimension: i32 = 7; dimension >= 0; dimension = dimension - 1) {{
        let lane = dimension / 4;
        let component = dimension % 4;
        let extent = lmeta.shape[lane][component];
        let index = i32(remainder % extent);
        remainder = remainder / extent;
        parameter_offset = parameter_offset + index * lmeta.strides[0][lane][component];
        gradient_offset = gradient_offset + index * lmeta.strides[1][lane][component];
        state_zero_offset = state_zero_offset + index * lmeta.strides[2][lane][component];
{state_one_stride}    }}
    let parameter_value = parameter[u32(parameter_offset)];
    let gradient_value = gradient[u32(gradient_offset)];
    let state_zero_value = state_zero[u32(state_zero_offset)];
    var parameter_next = parameter_value;
    var state_zero_next = state_zero_value;
{state_one_load}    {body}
    parameter[u32(parameter_offset)] = parameter_next;
    state_zero[u32(state_zero_offset)] = state_zero_next;
{state_one_store}}}
"#,
        parameters = parameters_declaration::<Rule, T>(ty),
        width = width.get(),
        body = Rule::body_for::<T>(),
    )
}

fn aliasing<T, const N: usize>(
    operands: &StatefulUpdateOperands<'_, WgpuBuffer<T>, N>,
) -> StatefulUpdateAliasing {
    let state_zero = operands.states.first();
    let state_one = operands.states.get(1);
    StatefulUpdateAliasing {
        parameter_gradient: operands.parameter.buffer.aliases(operands.gradient.buffer),
        parameter_state_zero: state_zero
            .is_some_and(|state| operands.parameter.buffer.aliases(state.buffer)),
        parameter_state_one: state_one
            .is_some_and(|state| operands.parameter.buffer.aliases(state.buffer)),
        gradient_state_zero: state_zero
            .is_some_and(|state| operands.gradient.buffer.aliases(state.buffer)),
        gradient_state_one: state_one
            .is_some_and(|state| operands.gradient.buffer.aliases(state.buffer)),
        states: state_zero
            .zip(state_one)
            .is_some_and(|(left, right)| left.buffer.aliases(right.buffer)),
    }
}

/// Shared validate-plan-encode driver: both widths run the same pipeline
/// with width-selected shader text, uniform bytes, and cache key.
fn dispatch<Rule, T, P, const N: usize>(
    device: &WgpuDevice,
    operands: StatefulUpdateOperands<'_, WgpuBuffer<T>, N>,
    parameters: &P,
    validate: fn(&P) -> Result<()>,
    ty: &'static str,
) -> Result<()>
where
    Rule: StatefulUpdateRule<Wgsl>,
    T: 'static,
    P: Pod,
{
    validate(parameters)?;
    validate_buffer_owner(
        operands.parameter.buffer,
        device,
        "stateful-update parameter",
    )?;
    validate_buffer_owner(operands.gradient.buffer, device, "stateful-update gradient")?;
    for state in operands.states {
        validate_buffer_owner(state.buffer, device, "stateful-update state")?;
    }
    let plan = plan_stateful_update(operands, Rule::STATE_COUNT, aliasing(&operands))?;
    if plan.is_empty() {
        return Ok(());
    }
    let width = BlockWidth::DEFAULT;
    let layout_kind = if operands.states.len() > 1 {
        DynamicLayoutKind::StatefulUpdate2
    } else {
        DynamicLayoutKind::StatefulUpdate1
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let key = (
        core::any::TypeId::of::<StatefulKernel<Rule>>(),
        core::any::TypeId::of::<T>(),
        width.get(),
    );
    let pipeline =
        cached_pipeline_with_layout(device, key, "hephaestus-stateful-update", bgl, || {
            shader_source::<Rule, T>(width, ty)
        });
    let (meta_binding, param_binding) =
        WgpuDevice::with_padded_host_bytes(core::slice::from_ref(parameters), |param_bytes| {
            device.stage_uniform_pair(eunomia::layout::bytes_of(&plan.metadata()), param_bytes)
        })?;
    let (m_buf, m_size, m_off, m_cache) = meta_binding.dynamic_binding();
    let (p_buf, p_size, p_off, p_cache) = param_binding.dynamic_binding();
    let cacheable = m_cache && p_cache;
    let state_zero = operands
        .states
        .first()
        .expect("invariant: planner validated state zero");
    let groups = workgroups(plan.len(), width)?;
    let bind_group = if let Some(state_one) = operands.states.get(1) {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::StatefulUpdate2,
            "hephaestus-stateful-update",
            &[
                (m_buf, m_size),
                (p_buf, p_size),
                (&operands.parameter.buffer.buffer, None),
                (&operands.gradient.buffer.buffer, None),
                (&state_zero.buffer.buffer, None),
                (&state_one.buffer.buffer, None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::StatefulUpdate1,
            "hephaestus-stateful-update",
            &[
                (m_buf, m_size),
                (p_buf, p_size),
                (&operands.parameter.buffer.buffer, None),
                (&operands.gradient.buffer.buffer, None),
                (&state_zero.buffer.buffer, None),
            ],
            cacheable,
        )
    };
    device.submit_pass_or_batch_retained(
        "hephaestus-stateful-update",
        [meta_binding.into_retained(), param_binding.into_retained()]
            .into_iter()
            .flatten(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[m_off, p_off]);
            pass.dispatch_workgroups(groups, 1, 1);
        },
    )
}

/// Provider-owned WGPU implementation of stateful parameter updates.
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuStatefulUpdateOps;

impl StatefulUpdateOps<WgpuDevice> for WgpuStatefulUpdateOps {
    type Dialect = Wgsl;

    fn stateful_update<Rule, T: UpdateWidth, const N: usize>(
        &self,
        device: &WgpuDevice,
        operands: StatefulUpdateOperands<'_, WgpuBuffer<T>, N>,
        parameters: <Rule as StatefulUpdateRule<Self::Dialect>>::Parameters<T>,
    ) -> Result<()>
    where
        Rule: StatefulUpdateRule<Self::Dialect>,
    {
        let ty = scalar_token::<T>()?;
        if core::any::TypeId::of::<T>() == core::any::TypeId::of::<f64>()
            && !device.supports_device_feature(DeviceFeature::ShaderF64)
        {
            return Err(HephaestusError::InvalidConfiguration {
                message: "WGPU stateful update requires the ShaderF64 device feature for f64"
                    .to_string(),
            });
        }
        dispatch::<Rule, T, _, N>(
            device,
            operands,
            &parameters,
            Rule::validate_parameters::<T>,
            ty,
        )
    }
}

/// WGSL type token for an update width, or a typed rejection.
///
/// The fused [`StatefulUpdateOps::stateful_update`] entry point is generic
/// over [`UpdateWidth`], which cannot name the dialect spelling; the token
/// crosses that bound gap as a value instead. Widths outside f32/f64 are
/// rejected here rather than silently compiled against a fallback spelling.
fn scalar_token<T: UpdateWidth>() -> Result<&'static str> {
    if core::any::TypeId::of::<T>() == core::any::TypeId::of::<f64>() {
        Ok(<f64 as DialectScalar<Wgsl>>::TYPE_TOKEN)
    } else if core::any::TypeId::of::<T>() == core::any::TypeId::of::<f32>() {
        Ok(<f32 as DialectScalar<Wgsl>>::TYPE_TOKEN)
    } else {
        Err(HephaestusError::Unsupported {
            message: format!(
                "WGPU does not support stateful updates at {}",
                core::any::type_name::<T>(),
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use hephaestus_core::{Adam, Sgd};

    use super::*;

    #[test]
    fn f32_shader_keeps_the_padded_uniform_and_f32_storage() {
        let source = shader_source::<Sgd, f32>(
            BlockWidth::DEFAULT,
            <f32 as DialectScalar<Wgsl>>::TYPE_TOKEN,
        );
        assert!(source.contains("momentum: f32,"));
        assert!(source.contains("padding_zero: f32,"));
        assert!(source.contains("array<f32>"));
        assert!(!source.contains("f64"));
    }

    #[test]
    fn f64_shader_drops_padding_and_types_storage_f64() {
        let source = shader_source::<Sgd, f64>(
            BlockWidth::DEFAULT,
            <f64 as DialectScalar<Wgsl>>::TYPE_TOKEN,
        );
        assert!(source.contains("momentum: f64,"));
        assert!(!source.contains("padding"));
        assert!(source.contains("array<f64>"));
        assert!(!source.contains("array<f32>"));
    }

    #[test]
    fn f64_adam_selects_the_double_literal_body() {
        let source = shader_source::<Adam, f64>(
            BlockWidth::DEFAULT,
            <f64 as DialectScalar<Wgsl>>::TYPE_TOKEN,
        );
        assert!(source.contains("(1.0 - parameters.beta_one)"));
        assert!(!source.contains("1.0f"));
        let source_f32 = shader_source::<Adam, f32>(
            BlockWidth::DEFAULT,
            <f32 as DialectScalar<Wgsl>>::TYPE_TOKEN,
        );
        assert!(source_f32.contains("(1.0f - parameters.beta_one)"));
    }
}
