use hephaestus_core::{BlockWidth, DialectScalar, UnaryExpr, Wgsl};

/// 16-byte uniform for contiguous 1D elementwise fast-path kernels.
#[repr(C)]
#[derive(Clone, Copy, eunomia::Pod, eunomia::Zeroable)]
pub(crate) struct ContigMeta {
    pub(crate) len: u32,
    pub(crate) _pad: [u32; 3],
}

const WGSL_CONTIG_META: &str = r"struct ContigMeta {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
";

pub(crate) fn contig_unary_shader<T: DialectScalar<Wgsl>, Op: UnaryExpr<Wgsl>>(
    width: BlockWidth,
) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> cmeta: ContigMeta;
@group(0) @binding(1) var<storage, read> a: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let g = wid.y * nwg.x + wid.x;
    let max_g = cmeta.len / {wg}u + select(0u, 1u, (cmeta.len % {wg}u) != 0u);
    if (g >= max_g) {{ return; }}
    let i = g * {wg}u + lid.x;
    if (i >= cmeta.len) {{ return; }}
    let x = a[i];
    out[i] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_CONTIG_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        expr = <Op as UnaryExpr<Wgsl>>::EXPR,
    )
}

pub(crate) fn contig_binary_shader<T: DialectScalar<Wgsl>>(
    width: BlockWidth,
    expr: &str,
) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> cmeta: ContigMeta;
@group(0) @binding(1) var<storage, read> a: array<{ty}>;
@group(0) @binding(2) var<storage, read> b: array<{ty}>;
@group(0) @binding(3) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let g = wid.y * nwg.x + wid.x;
    let max_g = cmeta.len / {wg}u + select(0u, 1u, (cmeta.len % {wg}u) != 0u);
    if (g >= max_g) {{ return; }}
    let i = g * {wg}u + lid.x;
    if (i >= cmeta.len) {{ return; }}
    let lhs = a[i];
    let rhs = b[i];
    out[i] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_CONTIG_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        expr = expr,
    )
}

pub(crate) fn contig_scalar_shader<
    T: DialectScalar<Wgsl>,
    Op: hephaestus_core::BinaryExpr<Wgsl>,
>(
    width: BlockWidth,
) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> cmeta: ContigMeta;
@group(0) @binding(1) var<storage, read> a: array<{ty}>;
@group(0) @binding(2) var<uniform> scalar: {ty};
@group(0) @binding(3) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let g = wid.y * nwg.x + wid.x;
    let max_g = cmeta.len / {wg}u + select(0u, 1u, (cmeta.len % {wg}u) != 0u);
    if (g >= max_g) {{ return; }}
    let i = g * {wg}u + lid.x;
    if (i >= cmeta.len) {{ return; }}
    let lhs = a[i];
    let rhs = scalar;
    out[i] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_CONTIG_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        expr = <Op as hephaestus_core::BinaryExpr<Wgsl>>::EXPR,
    )
}

pub(crate) fn unary_shader<T: DialectScalar<Wgsl>, Op: UnaryExpr<Wgsl>>(
    width: BlockWidth,
) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> lmeta: Meta;
@group(0) @binding(1) var<storage, read> a: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let g = wid.y * nwg.x + wid.x;
    let max_g = lmeta.offsets.w / {wg}u + select(0u, 1u, (lmeta.offsets.w % {wg}u) != 0u);
    if (g >= max_g) {{ return; }}
    let i = g * {wg}u + lid.x;
    if (i >= lmeta.offsets.w) {{ return; }}
{decode}    let x = a[u32(a_off)];
    out[u32(o_off)] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        meta = crate::application::strided::WGSL_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        decode = crate::application::strided::WGSL_DECODE,
        expr = <Op as UnaryExpr<Wgsl>>::EXPR,
    )
}

pub(crate) fn binary_shader<T: DialectScalar<Wgsl>>(width: BlockWidth, expr: &str) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> lmeta: Meta;
@group(0) @binding(1) var<storage, read> a: array<{ty}>;
@group(0) @binding(2) var<storage, read> b: array<{ty}>;
@group(0) @binding(3) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let g = wid.y * nwg.x + wid.x;
    let max_g = lmeta.offsets.w / {wg}u + select(0u, 1u, (lmeta.offsets.w % {wg}u) != 0u);
    if (g >= max_g) {{ return; }}
    let i = g * {wg}u + lid.x;
    if (i >= lmeta.offsets.w) {{ return; }}
{decode}    let lhs = a[u32(a_off)];
    let rhs = b[u32(b_off)];
    out[u32(o_off)] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        meta = crate::application::strided::WGSL_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        decode = crate::application::strided::WGSL_DECODE,
        expr = expr,
    )
}

pub(crate) fn contig_binary_inplace_shader<T: DialectScalar<Wgsl>>(
    width: BlockWidth,
    expr: &str,
) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> cmeta: ContigMeta;
@group(0) @binding(1) var<storage, read> b: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> dst: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let g = wid.y * nwg.x + wid.x;
    let max_g = cmeta.len / {wg}u + select(0u, 1u, (cmeta.len % {wg}u) != 0u);
    if (g >= max_g) {{ return; }}
    let i = g * {wg}u + lid.x;
    if (i >= cmeta.len) {{ return; }}
    let lhs = dst[i];
    let rhs = b[i];
    dst[i] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_CONTIG_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        expr = expr,
    )
}

pub(crate) fn binary_inplace_shader<T: DialectScalar<Wgsl>>(
    width: BlockWidth,
    expr: &str,
) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> lmeta: Meta;
@group(0) @binding(1) var<storage, read> b: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> dst: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let g = wid.y * nwg.x + wid.x;
    let max_g = lmeta.offsets.w / {wg}u + select(0u, 1u, (lmeta.offsets.w % {wg}u) != 0u);
    if (g >= max_g) {{ return; }}
    let i = g * {wg}u + lid.x;
    if (i >= lmeta.offsets.w) {{ return; }}
{decode}    let lhs = dst[u32(o_off)];
    let rhs = b[u32(a_off)];
    dst[u32(o_off)] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        meta = crate::application::strided::WGSL_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        decode = crate::application::strided::WGSL_DECODE,
        expr = expr,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::elementwise_seam::scalar::scalar_shader;
    use hephaestus_core::{AddOp, IdentityOp};

    #[test]
    fn f16_elementwise_seam_shaders_emit_prelude_and_2d_grid_indexing() {
        for source in [
            unary_shader::<eunomia::F16, IdentityOp>(BlockWidth::DEFAULT),
            binary_shader::<eunomia::F16>(BlockWidth::DEFAULT, "lhs + rhs"),
            scalar_shader::<eunomia::F16, AddOp>(BlockWidth::DEFAULT),
            contig_binary_inplace_shader::<eunomia::F16>(BlockWidth::DEFAULT, "lhs + rhs"),
            binary_inplace_shader::<eunomia::F16>(BlockWidth::DEFAULT, "lhs + rhs"),
        ] {
            assert!(source.starts_with("enable f16;"), "{source}");
            assert!(source.contains("@builtin(num_workgroups)"), "{source}");
            assert!(source.contains("wid.y * nwg.x + wid.x"), "{source}");
            assert!(source.contains("if (g >= max_g)"), "{source}");
        }
    }
}
