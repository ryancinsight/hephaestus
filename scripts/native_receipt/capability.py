"""Optional F64 capability observations, never a release admission policy."""
import re

from .adapter import check, verify_adapter

F64_CAPABILITY = {
    "dense_vector_contracts::wgpu_satisfies_the_dense_vector_contract_f64": "skipping WGPU f64 dense-vector conformance: ShaderF64 unavailable",
    "dot_contracts::wgpu_satisfies_the_dot_contract_f64": "skipping WGPU f64 dot conformance: ShaderF64 unavailable",
    "retained_reduction_contracts::wgpu_satisfies_the_retained_reduction_contract_f64": "skipping WGPU f64 retained-reduction conformance: ShaderF64 unavailable",
}


def legacy_observations(expected, notices):
    """No notice did not prove numerics: old helpers could return on .ok()?."""
    unavailable = [name for name in expected if name in notices]
    return {
        "reported_unavailable_cases": unavailable,
        "reported_unavailable_count": len(unavailable),
        "no_unavailable_notice_cases": [name for name in expected if name in F64_CAPABILITY and name not in notices],
        "numeric_execution_verified_by_trace": False,
    }


def typed_case(markers, pos, name, backend, acquired_adapter):
    """One newly instrumented test; exact acquisition plus terminal result."""
    check(name in F64_CAPABILITY and pos + 1 < len(markers), "missing typed F64 capability evidence")
    prefix = f"wgpu-contract f64 {name} "
    first = markers[pos]
    check(not first.startswith(prefix + "acquisition_error"), "F64 capability acquisition failed")
    hit = re.fullmatch(re.escape(prefix) + r"acquired advertised=(true|false) enabled=(true|false) adapter=AdapterInfo \{ (.+) \}", first)
    check(hit is not None, "missing typed F64 adapter/feature identity")
    adapter = verify_adapter(hit[3], backend)
    check(adapter == acquired_adapter, "F64 case acquired a different adapter")
    advertised, enabled = (hit[1] == "true", hit[2] == "true")
    check(advertised == enabled, "F64 adapter advertisement and enabled feature disagree")
    result = "numeric_complete" if enabled else "feature_unavailable"
    check(markers[pos+1] == prefix + result, "wrong or missing typed F64 terminal result")
    return {"adapter": adapter, "shader_f64_advertised": advertised, "shader_f64_enabled": enabled, "result": result}


def typed_observations(expected, cases):
    check(set(cases) == set(expected) & set(F64_CAPABILITY), "missing or extra typed F64 case")
    return {
        "cases": cases,
        "numeric_completion_cases": [name for name in expected if name in cases and cases[name]["result"] == "numeric_complete"],
        "reported_unavailable_cases": [name for name in expected if name in cases and cases[name]["result"] == "feature_unavailable"],
    }
