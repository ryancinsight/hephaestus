"""Reviewed strict wgpu-types 30.0.2 AdapterInfo schema for draft evidence.

This is the same parser previously reviewed for the held #709 receipt design;
future release integration must consume this helper, not a second deployed parser.
"""
import re

QUOTED = r'"(?:[^"\\\x00-\x1f]|\\(?:["\\nrt0]|u\{[0-9a-f]{1,6}\}))*"'
ADAPTER_FIELDS = re.compile(
    rf"name: (?P<name>{QUOTED}), vendor: (?P<vendor>[0-9]+), device: (?P<device>[0-9]+), "
    rf"device_type: (?P<device_type>[A-Za-z]+), device_pci_bus_id: (?P<pci>{QUOTED}), "
    rf"driver: (?P<driver>{QUOTED}), driver_info: (?P<driver_info>{QUOTED}), "
    r"backend: (?P<backend>[A-Za-z]+), subgroup_min_size: (?P<min>[0-9]+), "
    r"subgroup_max_size: (?P<max>[0-9]+), transient_saves_memory: (?P<transient>None|Some\((?:true|false)\)), "
    r"limit_bucket: None"
)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def rust_debug_string(text: str) -> str:
    check(re.fullmatch(QUOTED, text) is not None, "invalid quoted adapter field")
    escapes = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t", "0": "\0"}

    def unescape(match: re.Match[str]) -> str:
        value = match[1]
        if value.startswith("u{"):
            scalar = int(value[2:-1], 16)
            check(scalar <= 0x10FFFF and not 0xD800 <= scalar <= 0xDFFF,
                  "invalid Unicode scalar in adapter field")
            return chr(scalar)
        return escapes[value]

    return re.sub(r'\\(["\\nrt0]|u\{[0-9a-f]{1,6}\})', unescape, text[1:-1])


def verify_adapter(text: str, backend: str) -> dict:
    check(backend in {"Vulkan", "Metal"}, "unsupported required backend")
    fields = ADAPTER_FIELDS.fullmatch(text)
    check(fields is not None, "malformed or unsupported AdapterInfo schema")
    result = fields.groupdict()
    for name in ("name", "pci", "driver", "driver_info"):
        result[name] = rust_debug_string(result[name])
    for name in ("vendor", "device", "min", "max"):
        result[name] = int(result[name])
        check(0 <= result[name] <= 2**32 - 1, "adapter integer outside Rust u32")
    result["transient"] = {"None": None, "Some(true)": True, "Some(false)": False}[result["transient"]]
    result["limit_bucket"] = None
    check(0 < result["min"] <= result["max"], "invalid adapter subgroup bounds")
    check(result["backend"] == backend, "wrong actual adapter backend")
    if backend == "Vulkan":
        check(result["device_type"] == "Cpu" and result["driver"] == "llvmpipe"
              and result["name"].startswith("llvmpipe (")
              and result["driver_info"].startswith("Mesa "),
              "required Mesa llvmpipe software Vulkan adapter not proven")
    else:
        check(result["device_type"] in {"IntegratedGpu", "DiscreteGpu", "VirtualGpu"}
              and bool(result["name"]), "required native Metal GPU adapter not proven")
    return result


def parse_adapter(text: str, backend: str) -> dict:
    prefix = "AdapterInfo { "
    suffix = " }"
    check(text.startswith(prefix) and text.endswith(suffix), "invalid AdapterInfo wrapper")
    return verify_adapter(text[len(prefix):-len(suffix)], backend)
