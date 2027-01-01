"""Synthetic negative controls; no actual native/registry/receipt authority."""
import copy
import json
from pathlib import Path
import unittest

from .inventory import ReviewedListing, parse_listing
from .trace import AGGREGATE, ISOLATED, MODES, PHASES, parse_inventory, pilot_mode, pilot_isolated

REGISTRATION = (Path(__file__).resolve().parents[2] /
                "crates/hephaestus-wgpu/tests/contract_case_registry.rs").read_text()
CPU = ('AdapterInfo { name: "llvmpipe (LLVM 20.1.2, 256 bits)", vendor: 65541, device: 0, '
       'device_type: Cpu, device_pci_bus_id: "", driver: "llvmpipe", driver_info: "Mesa 25.2.8", '
       'backend: Vulkan, subgroup_min_size: 8, subgroup_max_size: 8, '
       'transient_saves_memory: Some(false), limit_bucket: None }')
METAL = ('AdapterInfo { name: "Apple Paravirtual device", vendor: 0, device: 0, '
         'device_type: IntegratedGpu, device_pci_bus_id: "", driver: "", driver_info: "", '
         'backend: Metal, subgroup_min_size: 4, subgroup_max_size: 64, '
         'transient_saves_memory: Some(true), limit_bucket: None }')
PKG = "hephaestus-wgpu"
METAL_PKG = "hephaestus-metal"
PACKAGE_IDS = {p: f"path+file:///synthetic/{p}#0.0.0" for p in (PKG,METAL_PKG)}


def encode(obj):
    return json.dumps(obj).encode()


def fixture_listing(cases, packages):
    bundles = {}
    binaries = []
    for binary, name, ignored, reason in cases:
        owner = binary.split("::")[0]
        if binary not in bundles:
            bundles[binary] = {"binary-id": binary, "package-name": owner, "package-id": packages[owner],
                               "build-platform": "target", "kind": "test", "status": "listed", "testcases": {}}
            binaries.append((binary,owner,"test","listed"))
        bundles[binary]["testcases"][name] = {"kind":"test", "ignored":ignored, "filter-match":
            {"status":"matches"} if not reason else {"status":"mismatch","reason":reason}}
    return ({"rust-build-meta": {}, "test-count":len(cases), "rust-suites":bundles},
            ReviewedListing(tuple(sorted(binaries)),tuple(sorted(cases))))


def phases(adapter):
    lines = [f"accumulated Q adapter=Some({adapter})"]
    for shape in ("70x35","2048x129"):
        for phase in PHASES:
            lines.extend((f"wgpu-contract qr-q {shape} begin {phase}",f"wgpu-contract qr-q {shape} end {phase} elapsed_ms=1"))
    return lines


def fixture(mode):
    backend, default, count, total, skipped = MODES[mode]
    adapter = CPU if backend == "Vulkan" else METAL
    names = parse_inventory(REGISTRATION, default_features=default)
    assert len(names) == count
    outer = [AGGREGATE] + [(PKG, f"synthetic_case_{i}") for i in range(total-2)]
    other_owner = METAL_PKG if mode == "metal-default" else PKG
    outer.append((other_owner,"synthetic_case_final"))
    skipped_names = [(AGGREGATE[0], f"synthetic_ignored_{i}") for i in range(skipped)]
    cases = [(*test, False, "") for test in outer] + [(*test, True, "ignored") for test in skipped_names]
    packages = {p:PACKAGE_IDS[p] for p in {PKG,other_owner}}
    listing, policy = fixture_listing(cases,packages)
    lines = ["Nextest run ID synthetic", f"Starting {total} tests across 2 binaries"]
    for i,(binary,test) in enumerate(outer,1):
        lines.append(f"PASS [  1.000s] ({i}/{total}) {binary} {test}")
        if i != 1: continue
        lines.extend(("stdout ───","running 1 test",f"test {test} ... ok",
                      "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 33 filtered out; finished in 0.99s",
                      "stderr ───","wgpu-contract device begin",f"wgpu-contract device end elapsed_ms=1 adapter=Some({adapter})"))
        for j,name in enumerate(names,1):
            lines.append(f"wgpu-contract {j}/{count} begin {name}")
            if default and name == "contract::qr_accumulated_q_matches_host_reference":
                lines.extend(phases(adapter))
            lines.append(f"wgpu-contract {j}/{count} end {name} elapsed_ms=1 failed=false")
        lines.append(f"[contract summary] {count} cases in 0.75 s; top 10 slowest:")
        lines.extend(f"1.0 ms {name}" for name in names[:10])
        lines.append("")
    lines.append(f"Summary [  5.000s] {total} tests run: {total} passed, {skipped} skipped")
    return "\n".join(lines).encode(),listing,policy,packages


class Pilot(unittest.TestCase):
    def test_modes(self):
        for mode,(_,_,count,_,_) in MODES.items():
            with self.subTest(mode=mode):
                raw, listing, policy, packages = fixture(mode)
                result = pilot_mode(raw,encode(listing),mode,REGISTRATION,policy,packages)
                self.assertEqual(result["case_count"],count)
                self.assertEqual(result["aggregate_seconds"],1)

    def test_trace_mutations(self):
        raw, listing, policy, packages = fixture("wgpu-default")
        mutations = (
            (b"adapter=Some(",b"adapter=None("),
            (b"device_type: Cpu",b"device_type: DiscreteGpu"),
            (b"backend: Vulkan",b"backend: Metal"),
            (b"1/241 begin contract::upload_download_round_trips_values", b"1/241 begin contract::substitute"),
            (b"failed=false",b"failed=true"),
            (b"PASS [  1.000s] (1/203)",b"PASS [  60.000s] (1/203)"),
            (b"PASS [  1.000s] (2/203)",b"PASS [  1.000s] (1/203)"),
            (b"203 passed, 5 skipped",b"203 passed, 4 skipped"),
            (b"qr-q 2048x129 end host-q",b"qr-q 2048x129 end factor"),
            (b"241 cases in 0.75 s",b"241 cases in 1.75 s"),
            (b"synthetic_case_final",b"substituted_case_final"),
            (b"\nSummary ",b"\nTIMEOUT [60s]\nSummary "),
            (b"\nSummary ",b"\nSummary malformed\nSummary "),
        )
        for source,target in mutations:
            with self.subTest(mutation=target):
                self.assertIn(source,raw)
                with self.assertRaises(ValueError):
                    pilot_mode(raw.replace(source,target,1),encode(listing),"wgpu-default",REGISTRATION,policy,packages)

    def test_wrong_list(self):
        raw,obj,policy,packages = fixture("wgpu-default")
        def wrong_case(change):
            modified=copy.deepcopy(obj)
            sample=modified["rust-suites"][AGGREGATE[0]]["testcases"]["synthetic_ignored_0"]
            sample.update(change)
            return modified
        foreign=copy.deepcopy(obj)
        foreign["rust-suites"][PKG]["package-id"]="foreign"
        cases=copy.deepcopy(obj)
        cases["rust-suites"][AGGREGATE[0]]["testcases"]["alternate"] = cases["rust-suites"][AGGREGATE[0]]["testcases"].pop("synthetic_ignored_0")
        for bad in (wrong_case({"ignored":False}),wrong_case({"filter-match":{"status":"matches"}}),foreign,cases):
            with self.assertRaises(ValueError):
                pilot_mode(raw,encode(bad),"wgpu-default",REGISTRATION,policy,packages)
        for malformed in (b'{"test-count":1,"test-count":2}',b'{"test-count":1e999}',b'{"test-count":NaN}'):
            with self.assertRaises(ValueError):
                parse_listing(malformed,policy,packages)
        with self.assertRaises(ValueError):
            parse_listing(encode(obj),None,packages)

    def test_isolated(self):
        packages={PKG:PACKAGE_IDS[PKG]}
        cases=[(*ISOLATED,True,"")]+[(ISOLATED[0],f"synthetic_{i}",False,"ignored") for i in range(33)]
        obj,policy=fixture_listing(cases,packages)
        lines=["Starting 1 test across 1 binary",
               f"PASS [  1.000s] (1/1) {ISOLATED[0]} {ISOLATED[1]}",
               "stdout ───","running 1 test",f"test {ISOLATED[1]} ... ok",
               "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 33 filtered out; finished in 0.99s",
               "stderr ───",*phases(CPU),"────────","Summary [ 1.000s] 1 test run: 1 passed, 33 skipped"]
        data="\n".join(lines).encode()
        self.assertEqual(pilot_isolated(data,encode(obj),"Vulkan",policy,packages)["seconds"],1)
        with self.assertRaises(ValueError):
            pilot_isolated(data.replace(b"33 skipped",b"32 skipped"),encode(obj),"Vulkan",policy,packages)
        with self.assertRaises(ValueError):
            pilot_isolated(data,encode(obj),"Metal",policy,packages)


if __name__ == "__main__":
    unittest.main()
