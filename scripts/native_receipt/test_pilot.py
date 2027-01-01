"""Synthetic negative controls; no actual native/registry/receipt authority."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

from .inventory import ReviewedListing, parse_listing
from .trace import AGGREGATE, ISOLATED, MODES, PHASES, F64_CAPABILITY, parse_inventory, pilot_mode, pilot_isolated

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
HEADER = "Nextest run ID 12345678-1234-4abc-8def-123456789abc with nextest profile: default"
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


def fixture(mode, *, typed=False):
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
    lines = [HEADER, f"Starting {total} tests across {len(policy.binaries)} binaries ({skipped} tests skipped)"]
    for i,(binary,test) in enumerate(outer,1):
        duration = "1.000" if i == 1 else "0.001"
        lines.append(f"PASS [  {duration}s] ({i}/{total}) {binary} {test}")
        if i != 1: continue
        lines.extend(("stdout ───","running 1 test",f"test {test} ... ok",
                      f"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; {skipped} filtered out; finished in 0.99s",
                      "stderr ───","wgpu-contract device begin",f"wgpu-contract device end elapsed_ms=1 adapter=Some({adapter})"))
        for j,name in enumerate(names,1):
            lines.append(f"wgpu-contract {j}/{count} begin {name}")
            if default and name == "contract::qr_accumulated_q_matches_host_reference":
                lines.extend(phases(adapter))
            if name in F64_CAPABILITY:
                if typed:
                    supported = backend == "Vulkan"
                    lines.append(f"wgpu-contract f64 {name} acquired advertised={str(supported).lower()} enabled={str(supported).lower()} adapter={adapter}")
                    result = "numeric_complete" if supported else "feature_unavailable"
                    lines.append(f"wgpu-contract f64 {name} {result}")
                elif backend == "Metal":
                    lines.append(F64_CAPABILITY[name])
            elapsed = 20 if default and name == "contract::qr_accumulated_q_matches_host_reference" else 1
            lines.append(f"wgpu-contract {j}/{count} end {name} elapsed_ms={elapsed} failed=false")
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
                self.assertEqual(result["raw_trace_sha256"],hashlib.sha256(raw).hexdigest())
                expected = [name for name in parse_inventory(REGISTRATION,default_features=MODES[mode][1])
                            if name in F64_CAPABILITY]
                observations = result["optional_f64_capability"]
                self.assertEqual(observations["reported_unavailable_cases"], expected if mode.startswith("metal") else [])
                self.assertEqual(observations["reported_unavailable_count"], 3 if mode.startswith("metal") else 0)
                self.assertEqual(observations["no_unavailable_notice_cases"], [] if mode.startswith("metal") else expected)
                self.assertIs(observations["numeric_execution_verified_by_trace"],False)

    def test_optional_f64_notice_scope(self):
        raw,listing,policy,packages = fixture("metal-default")
        name, notice = next(iter(F64_CAPABILITY.items()))
        marker = notice.encode()
        for invalid in (
            raw.replace(marker,marker+b"\n"+marker,1),
            raw.replace(marker,b"skipping WGPU f64 unknown conformance: ShaderF64 unavailable",1),
            raw.replace(marker,b"",1).replace(b"wgpu-contract device begin",b"wgpu-contract device begin\n"+marker,1),
        ):
            with self.assertRaises(ValueError):
                pilot_mode(invalid,encode(listing),"metal-default",REGISTRATION,policy,packages)
        # Missing negative evidence changes the observation, not the reported
        # registered-case completion or any positive numeric claim. Future
        # independently reviewed capability policy must reject where required.
        without = raw.replace(marker+b"\n",b"",1)
        both = pilot_mode(without,encode(listing),"metal-default",REGISTRATION,policy,packages)
        observations = both["optional_f64_capability"]
        self.assertEqual(both["case_count"],241)
        self.assertEqual(observations["reported_unavailable_count"],2)
        self.assertEqual(observations["no_unavailable_notice_cases"],[name])
        self.assertIs(observations["numeric_execution_verified_by_trace"],False)
        self.assertEqual(both["raw_trace_sha256"],hashlib.sha256(without).hexdigest())

    def test_typed_capability_evidence(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                raw,listing,policy,packages=fixture(mode,typed=True)
                result=pilot_mode(raw,encode(listing),mode,REGISTRATION,policy,packages,typed_f64=True)
                cap=result["optional_f64_capability"]
                expected=list(F64_CAPABILITY)
                self.assertEqual(cap["numeric_completion_cases"],expected if mode=="wgpu-default" else [])
                self.assertEqual(cap["reported_unavailable_cases"],[] if mode=="wgpu-default" else expected)
                self.assertEqual(result["raw_trace_sha256"],hashlib.sha256(raw).hexdigest())
                name=next(iter(F64_CAPABILITY))
                prefix=f"wgpu-contract f64 {name} ".encode()
                lines=raw.splitlines()
                pos=next(i for i,line in enumerate(lines) if line.startswith(prefix+b"acquired"))
                for mutation in (
                    lines[:pos]+lines[pos+2:],
                    lines[:pos]+[prefix+b"acquisition_error kind=DeviceUnavailable"]+lines[pos+2:],
                    lines[:pos]+[lines[pos].replace(b"advertised=true",b"advertised=false").replace(
                        b"advertised=false",b"advertised=unknown")]+lines[pos+1:],
                    lines[:pos]+[lines[pos].replace(b"enabled=true",b"enabled=false") if mode=="wgpu-default" else lines[pos].replace(b"enabled=false",b"enabled=true")]+lines[pos+1:],
                    lines[:pos]+[lines[pos],prefix+b"feature_unavailable" if mode=="wgpu-default" else prefix+b"numeric_complete"]+lines[pos+2:],
                    lines[:pos]+[lines[pos],lines[pos+1],lines[pos+1]]+lines[pos+2:],
                    lines[:pos]+[lines[pos].replace(b'vendor: 65541',b'vendor: 1').replace(b'vendor: 0',b'vendor: 1')]+lines[pos+1:],
                ):
                    with self.assertRaises(ValueError):
                        pilot_mode(b"\n".join(mutation),encode(listing),mode,REGISTRATION,policy,packages,typed_f64=True)
                legacy,*_=fixture(mode)
                with self.assertRaises(ValueError):
                    pilot_mode(legacy,encode(listing),mode,REGISTRATION,policy,packages,typed_f64=True)
                with self.assertRaises(ValueError):
                    pilot_mode(raw,encode(listing),mode,REGISTRATION,policy,packages)

    def test_trace_mutations(self):
        raw, listing, policy, packages = fixture("wgpu-default")
        mutations = (
            (b"adapter=Some(",b"adapter=None("),
            (b"device_type: Cpu",b"device_type: DiscreteGpu"),
            (b"backend: Vulkan",b"backend: Metal"),
            (b"1/241 begin contract::upload_download_round_trips_values", b"1/241 begin contract::substitute"),
            (b"failed=false",b"failed=true"),
            (b"PASS [  1.000s] (1/203)",b"PASS [  60.000s] (1/203)"),
            (b"PASS [  0.001s] (2/203)",b"PASS [  0.001s] (1/203)"),
            (b"203 passed, 5 skipped",b"203 passed, 4 skipped"),
            (b"qr-q 2048x129 end host-q",b"qr-q 2048x129 end factor"),
            (b"241 cases in 0.75 s",b"241 cases in 1.75 s"),
            (b"synthetic_case_final",b"substituted_case_final"),
            (b"\nSummary ",b"\nTIMEOUT [60s]\nSummary "),
            (b"\nSummary ",b"\nSummary malformed\nSummary "),
            (HEADER.encode(), b""),
            (HEADER.encode(), HEADER.encode()+b"\n"+HEADER.encode()),
            (b"nextest profile: default",b"nextest profile: unbounded"),
            (b"203 passed, 5 skipped",b"203 passed (999 slow), 5 skipped"),
            (b"PASS [  0.001s] (2/203)",b"TRY 1 FAIL invented\nPASS [  0.001s] (2/203)"),
            (b"203 passed, 5 skipped",b"203 passed, 5 skipped\nABORTED unexpectedly"),
            (b"wgpu-contract device begin",b"wgpu-contract device begin\nTRY 1 FAIL fabricated"),
            (b"wgpu-contract device begin",b"wgpu-contract device begin\nABORTED unexpectedly"),
            (b"wgpu-contract device begin",b"wgpu-contract device begin\nskipping WGPU f64 dot conformance: ShaderF64 unavailable"),
            (b"finished in 0.99s", b"finished in 600.00s"),
            (b"5 filtered out", b"999 filtered out"),
            (b"Summary [  5.000s]", b"Summary [  0.001s]"),
            (b"across 2 binaries (5 tests skipped)", b"across 999 binaries (999 tests skipped)"),
            (b"wgpu-contract device begin", b"wgpu-contract device begin\nwgpu-contract\tdevice begin"),
            (b"device end elapsed_ms=1", b"device end elapsed_ms=900000"),
            (b"end contract::upload_download_round_trips_values elapsed_ms=1",
             b"end contract::upload_download_round_trips_values elapsed_ms=900000"),
            (b"70x35 end host-q elapsed_ms=1", b"70x35 end host-q elapsed_ms=900000"),
            (b"70x35 end host-q elapsed_ms=1", b"70x35 end host-q elapsed_ms=20"),
        )
        for source,target in mutations:
            with self.subTest(mutation=target):
                self.assertIn(source,raw)
                with self.assertRaises(ValueError):
                    pilot_mode(raw.replace(source,target,1),encode(listing),"wgpu-default",REGISTRATION,policy,packages)

    def test_ordering_and_qr_binding(self):
        raw,listing,policy,packages=fixture("wgpu-default")
        lines=raw.splitlines()
        start=next(i for i,line in enumerate(lines) if line.startswith(b"Starting "))
        summary=next(i for i,line in enumerate(lines) if line.startswith(b"Summary "))
        first=next(i for i,line in enumerate(lines) if line.startswith(b"PASS "))
        last=next(i for i,line in enumerate(lines) if line.startswith(b"accumulated Q adapter="))
        begin=next(i for i,line in enumerate(lines) if b"1/241 begin " in line)
        for index,insert in ((start,first+2),(summary,first)):
            changed=lines.copy()
            item=changed.pop(index)
            changed.insert(insert,item)
            with self.assertRaises(ValueError):
                pilot_mode(b"\n".join(changed),encode(listing),"wgpu-default",REGISTRATION,policy,packages)
        changed=lines[:last]+lines[last+21:]
        changed[begin+1:begin+1]=lines[last:last+21]
        with self.assertRaises(ValueError):
            pilot_mode(b"\n".join(changed),encode(listing),"wgpu-default",REGISTRATION,policy,packages)

    def test_slow_consistency(self):
        raw,listing,policy,packages=fixture("wgpu-default")
        outer=b"hephaestus-wgpu synthetic_case_0"
        ordinary=b"PASS [  0.001s] (2/203) "+outer
        slow=b"SLOW [> 30.000s] ("+"────".encode()+b") "+outer
        long=b"PASS [  30.100s] (2/203) "+outer
        valid=raw.replace(ordinary,slow+b"\n"+long).replace(b"Summary [  5.000s]",b"Summary [ 35.100s]").replace(
            b"203 passed, 5 skipped", b"203 passed (1 slow), 5 skipped")
        self.assertEqual(pilot_mode(valid,encode(listing),"wgpu-default",REGISTRATION,policy,packages)["case_count"],241)
        for invalid in (
            valid.replace(slow+b"\n",b""), valid.replace(long,ordinary),
            valid.replace(slow,slow+b"\n"+slow),
            valid.replace(slow+b"\n"+long,long+b"\n"+slow),
            valid.replace(slow+b"\n",b"").replace(b"PASS [  1.000s] (1/203)",slow+b"\nPASS [  1.000s] (1/203)"),
            valid.replace(slow,slow.replace(outer,b"hephaestus-wgpu nonexistent")),
            valid.replace(b"(1 slow)",b"(999 slow)"),
            valid.replace(b"> 30.000s",b"> 29.000s"),
        ):
            with self.assertRaises(ValueError):
                pilot_mode(invalid,encode(listing),"wgpu-default",REGISTRATION,policy,packages)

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
        lines=[HEADER,"Starting 1 test across 1 binary (33 tests skipped)",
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
        for extra in (b"wgpu-contract 1/241 end forged elapsed_ms=999999 failed=true",
                      b"wgpu-contract\tdevice begin", b"[contract summary] 241 cases"):
            with self.assertRaises(ValueError):
                pilot_isolated(data.replace(
                    b"accumulated Q adapter=",extra+b"\naccumulated Q adapter=",1),
                    encode(obj),"Vulkan",policy,packages)
        with self.assertRaises(ValueError):
            pilot_isolated(data.replace(b"70x35 end host-q elapsed_ms=1",
                b"70x35 end host-q elapsed_ms=900000"),encode(obj),"Vulkan",policy,packages)


if __name__ == "__main__":
    unittest.main()
