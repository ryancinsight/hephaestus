"""Offline negative controls for the hosted draft qualification parser."""
import hashlib
import json
import re
from pathlib import Path
import struct
import tempfile
import unittest

from . import evidence as e
from .process import fresh, native_artifact, require_path, strict_json


class EvidenceTests(unittest.TestCase):
    def test_dedicated_draft_trigger_scope(self):
        root = Path(__file__).resolve().parents[2]
        workflow = (root / ".github/workflows/qr-portable-current-lock-diagnostic.yml").read_text()
        triggers = workflow.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
        self.assertEqual(re.findall(r"^  ([a-z_]+):", triggers, re.M), ["pull_request"])
        base = re.search(r'^    branches: \["([^"]+)"\]$', triggers, re.M).group(1)
        self.assertEqual(base, "codex/qr-four-column-portable-709")
        guard = re.search(r"^    if: (.+)$", workflow, re.M).group(1)
        conditions = guard.split(" && ")
        self.assertEqual(conditions, [
            "github.event.pull_request.base.sha == '957e1e16cd301b31088823d0917c2c7c9b561ffe'",
            "github.repository == 'ryancinsight/hephaestus'",
            "github.event.pull_request.draft",
            "github.event.pull_request.base.ref == 'codex/qr-four-column-portable-709'",
            "github.event.pull_request.head.repo.full_name == github.repository",
            "github.event.pull_request.head.ref == 'codex/qr-portable-current-lock-diagnostic-owner728-709'",
        ])
        # Evaluate the exact parsed conjunction, not a broader independent
        # model, against valid draft and retarget/owner/publication negatives.
        def admitted(event, values):
            if event != "pull_request" or values["github.event.pull_request.base.ref"] != base:
                return False
            for condition in conditions:
                if " == " not in condition:
                    if values[condition] is not True:
                        return False
                    continue
                left, right = condition.split(" == ", 1)
                expected = right[1:-1] if right.startswith("'") else values[right]
                if values[left] != expected:
                    return False
            return True

        valid = {
            "github.event.pull_request.base.sha": "957e1e16cd301b31088823d0917c2c7c9b561ffe",
            "github.repository": "ryancinsight/hephaestus",
            "github.event.pull_request.draft": True,
            "github.event.pull_request.base.ref": base,
            "github.event.pull_request.head.repo.full_name": "ryancinsight/hephaestus",
            "github.event.pull_request.head.ref": "codex/qr-portable-current-lock-diagnostic-owner728-709",
        }
        self.assertTrue(admitted("pull_request", valid))
        for key, value in [
            ("github.event.pull_request.base.sha", "0" * 40),
            ("github.event.pull_request.base.ref", "master"),
            ("github.event.pull_request.base.ref", "fix/654-qr-063-registry"),
            ("github.event.pull_request.head.ref", "fix/654-qr-063-registry"),
            ("github.event.pull_request.head.repo.full_name", "foreign/hephaestus"),
            ("github.event.pull_request.draft", False),
        ]:
            with self.subTest(key=key, value=value):
                self.assertFalse(admitted("pull_request", {**valid, key: value}))
        for event in ("push", "release", "workflow_dispatch", "schedule"):
            self.assertFalse(admitted(event, valid))
        self.assertNotIn("id-token:", workflow)
        self.assertNotIn("contents: write", workflow)
        self.assertNotIn("crates-publish", workflow)

    def test_collect_independent_cases_fail_closed(self):
        from qualify_q_tile import collect_cases
        seen = []
        def run(name):
            seen.append(name)
            if name == "paired_phases":
                raise RuntimeError("real failed performance gate")
            return {"name": name}
        result = collect_cases(run, lambda: None)
        self.assertEqual(seen, list(e.TESTS))
        self.assertEqual(result["failures"], ["paired_phases: real failed performance gate"])
        self.assertNotIn("paired_phases", result["tests"])
        self.assertIn("buffer_requests", result["tests"])
        calls = []
        def mutated():
            calls.append(True)
            if len(calls) == 2:
                raise ValueError("binary changed")
        with self.assertRaisesRegex(ValueError, "binary changed"):
            collect_cases(run, mutated)
        self.assertEqual(len(calls), 2)

    def test_backend_requirement_scope(self):
        from qualify_q_tile import require_backend_environment

        vulkan = {"HEPHAESTUS_WGPU_REQUIRE_DEVICE": "1", "WGPU_BACKEND": "vulkan"}
        metal = {"HEPHAESTUS_WGPU_REQUIRE_DEVICE": "1", "WGPU_BACKEND": "metal",
                 "HEPHAESTUS_METAL_REQUIRE_DEVICE": "1"}
        require_backend_environment("vulkan", vulkan)
        require_backend_environment("metal", metal)
        for value in ("1", "0", ""):
            with self.assertRaises(ValueError):
                require_backend_environment("vulkan", {**vulkan, "HEPHAESTUS_METAL_REQUIRE_DEVICE": value})
        for env in ({**metal, "HEPHAESTUS_METAL_REQUIRE_DEVICE": ""},
                    {**metal, "HEPHAESTUS_METAL_REQUIRE_DEVICE": "0"},
                    {**metal, "WGPU_BACKEND": "vulkan"},
                    {**metal, "HEPHAESTUS_WGPU_REQUIRE_DEVICE": "0"}):
            with self.assertRaises(ValueError):
                require_backend_environment("metal", env)
        root = Path(__file__).resolve().parents[2]
        workflow = (root / ".github/workflows/qr-portable-current-lock-diagnostic.yml").read_text()
        job_env = workflow.split("    env:\n", 1)[1].split("    steps:", 1)[0]
        self.assertNotIn("HEPHAESTUS_METAL_REQUIRE_DEVICE", job_env)
        self.assertIn('if [[ "$LANE" == metal ]]; then\n'
                      '            export HEPHAESTUS_METAL_REQUIRE_DEVICE=1\n'
                      '          else\n'
                      '            unset HEPHAESTUS_METAL_REQUIRE_DEVICE\n'
                      '          fi', workflow)

    def test_allocation_instrumentation_feature_scope(self):
        root = Path(__file__).resolve().parents[2]
        device = root / "crates/hephaestus-wgpu/src/infrastructure/device"
        module = (device / "mod.rs").read_text()
        allocation = (device / "allocation.rs").read_text()
        guard = '#[cfg(all(test, feature = "decomposition"))]'
        self.assertIn(guard + "\npub(crate) mod qualification_allocations;", module)
        self.assertEqual(len(re.findall(re.escape(guard) + r"\s+super::qualification_allocations::record", allocation)), 2)
        self.assertEqual(allocation.count("super::qualification_allocations::record"), 2)

    def test_json_duplicate_nonfinite(self):
        for bad in (b'{"k":1,"k":2}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":-Infinity}',
                    b'{"x":1e999}', b'{"x":-1e999}'):
            with self.assertRaises(ValueError):
                strict_json(bad)
        self.assertEqual(strict_json(b'{"x":1e200,"y":-1e200}'), {"x": 1e200, "y": -1e200})

    def test_exact_role_native_build_artifact(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            target, build = fresh(root / "target"), fresh(root / "build")
            host = "aarch64-apple-darwin"
            deps = build / host / "debug" / "deps"
            deps.mkdir(parents=True)
            exe = deps / "contracts-0123456789abcdef"
            exe.write_bytes(b"synthetic native artifact")
            exe.chmod(0o700)
            result = native_artifact(exe, target, build, host, "debug", "contracts")
            self.assertEqual(result["sha256"], hashlib.sha256(exe.read_bytes()).hexdigest())
            self.assertEqual(native_artifact(exe, target, build, host, "debug", "contracts"), result)
            for args in (
                (exe,target,build,"x86_64-unknown-linux-gnu","debug","contracts"),
                (exe,target,build,host,"release","contracts"),
                (exe,target,build,host,"debug","hephaestus_wgpu"),
                (exe,target,target,host,"debug","contracts"),
                (exe,target,fresh(root/"foreign-build"),host,"debug","contracts"),
            ):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    native_artifact(*args)
            wrong = target / host / "debug" / "deps" / exe.name
            wrong.parent.mkdir(parents=True)
            wrong.write_bytes(exe.read_bytes())
            wrong.chmod(0o700)
            with self.assertRaises(ValueError):
                native_artifact(wrong,target,build,host,"debug","contracts")
            nested = deps / "nested" / exe.name
            nested.parent.mkdir()
            nested.write_bytes(exe.read_bytes())
            nested.chmod(0o700)
            with self.assertRaises(ValueError):
                native_artifact(nested,target,build,host,"debug","contracts")
            alias = deps / "contracts-1111111111111111"
            alias.symlink_to(exe)
            with self.assertRaises(ValueError):
                native_artifact(alias,target,build,host,"debug","contracts")
            alias.unlink()
            os.link(exe,alias)
            with self.assertRaises(ValueError):
                native_artifact(alias,target,build,host,"debug","contracts")
            alias.unlink()
            exe.chmod(0o600)
            with self.assertRaises(ValueError):
                native_artifact(exe,target,build,host,"debug","contracts")

    def test_exact_libtest(self):
        name = "bytes_and_reconstruction"
        identity = e.TEST_PREFIX + "q_tile_same_adapter_" + name
        valid = (f"running 1 test\ntest {identity} ... ok\n"
                 "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 24 filtered out; finished in 3.14s\n")
        e.exact_libtest(valid.encode(), name)
        for bad in (valid.replace(identity, "wrong"), valid.replace("running 1", "running 0"),
                    valid + valid, valid.replace("1 passed", "0 passed")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                e.exact_libtest(bad.encode(), name)

    def test_factor_exact_bytes_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            factors = fresh(root / "factors")
            lines = []
            for m, n in sorted(e.TESTS["buffer_requests"]):
                k = min(m, n)
                data = b"HEPHQF01" + struct.pack("<5Q", m,n,m*n,k,k) + struct.pack("<I", 0x80000000)*(m*n+2*k)
                path = factors / f"factor-{m}x{n}.bin"
                path.write_bytes(data)
                lines.append(f"qr-tile shape={m}x{n} factor_sha256={hashlib.sha256(data).hexdigest()} factor_bytes={len(data)}")
            log = "\n".join(lines).encode()
            self.assertEqual(len(e.factor_receipts(factors, log, "buffer_requests")), 8)
            with self.assertRaises(ValueError):
                e.factor_receipts(factors, log + b"\n" + lines[0].replace("factor_bytes=", "factor_bytes=invalid").encode(), "buffer_requests")
            with self.assertRaises(ValueError):
                e.factor_receipts(factors, log + b"\nqr-tile shape=70x35 factor_sha256=invalid", "buffer_requests")
            self.assertEqual(len(e.factor_receipts(factors, log + b"\nqr-tile shape=70x35 phase=factor ns=1", "buffer_requests")), 8)
            with self.assertRaises(ValueError):
                e.factor_receipts(factors, log + b"\n" + log, "buffer_requests")
            path = factors / "factor-70x35.bin"
            data = path.read_bytes()
            path.write_bytes(data[:-1] + b"\x00")
            with self.assertRaises(ValueError):
                e.factor_receipts(factors, log, "buffer_requests")
            path.unlink()
            target = root / "target"
            target.write_bytes(data)
            path.symlink_to(target)
            with self.assertRaises(ValueError):
                e.factor_receipts(factors, log, "buffer_requests")
            with self.assertRaises(FileExistsError):
                fresh(factors)
            with self.assertRaises(ValueError):
                require_path(path, "file")

    def test_sample_inventory_and_threshold(self):
        rows = []
        for m,n in ((70,35),(2048,129)):
            for pair,order in enumerate(((0,1),(1,0),(1,0),(0,1))):
                for role in order:
                    for sample in range(64 if m == 70 else 1):
                        rows.append(f"qr-tile shape={m}x{n} pair={pair} role={role} sample={sample} submit_ns=100000 wait_ns={10000000 if role == 0 else 8000000} requests=0")
        data = "\n".join(rows).encode()
        self.assertEqual(len(e.samples(data)), 2)
        with self.assertRaises(ValueError):
            e.samples(data + b"\n" + rows[0].replace("requests=0", "requests=not-a-number").encode())
        with self.assertRaises(ValueError):
            e.samples(data + b"\n" + rows[0].replace("pair=0", "pair=invalid").encode())
        self.assertEqual(len(e.samples(data + b"\nqr-tile shape=70x35 cold A submit=1 wait=2 B submit=1 wait=2")), 2)
        # Zero warm storage-pool requests can be legitimate. The exact same
        # count is required across every role and sample of a shape.
        self.assertEqual(e.samples(data)["70x35"]["storage_pool_requests"], 0)
        self.assertEqual(e.samples(data.replace(b"requests=0", b"requests=7"))["2048x129"]["storage_pool_requests"], 7)
        differing_roles = "\n".join(row.replace("requests=0", "requests=999")
                                   if "role=1 " in row else row for row in rows)
        for mutant in (differing_roles.encode(), data.replace(b"requests=0", b"requests=9", 1),
                       data.replace(b"requests=0", b"requests=1", 519)):
            with self.assertRaises(ValueError):
                e.samples(mutant)
        with self.assertRaises(ValueError):
            e.samples("\n".join(rows[:-1]).encode())
        # Both per-shape orders remain intact, but the real harness finishes
        # one shape before beginning the next.
        interleaved = rows[:1] + rows[512:513] + rows[1:512] + rows[513:]
        with self.assertRaises(ValueError):
            e.samples("\n".join(interleaved).encode())
        with self.assertRaises(ValueError):
            e.samples(data.replace(b"wait_ns=8000000", b"wait_ns=10500000"))

    def test_boundary_paired_phases(self):
        rows = [f"qr-tile shape={m}x{n} pair={pair} role={role} sample={sample} submit_ns=100000 wait_ns=10000000 requests=0"
                for n in (9, 35) for m in (255, 256, 257)
                for pair, order in enumerate(((0, 1), (1, 0), (1, 0), (0, 1)))
                for role in order for sample in range(16)]
        raw = "\n".join(rows).encode()
        data = e.samples(raw, "boundary_paired_phases")
        self.assertEqual(list(data), ["255x9", "256x9", "257x9", "255x35", "256x35", "257x35"])
        self.assertTrue(all(len(v["samples"]) == 128 for v in data.values()))
        with self.assertRaises(ValueError):
            e.samples(raw)
        with self.assertRaises(ValueError):
            e.samples(raw.replace(b"shape=257x9", b"shape=256x9"), "boundary_paired_phases")
        bad = "\n".join(row.replace("wait_ns=10000000", "wait_ns=10600000")
                         if "shape=257x9" in row and "role=1 " in row else row for row in rows)
        with self.assertRaises(ValueError):
            e.samples(bad.encode(), "boundary_paired_phases")

    def test_native_buffer_requests(self):
        rows = [f"qr-tile shape={m}x{n} warm-buffer-requests order=[{a}, {b}] A=BufferRequests {{ count: 3, bytes: {4*m*m+4*m*n+8*n} }} B=BufferRequests {{ count: 3, bytes: {4*m*m+4*m*n+8*n} }}"
                for m,n in ((70,35),(2048,129),(255,9),(256,9),(257,9),(255,35),(256,35),(257,35)) for a,b in (("true","false"),("false","true"))]
        data = "\n".join(rows).encode()
        e.buffer_requests(data)
        with self.assertRaises(ValueError):
            e.buffer_requests(data + b"\n" + rows[0].replace("count: 3", "count: invalid").encode())
        e.buffer_requests(data + b"\nqr-tile shape=70x35 cold-buffer-requests A=BufferRequests { count: 3, bytes: 123 }")
        for bad in (data.replace(b"count: 3", b"count: 0"), data.replace(b"B=BufferRequests { count: 3", b"B=BufferRequests { count: 4")):
            with self.assertRaises(ValueError):
                e.buffer_requests(bad)

    def test_nextest_and_libtest_binary_identity(self):
        package_id = "path+file:///private/source/crates/hephaestus-wgpu#0.52.0"
        target = Path("/private/target")
        binary = {"rust-build-meta":{"target-directory":str(target)},"rust-binaries": {"hephaestus-wgpu::contracts": {
            "binary-id": "hephaestus-wgpu::contracts","binary-name":"contracts","kind":"test",
            "build-platform":"target","package-id":package_id,"binary-path":"/private/target/contracts"}}}
        self.assertEqual(e.nextest_binary(json.dumps(binary).encode(), package_id, target), Path("/private/target/contracts"))
        with self.assertRaises(ValueError):
            e.nextest_binary(json.dumps(binary).encode(), "foreign", target)
        lib_source = Path("/private/source/crates/hephaestus-wgpu/src/lib.rs")
        with self.assertRaises(ValueError):
            e.nextest_binary(json.dumps(binary).encode(), package_id, Path("/foreign/target"))
        record = {"reason":"compiler-artifact","package_id":package_id,"features":["decomposition","default","mnemosyne-memory","parallel","sparse"],"target":{"name":"hephaestus_wgpu","kind":["lib"],"src_path":str(lib_source)},"profile":{"test":True,"opt_level":"3","debug_assertions":False,"overflow_checks":False,"debuginfo":0},"fresh":False,"executable":"/private/target/libtest"}
        self.assertEqual(e.libtest_binary(json.dumps(record).encode(), True, package_id, lib_source), Path("/private/target/libtest"))
        for changed in ({**record,"fresh":True}, {**record,"package_id":"foreign"},
                        {**record,"profile":{**record["profile"],"debuginfo":False}},
                        {**record,"profile":{**record["profile"],"debug_assertions":True}},
                        {**record,"profile":{**record["profile"],"overflow_checks":True}},
                        {**record,"features":["default"]},
                        {**record,"target":{**record["target"],"src_path":"/foreign/lib.rs"}}):
            with self.assertRaises(ValueError):
                e.libtest_binary(json.dumps(changed).encode(), True, package_id, lib_source)

    def test_original_aggregate_order_count_and_deadline(self):
        adapter = ('AdapterInfo { name: "llvmpipe (LLVM 20.1.2, 256 bits)", vendor: 65541, device: 0, '
                   'device_type: Cpu, device_pci_bus_id: "", driver: "llvmpipe", '
                   'driver_info: "Mesa 25.2.8", backend: Vulkan, subgroup_min_size: 8, '
                   'subgroup_max_size: 8, transient_saves_memory: Some(false), limit_bucket: None }')
        lines = ["PASS [  12.345s] (2/2) hephaestus-wgpu::contracts integration_contract_cases_share_process_devices",
                 f"wgpu-contract device end elapsed_ms=1 adapter=Some({adapter})"]
        for i in range(1, 193):
            lines += [f"wgpu-contract {i}/192 begin case::{i}", f"wgpu-contract {i}/192 end case::{i} elapsed_ms=1 failed=false"]
        data = "\n".join(lines).encode()
        self.assertEqual(len(e.aggregate(data,b"",192,"no-default","Vulkan")["names"]),192)
        for bad in (data.replace(b"12.345s",b"60.001s"), data.replace(b"failed=false",b"failed=true"), data.replace(b"192/192",b"191/192"),
                    data.replace(adapter.encode(),b'AdapterInfo { name: "fake" }'),
                    data.replace(b"device_type: Cpu",b"device_type: DiscreteGpu"),
                    data.replace(b'backend: Vulkan',b'backend: Metal'),
                    data.replace(b'name: "llvmpipe (LLVM 20.1.2, 256 bits)"', b'name: "foo, backend: Vulkan, subgroup_min_size: 8"')):
            with self.assertRaises(ValueError):
                e.aggregate(bad,b"",192,"no-default","Vulkan")


if __name__ == "__main__":
    unittest.main()
