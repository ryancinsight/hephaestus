"""Source-only controls for draft observation; no processes or native builds."""
from pathlib import Path
import json
import copy
import tempfile
import unittest

from .capture import HOST, ROUTES, diagnostic_observations, selected_trace, selection, draft_context
from .inventory import observe_listing
from .provenance import binary_receipts, compiler_receipts, bind_compiler_artifacts, BASE, WORKFLOW
from .test_pilot import REGISTRATION, encode, fixture


class Capture(unittest.TestCase):
    def test_exact_selection(self):
        host=HOST["vulkan"]
        args=selection("wgpu-default",host,False)
        self.assertEqual(args,["nextest","run","--package","hephaestus-wgpu","--locked","--target",host])
        self.assertEqual(selection("metal-no-default",HOST["metal"],False)[-1],"--no-default-features")
        self.assertEqual(selection("metal-default",HOST["metal"],True)[-4:],
                         ["--package","hephaestus-metal","--message-format","json"])
        ignored=selection("qr-isolated",host,False)
        self.assertEqual(ignored[-8:],["--run-ignored","only","-E","binary(=contracts) & test(=contract::qr::isolated_qr_accumulated_q)",
                                      "--no-tests","fail","--success-output","immediate"])
        self.assertEqual(ROUTES["vulkan"],("wgpu-default","qr-isolated"))
        self.assertEqual(ROUTES["metal"],("metal-no-default","metal-default","qr-isolated"))
        with self.assertRaises(ValueError):
            selection("release",host,False)

    def test_trace_stream(self):
        raw,*_=fixture("wgpu-default",typed=True)
        stderr=b'    Finished `test` profile [unoptimized] target(s) in 0.08s\n'+("────\n".encode())+raw
        self.assertEqual(selected_trace(b"",stderr),raw)
        for out,err in ((b"unexpected",stderr),(b"",b"TRY 1 FAIL unexpected\n"+stderr),(b"",stderr+b"\n"+raw)):
            with self.assertRaises(ValueError):
                selected_trace(out,err)

    def test_diagnostic_typed_only(self):
        for lane,modes in ROUTES.items():
            for mode in modes:
                if mode=="qr-isolated":
                    continue
                raw,listing,_,ids=fixture(mode,typed=True)
                observed=observe_listing(encode(listing),ids)
                value=diagnostic_observations(raw,mode,lane,observed,REGISTRATION)
                cap=value["optional_f64_capability"]
                self.assertEqual(len(cap["cases"]),3)
                legacy,*_=fixture(mode)
                with self.assertRaises(ValueError):
                    diagnostic_observations(legacy,mode,lane,observed,REGISTRATION)

    def test_binary_identity(self):
        host=HOST["vulkan"]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            target=root/"role"/"target"
            target.mkdir(parents=True)
            build=root/"role"/"build"
            folder=build/host/"debug"/"deps"
            folder.mkdir(parents=True)
            binary=folder/"contracts-0123456789abcdef"
            binary.write_bytes(b"synthetic fixture; not executable Rust")
            binary.chmod(0o700)
            identity="hephaestus-wgpu::contracts"
            owner="hephaestus-wgpu"
            package_id="path+file:///synthetic/wgpu#0.0.0"
            item={"binary-name":"contracts","binary-id":identity,"package-id":package_id,
                  "package-name":owner,"cwd":str(root/"crates"/owner),
                  "binary-path":str(binary),"kind":"test","build-platform":"target"}
            doc={"rust-build-meta":{"target-directory":str(target),"build-directory":str(build),
                                  "target-platform":host},"rust-suites":{identity:item}}
            args=(target,build,host,{owner:package_id},root)
            self.assertEqual(binary_receipts(encode(doc),*args)[identity]["path"],str(binary))
            for key,value in (("binary-path",str(root/"foreign"/binary.name)),("kind","bin"),
                              ("binary-id","foreign"),("build-platform","host"),
                              ("binary-name","foreign"),("cwd",str(root/"foreign")),("package-id","foreign")):
                old=item[key]
                item[key]=value
                with self.assertRaises(ValueError):
                    binary_receipts(encode(doc),*args)
                item[key]=old
            doc["rust-build-meta"]["target-platform"]="aarch64-apple-darwin"
            with self.assertRaises(ValueError):
                binary_receipts(encode(doc),*args)
            doc["rust-build-meta"]["target-platform"]=host
            hardlink=folder/"alias-0123456789abcdef"
            hardlink.hardlink_to(binary)
            with self.assertRaises(ValueError):
                binary_receipts(encode(doc),*args)
            hardlink.unlink()
            binary.unlink()
            binary.symlink_to(root/"foreign")
            with self.assertRaises((ValueError,FileNotFoundError)):
                binary_receipts(encode(doc),*args)

    def test_compiler_profile_and_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            binary=root/"contracts-0123456789abcdef"
            binary.write_bytes(b"synthetic binary")
            owner="hephaestus-wgpu"
            package_id="path+file:///synthetic/wgpu#0.0.0"
            identity=f"{owner}::contracts"
            src=str(root/"tests"/"contracts.rs")
            item={"reason":"compiler-artifact","package_id":package_id,"target":{"kind":["test"],"name":"contracts","src_path":src},
                  "features":["decomposition","default","mnemosyne-memory","parallel","sparse"],
                  "profile":{"test":True,"debuginfo":None,"opt_level":"0","debug_assertions":True,"overflow_checks":True},
                  "fresh":False,"executable":str(binary)}
            args=("wgpu-default",{owner:package_id},{identity:src})
            result=compiler_receipts(encode(item),*args)
            self.assertEqual(result[identity]["source"],src)
            bind_compiler_artifacts(result,{identity:{key:result[identity][key] for key in ("path","sha256","device","inode")}})
            for key,value in (("debuginfo",False),("debuginfo","0"),("opt_level","3"),("debug_assertions",False)):
                mutated=copy.deepcopy(item)
                mutated["profile"][key]=value
                with self.assertRaises(ValueError):
                    compiler_receipts(encode(mutated),*args)
            for key,value in (("fresh",True),("features",[]),("executable",None)):
                mutated=copy.deepcopy(item)
                mutated[key]=value
                with self.assertRaises(ValueError):
                    compiler_receipts(encode(mutated),*args)
            mutated=copy.deepcopy(item)
            mutated["target"]["src_path"]=str(root/"foreign")
            with self.assertRaises(ValueError):
                compiler_receipts(encode(mutated),*args)
            with self.assertRaises(ValueError):
                bind_compiler_artifacts(result,{identity:dict(result[identity],sha256="0"*64)})
            with self.assertRaises(ValueError):
                bind_compiler_artifacts(result,{identity:dict(result[identity],inode=result[identity]["inode"]+1)})

    def test_draft_event_context(self):
        revision="a"*40
        repository={"id":1265425270,"full_name":"ryancinsight/hephaestus"}
        event={"repository":repository,"action":"opened","pull_request":{"number":17,"draft":True,
               "head":{"repo":repository,"ref":"codex/native-receipt-pilot-709","sha":revision},
               "base":{"repo":repository,"ref":"master","sha":BASE}}}
        ref="refs/pull/17/merge"
        env={"GITHUB_REPOSITORY":repository["full_name"],"GITHUB_REPOSITORY_ID":str(repository["id"]),
             "GITHUB_EVENT_NAME":"pull_request","GITHUB_JOB":"observe","GITHUB_REF":ref,
             "GITHUB_WORKFLOW_REF":f"ryancinsight/hephaestus/{WORKFLOW}@{ref}",
             "GITHUB_SHA":"b"*40,"GITHUB_WORKFLOW_SHA":"b"*40,"GITHUB_RUN_ID":"51","GITHUB_RUN_ATTEMPT":"1",
             "PILOT_BASE":BASE,"PILOT_HEAD":revision,"PILOT_LANE":"vulkan"}
        context=draft_context(event,env,revision,"vulkan")
        self.assertIs(context["official_job_id_verified"],False)
        self.assertEqual(context["head"],revision)
        for key,value in (("GITHUB_EVENT_NAME","push"),("GITHUB_RUN_ATTEMPT","0"),("GITHUB_WORKFLOW_REF","foreign"),
                          ("PILOT_BASE","0"*40),("GITHUB_SHA","invalid")):
            mutated=dict(env,**{key:value})
            with self.assertRaises(ValueError):
                draft_context(event,mutated,revision,"vulkan")
        for key,value in (("draft",False),("number",True)):
            mutated=copy.deepcopy(event)
            mutated["pull_request"][key]=value
            with self.assertRaises(ValueError):
                draft_context(mutated,env,revision,"vulkan")
        for role,key,value in (("head","ref","foreign"),("base","ref","other"),("head","sha","c"*40)):
            mutated=copy.deepcopy(event)
            mutated["pull_request"][role][key]=value
            with self.assertRaises(ValueError):
                draft_context(mutated,env,revision,"vulkan")

    def test_workflow_scope(self):
        workflow=(Path(__file__).resolve().parents[2]/".github/workflows/native-receipt-draft.yml").read_text()
        self.assertIn("  pull_request:\n    branches: [master]",workflow)
        self.assertIn("github.event.pull_request.draft &&",workflow)
        self.assertIn("head.repo.full_name == github.repository",workflow)
        self.assertIn("head.ref == 'codex/native-receipt-pilot-709'",workflow)
        self.assertIn("base.sha == 'f4f49c847de08d46895ac9887a332dce8be64c0c'",workflow)
        self.assertIn("permissions:\n  contents: read",workflow)
        self.assertIn("name: draft-native-inventory-",workflow)
        for forbidden in ("pull_request_target:","workflow_dispatch:","push:","release:","id-token:","secrets.",
                          "GH_TOKEN:","GITHUB_TOKEN:","cargo publish","environment:","Atlas qualification artifact ID"):
            self.assertNotIn(forbidden,workflow)


if __name__=="__main__":
    unittest.main()
