"""Source-only controls for draft observation; no processes or native builds."""
from pathlib import Path
import json
import copy
import subprocess
from unittest.mock import patch
import tempfile
import unittest

from .capture import HOST, ROUTES, diagnostic_observations, selected_trace, selection, draft_context
from .inventory import observe_listing, ReviewedListing
from .provenance import binary_receipts, compiler_receipts, bind_compiler_artifacts, verify_local_merge_context, BASE, WORKFLOW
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
        self.assertIs(context["merge_parent_workflow_locally_verified"],False)
        self.assertIs(context["official_run_identity_verified"],False)
        self.assertIsNone(context["event_test_merge_sha"])
        bound_event=copy.deepcopy(event)
        bound_event["pull_request"]["merge_commit_sha"]=env["GITHUB_SHA"]
        self.assertIs(draft_context(bound_event,env,revision,"vulkan")["event_test_merge_sha_agrees"],True)
        bad_event=copy.deepcopy(event)
        bad_event["pull_request"]["merge_commit_sha"]="c"*40
        with self.assertRaises(ValueError):
            draft_context(bad_event,env,revision,"vulkan")
        for bad_env in (dict(env,GITHUB_WORKFLOW_SHA="d"*40),
                        dict(env,GITHUB_SHA=revision,GITHUB_WORKFLOW_SHA=revision),
                        dict(env,GITHUB_SHA=BASE,GITHUB_WORKFLOW_SHA=BASE)):
            with self.assertRaises(ValueError):
                draft_context(event,bad_env,revision,"vulkan")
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

    def test_local_merge_context(self):
        # Actual isolated Git objects, no network, no checkout of merge commit.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            def git(*args,input=None):
                return subprocess.check_output(["git","-C",str(root),"-c","user.name=Fixture",
                    "-c","user.email=fixture@localhost",*args],input=input).decode().strip()
            git("init","-q")
            path=root/WORKFLOW
            path.parent.mkdir(parents=True)
            path.write_text("synthetic base\n")
            git("add",WORKFLOW)
            git("commit","-qm","base")
            base=git("rev-parse","HEAD")
            path.write_text("synthetic reviewed workflow\n")
            git("add",WORKFLOW)
            git("commit","-qm","head")
            head=git("rev-parse","HEAD")
            tree=git("rev-parse","HEAD^{tree}")
            merge=git("commit-tree",tree,"-p",base,"-p",head,input=b"merge fixture\n")
            wrong_parent=git("commit-tree",tree,"-p",head,"-p",base,input=b"reversed fixture\n")
            wrong_tree=git("commit-tree",git("rev-parse",base+"^{tree}"),"-p",base,"-p",head,input=b"wrong tree\n")
            def context(sha):
                return {"reported_merge_sha":sha,"reported_workflow_sha":sha,"base":base,"head":head,
                        "official_job_id_verified":False,"official_run_identity_verified":False}
            with patch("scripts.native_receipt.provenance.BASE",base):
                proof=verify_local_merge_context(root,context(merge))
                self.assertEqual(proof["local_merge_tree"],tree)
                self.assertIs(proof["merge_parent_workflow_locally_verified"],True)
                self.assertIs(proof["official_job_id_verified"],False)
                self.assertIs(proof["official_run_identity_verified"],False)
                missing=verify_local_merge_context(root,context("f"*40))
                self.assertEqual(missing["local_merge_object_status"],"not_available_no_fetch")
                self.assertIs(missing["merge_parent_workflow_locally_verified"],False)
                for malformed in (wrong_parent,wrong_tree,tree):
                    with self.assertRaises(ValueError):
                        verify_local_merge_context(root,context(malformed))
                path.write_text("not the reviewed workflow\n")
                with self.assertRaises(ValueError):
                    verify_local_merge_context(root,context(merge))
            self.assertEqual(git("rev-parse","HEAD"),head)

    def test_isolated_default_filter_rejected_on_both_routes(self):
        from .trace import ISOLATED, pilot_isolated
        from .test_pilot import CPU, HEADER, PACKAGE_IDS, fixture_listing, phases
        owner="hephaestus-wgpu"
        ids={owner:PACKAGE_IDS[owner]}
        cases=[(*ISOLATED,True,"")]+[(ISOLATED[0],f"synthetic_{i}",False,"ignored") for i in range(33)]
        obj,valid=fixture_listing(cases,ids)
        for index in range(7):
            binary=f"{owner}::synthetic_binary_{index}"
            obj["rust-suites"][binary]={"binary-id":binary,"package-name":owner,"package-id":ids[owner],
                                       "build-platform":"target","kind":"test","status":"skipped","testcases":{}}
        valid=ReviewedListing(tuple(sorted((*valid.binaries,*((f"{owner}::synthetic_binary_{i}",owner,"test","skipped")
                      for i in range(7))))),valid.cases)
        lines=[HEADER,"Starting 1 test across 1 binary (33 tests and 7 binaries skipped)",
               f"PASS [  1.000s] (1/1) {ISOLATED[0]} {ISOLATED[1]}",
               "stdout ───","running 1 test",f"test {ISOLATED[1]} ... ok",
               "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 33 filtered out; finished in 0.99s",
               "stderr ───",*phases(CPU),"────","Summary [  1.000s] 1 test run: 1 passed, 33 skipped"]
        raw="\n".join(lines).encode()
        self.assertEqual(diagnostic_observations(raw,"qr-isolated","vulkan",valid,REGISTRATION)["seconds"],1)
        self.assertEqual(pilot_isolated(raw,encode(obj),"Vulkan",valid,ids)["seconds"],1)
        for mutate_cases,mutate_binaries in ((True,False),(False,True),(True,True)):
            wrong=copy.deepcopy(obj)
            for binary,suite in wrong["rust-suites"].items():
                if mutate_binaries and suite["status"]=="skipped":
                    suite["status"]="skipped-default-filter"
                if mutate_cases and binary==ISOLATED[0]:
                    for case in suite["testcases"].values():
                        if case["filter-match"]["status"]=="mismatch":
                            case["filter-match"]["reason"]="default-filter"
            projected=observe_listing(encode(wrong),ids)
            with self.assertRaises(ValueError):
                diagnostic_observations(raw,"qr-isolated","vulkan",projected,REGISTRATION)
            with self.assertRaises(ValueError):
                pilot_isolated(raw,encode(wrong),"Vulkan",projected,ids)
        for mutation in ({"filter-match":{"status":"mismatch","reason":"expression"}},{"ignored":True}):
            wrong=copy.deepcopy(obj)
            wrong["rust-suites"][ISOLATED[0]]["testcases"]["synthetic_0"].update(mutation)
            projected=observe_listing(encode(wrong),ids)
            with self.assertRaises(ValueError):
                diagnostic_observations(raw,"qr-isolated","vulkan",projected,REGISTRATION)
            with self.assertRaises(ValueError):
                pilot_isolated(raw,encode(wrong),"Vulkan",projected,ids)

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
