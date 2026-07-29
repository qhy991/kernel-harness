"""GPU-free fault-injection tests for the Task 31 one-shot portfolio."""

from __future__ import annotations

import fcntl
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from serving_native.task31_bundle import (
    EXPECTED_LEASE_SENTINEL,
    LANES,
    MIN_FREE_BYTES,
    PRODUCTION_PYTHON,
    TIMING,
    _configuration,
    _run_capture,
)
from serving_native.task31_cache_manifest import freeze, verify, verify_sealed
from serving_native.task31_probe import (
    _codegen_proof,
    _materialize_cute_artifacts,
    _validate_substitution,
)

HERE = Path(__file__).resolve().parent
BUNDLE_DRIVER = HERE / "task31_bundle.py"
REAL_CACHE_TOOL = HERE / "task31_cache_manifest.py"
CANDIDATE = HERE / "candidates/router_logit_cutedsl.py"


class Task31StaticPortfolioTest(unittest.TestCase):
    def test_production_configuration_preserves_venv_entrypoint(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            config = _configuration()
        self.assertEqual(config.python, PRODUCTION_PYTHON)
        self.assertNotEqual(config.python, PRODUCTION_PYTHON.resolve())

    def test_candidate_uses_production_router_dispatch(self) -> None:
        run_source = CANDIDATE.read_text().split("def run(inputs, runtime):", 1)[1]
        self.assertIn("router_linear_bf16_fp32", run_source)
        self.assertIn("_router_tactics != {m: _SELECTED_TACTIC}", run_source)
        self.assertNotIn(
            "cutedsl_glm52_router_logit_gemm(",
            run_source,
        )

    def test_substitution_requires_exact_splitk_target_subgraph(self) -> None:
        self.assertEqual(
            _validate_substitution(
                [
                    "nvjet_sm100_gemm_splitK",
                    "cublasLt::splitKreduce_kernel",
                ],
                ["kernel_cutlass_TgvGemm"],
                boundary="leaf",
                label="fixture",
            ),
            {"reference": [0, 1], "candidate": [0]},
        )
        with self.assertRaisesRegex(RuntimeError, "non-target region suffix"):
            _validate_substitution(
                [
                    "nvjet_sm100_gemm_splitK",
                    "cublasLt::splitKreduce_kernel",
                    "stock_topk",
                ],
                ["kernel_cutlass_TgvGemm", "changed_topk"],
                boundary="region",
                label="fixture",
            )

    def test_codegen_proof_requires_one_sm_tcgen05_tma_and_fp32_store(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "kernel.sm_100.cubin").write_bytes(b"cubin")
            (root / "kernel.sm_100.ptx").write_text(
                ".target sm_100\n"
                "tcgen05.mma.cta_group::1.kind::f16;\n"
                "st.global.b32 [x], y;\n"
            )
            (root / "cute_kernel_clean.mlir").write_text(
                "module { func.func @kernel(%out: !cute.ptr<f32>) }\n"
            )

            def fake_check_output(command, **_kwargs):
                if "nvdisasm" in command[0]:
                    return "EIATTR_TCGEN05_1CTA_USED\nUTMALDG.2D\nSTG.E\n"
                return "REG:32 SHARED:1024\n"

            with patch(
                "serving_native.task31_probe.subprocess.check_output",
                side_effect=fake_check_output,
            ):
                record = _codegen_proof(root)
            self.assertTrue(record["markers"]["tcgen05_1cta"])
            self.assertTrue(record["markers"]["direct_global_store_sass"])
            self.assertFalse(record["markers"]["tma_store"])
            self.assertTrue(record["markers"]["fp32_store_path"])

            (root / "cute_kernel_clean.mlir").write_text("module {}\n")
            with (
                patch(
                    "serving_native.task31_probe.subprocess.check_output",
                    side_effect=fake_check_output,
                ),
                self.assertRaisesRegex(RuntimeError, "proof failed"),
            ):
                _codegen_proof(root)

    def test_compiled_object_closes_or_exports_exact_codegen_artifacts(
        self,
    ) -> None:
        class FakeCompiled:
            __mlir__ = "module { func.func @kernel(%out: !cute.ptr<f32>) }\n"
            __ptx__ = ".target sm_100a\n// tcgen05\n"
            __cubin__ = b"\x7fELFcompiled"

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            exported = _materialize_cute_artifacts(
                root,
                compile_cache={("fixture",): FakeCompiled()},
            )
            self.assertEqual(
                {record["source"] for record in exported.values()},
                {"compiled-object-export"},
            )
            verified = _materialize_cute_artifacts(
                root,
                compile_cache={("fixture",): FakeCompiled()},
            )
            self.assertEqual(
                {record["source"] for record in verified.values()},
                {"compiler-dump-verified-against-object"},
            )
            (root / "kernel.ptx").write_text("mutated")
            with self.assertRaisesRegex(
                RuntimeError,
                "PTX dump differs from compiled object",
            ):
                _materialize_cute_artifacts(
                    root,
                    compile_cache={("fixture",): FakeCompiled()},
                )

    def test_cache_manifest_rejects_content_and_mode_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            cache.mkdir()
            artifact = cache / "kernel.cubin"
            artifact.write_bytes(b"immutable")
            manifest = root / "manifest.json"
            expected = freeze(cache, manifest)
            self.assertEqual(verify(cache, manifest), expected)
            artifact.write_bytes(b"mutated")
            with self.assertRaisesRegex(RuntimeError, "cache changed"):
                verify(cache, manifest)
            artifact.write_bytes(b"immutable")
            artifact.chmod(0o444)
            with self.assertRaisesRegex(RuntimeError, "cache changed"):
                verify(cache, manifest)

    def test_sealed_cache_verifier_accepts_read_only_content_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            nested = cache / "nested"
            nested.mkdir(parents=True)
            artifact = nested / "kernel.cubin"
            artifact.write_bytes(b"immutable")
            manifest = root / "manifest.json"
            expected = freeze(cache, manifest)
            artifact.chmod(0o444)
            nested.chmod(0o555)
            cache.chmod(0o555)
            try:
                sealed = verify_sealed(cache, manifest)
                self.assertEqual(
                    sealed["preseal_tree_sha256"],
                    expected["tree_sha256"],
                )
                cache.chmod(0o755)
                with self.assertRaisesRegex(RuntimeError, "writable directory"):
                    verify_sealed(cache, manifest)
            finally:
                cache.chmod(0o755)
                nested.chmod(0o755)
                artifact.chmod(0o644)

    def test_timeout_terminates_complete_child_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child_pid = root / "child.pid"
            log = root / "timeout.log"
            program = (
                "import subprocess,sys,time;"
                "p=subprocess.Popen([sys.executable,'-c',"
                "'import time;time.sleep(30)']);"
                f"open({str(child_pid)!r},'w').write(str(p.pid));"
                "time.sleep(30)"
            )
            with self.assertRaisesRegex(RuntimeError, "process group"):
                _run_capture(
                    [sys.executable, "-c", program],
                    env=os.environ.copy(),
                    log_path=log,
                    timeout_seconds=1,
                )
            pid = int(child_pid.read_text())
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                status = Path(f"/proc/{pid}/stat")
                if not status.exists() or status.read_text().split()[2] == "Z":
                    break
                time.sleep(0.02)
            else:
                self.fail("timed-out Task31 child process remained alive")
            self.assertIn("[timed_out]\ntrue", log.read_text())


class Task31BundleFaultInjectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.kernel_harness = self.root / "kernel-harness"
        self.sglang = self.root / "sglang"
        self.cache_root = self.root / "cache"
        self.run_root = self.root / "evidence"
        self.gpu_lock_root = self.root / "locks"
        self.gpu_lock_root.mkdir()
        self.gpu_lock = self.gpu_lock_root / "gpu3.lock"
        self.gpu_lock.write_text("")
        self.events = self.root / "events.jsonl"
        self.ready = self.root / "READY.json"
        self.ready.write_text("{}\n")
        self._build_kernel_harness_fixture()
        self._init_git(self.kernel_harness)
        self._init_git(self.sglang)

    def tearDown(self) -> None:
        for path in sorted(
            self.root.rglob("*"),
            key=lambda item: len(item.parts),
            reverse=True,
        ):
            try:
                if path.is_dir():
                    path.chmod(0o755)
                elif path.exists():
                    path.chmod(0o644)
            except OSError:
                pass
        self.temporary.cleanup()

    @staticmethod
    def _init_git(root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "tracked.txt"
        if not marker.exists():
            marker.write_text("fixture\n")
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(
            ["git", "-C", str(root), "config", "user.email", "fixture@example.com"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(root), "config", "user.name", "Fixture"],
            check=True,
        )
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        subprocess.run(
            ["git", "-C", str(root), "commit", "-qm", "fixture"],
            check=True,
        )

    def _script(
        self,
        name: str,
        contents: str,
        *,
        executable: bool = False,
    ) -> Path:
        path = self.kernel_harness / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        if executable:
            path.chmod(0o755)
        return path

    def _build_kernel_harness_fixture(self) -> None:
        self.kernel_harness.mkdir()
        common = """
import json
import os

def event(kind, **fields):
    with open(os.environ["TASK31_TEST_EVENT_LOG"], "a", encoding="utf-8") as stream:
        stream.write(json.dumps({"kind": kind, **fields}, sort_keys=True) + "\\n")
"""
        self.ready_tool = self._script(
            "fake_ready.py",
            common
            + """
event(
    "ready",
    cute_poison=os.environ.get("CUTE_DSL_TEST_POISON"),
    cute_experimental_poison=os.environ.get(
        "CUTE_EXPERIMENTAL_DSL_TEST_POISON"
    ),
    pythonpath=os.environ.get("PYTHONPATH"),
    sglang_poison=os.environ.get("SGLANG_TEST_POISON"),
)
if os.environ.get("TASK31_TEST_FAIL_READY") == "1":
    raise SystemExit(7)
print(json.dumps({
    "status": "READY",
    "variant": "cutedsl-a-d-v5",
    "contract_sha256": "c" * 64,
    "kernel_harness": {"head": "fixture"},
    "sglang": {"head": "fixture"},
}))
""",
        )
        self.probe = self._script(
            "fake_probe.py",
            common
            + """
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--ready", type=Path, required=True)
parser.add_argument("--m", type=int, required=True)
parser.add_argument("--tactic", required=True)
parser.add_argument("--codegen-dir", type=Path)
parser.add_argument("--warm-cache", action="store_true")
args = parser.parse_args()
event(
    "probe",
    m=args.m,
    tactic=args.tactic,
    warm=args.warm_cache,
    keep=os.environ.get("CUTE_EXPERIMENTAL_DSL_KEEP"),
    dump=os.environ.get("CUTE_EXPERIMENTAL_DSL_DUMP_DIR"),
    arch=os.environ.get("CUTE_EXPERIMENTAL_DSL_ARCH"),
    profile=os.environ.get("SGLANG_GLM52_ROUTER_LOGIT_GEMM_PROFILE"),
    tactics=os.environ.get("SGLANG_GLM52_ROUTER_LOGIT_GEMM_TACTICS"),
)
if (
    not args.warm_cache
    and os.environ.get("TASK31_TEST_FAIL_PROBE") == f"{args.m}:{args.tactic}"
):
    raise SystemExit(8)
if not args.warm_cache:
    args.codegen_dir.mkdir()
    (args.codegen_dir / "proof.txt").write_text("one-sm\\n")
    cache = Path(os.environ["CUTE_EXPERIMENTAL_DSL_CACHE_DIR"])
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"m{args.m}_{args.tactic}.cubin").write_bytes(b"cache")
status = "WARM_CACHE_PASS" if args.warm_cache else "GPU_PROBE_PASS"
args.output.write_text(json.dumps({
    "status": status,
    "m": args.m,
    "tactic": args.tactic,
}) + "\\n")
""",
        )
        self.cache_tool = self._script(
            "fake_cache.py",
            common
            + f"""
import runpy
import sys
event("cache", command=sys.argv[1])
runpy.run_path({str(REAL_CACHE_TOOL)!r}, run_name="__main__")
""",
        )
        self.runner = self._script(
            "fake_runner.py",
            common
            + """
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--candidate", type=Path, required=True)
parser.add_argument("--execution-mode", required=True)
parser.add_argument("--warmup", type=int, required=True)
parser.add_argument("--repeat", type=int, required=True)
parser.add_argument("--series", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
tactic = os.environ.get("TASK31_ROUTER_TACTIC")
boundary = args.task.rsplit("_", 1)[1]
m = 16 if "_m16_" in args.task else 32
event(
    "runner",
    task=args.task,
    mode=args.execution_mode,
    candidate=args.candidate.name,
    tactic=tactic,
    warmup=args.warmup,
    repeat=args.repeat,
    series=args.series,
    environment={
        name: os.environ.get(name)
        for name in (
            "CUDA_PATH",
            "CUTE_DSL_ARCH",
            "CUTE_DSL_CACHE_DIR",
            "CUTE_DSL_KEEP",
            "CUTE_DSL_TEST_POISON",
            "CUTE_EXPERIMENTAL_DSL_ARCH",
            "CUTE_EXPERIMENTAL_DSL_CACHE_DIR",
            "CUTE_EXPERIMENTAL_DSL_KEEP",
            "CUTE_EXPERIMENTAL_DSL_TEST_POISON",
            "KERNEL_HARNESS_PYTHON",
            "PYTHONPATH",
            "SGLANG_GLM52_ROUTER_LOGIT_GEMM_PROFILE",
            "SGLANG_GLM52_ROUTER_LOGIT_GEMM_TACTICS",
            "SGLANG_TEST_POISON",
            "TASK31_ROUTER_TACTIC",
            "TRITON_TEST_POISON",
        )
    },
)
base = 1.04 + (0.01 * "ABCD".index(tactic)) if tactic else 1.0
estimates = {
    "pooled_speedup": base,
    "order_balanced_speedup": base,
    "ab_median_speedup": base,
    "ba_median_speedup": base,
}
args.output.write_text(json.dumps({
    "task": args.task,
    "mode": args.execution_mode,
    "candidate": str(args.candidate),
    "m": m,
    "boundary": boundary,
    "tactic": tactic,
    "series": [
        {"performance_estimates": estimates}
        for _ in range(args.series)
    ],
    "aggregate": {"performance_estimates": estimates},
}) + "\\n")
""",
        )
        self.auditor = self._script(
            "fake_auditor.py",
            common
            + """
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("result", type=Path)
parser.add_argument("--json", action="store_true")
args = parser.parse_args()
record = json.loads(args.result.read_text())
identity = Path(record["candidate"]).name == "identity.py"
failure = os.environ.get("TASK31_TEST_FAIL_CANDIDATE", "")
key = ":".join((
    str(record["m"]),
    str(record["tactic"]),
    record["boundary"],
    record["mode"],
))
passed = not identity and key not in failure.split(",")
event("audit", key=key, identity=identity, passed=passed)
print(json.dumps({"valid": True, "performance_gate_passed": passed}))
""",
        )
        self.nvidia_smi = self._script(
            "fake_nvidia_smi.py",
            "#!/usr/bin/env python3\n"
            + common
            + """
event("nvidia_smi")
print("3, GPU-fixture, NVIDIA B200, 999.0, 1000 MHz, 2000 MHz, P0")
""",
            executable=True,
        )
        self.candidate = self._script("candidate.py", "CANDIDATE = True\n")
        self.identity = self._script("identity.py", "IDENTITY = True\n")

    def _environment(self, **updates: str) -> dict[str, str]:
        env = os.environ.copy()
        env.update(
            {
                "TASK31_DRIVER_TEST_MODE": "1",
                "TASK31_TEST_ROOT": str(self.kernel_harness),
                "TASK31_TEST_SGLANG_ROOT": str(self.sglang),
                "TASK31_TEST_PYTHON": sys.executable,
                "TASK31_TEST_CACHE_ROOT": str(self.cache_root),
                "TASK31_TEST_GPU_LOCK_ROOT": str(self.gpu_lock_root),
                "TASK31_TEST_READY_TOOL": str(self.ready_tool),
                "TASK31_TEST_PROBE": str(self.probe),
                "TASK31_TEST_CACHE_TOOL": str(self.cache_tool),
                "TASK31_TEST_RUNNER": str(self.runner),
                "TASK31_TEST_AUDITOR": str(self.auditor),
                "TASK31_TEST_CANDIDATE": str(self.candidate),
                "TASK31_TEST_IDENTITY_CANDIDATE": str(self.identity),
                "TASK31_TEST_NVIDIA_SMI": str(self.nvidia_smi),
                "TASK31_TEST_RUN_ROOT": str(self.run_root),
                "TASK31_TEST_FREE_BYTES": str(MIN_FREE_BYTES + 1),
                "TASK31_TEST_EVENT_LOG": str(self.events),
                "TASK31_FLEXIBLE_GPU_LEASE_SENTINEL": EXPECTED_LEASE_SENTINEL,
                "CUDA_VISIBLE_DEVICES": "3",
            }
        )
        env.update(updates)
        return env

    def _run(
        self,
        *,
        lease: bool = True,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        lock_fd = os.open(self.gpu_lock, os.O_RDONLY)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            return subprocess.run(
                [sys.executable, str(BUNDLE_DRIVER), "--ready", str(self.ready)],
                env=env or self._environment(),
                text=True,
                capture_output=True,
                check=False,
                pass_fds=(lock_fd,) if lease else (),
            )
        finally:
            os.close(lock_fd)

    def _events(self) -> list[dict]:
        if not self.events.exists():
            return []
        return [
            json.loads(line) for line in self.events.read_text().splitlines() if line
        ]

    def test_ready_failure_is_pre_gpu_and_does_not_consume_attempt(self) -> None:
        completed = self._run(env=self._environment(TASK31_TEST_FAIL_READY="1"))
        self.assertNotEqual(completed.returncode, 0)
        self.assertEqual([event["kind"] for event in self._events()], ["ready"])
        self.assertFalse(self.cache_root.exists())

    def test_missing_scheduler_fd_is_pre_gpu_and_does_not_consume_attempt(
        self,
    ) -> None:
        completed = self._run(lease=False)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("no inherited scheduler-lock FD", completed.stderr)
        self.assertEqual([event["kind"] for event in self._events()], ["ready"])
        self.assertFalse(self.cache_root.exists())

    def test_probe_failure_gets_no_candidate_timing_and_portfolio_closes(
        self,
    ) -> None:
        poisoned = {
            "CUDA_PATH": "poison",
            "CUTE_DSL_TEST_POISON": "poison",
            "CUTE_EXPERIMENTAL_DSL_TEST_POISON": "poison",
            "KERNEL_HARNESS_PYTHON": "poison",
            "PYTHONPATH": "poison",
            "SGLANG_TEST_POISON": "poison",
            "TRITON_TEST_POISON": "poison",
        }
        failures = (
            "16:B:leaf:eager,16:D:leaf:eager,32:B:leaf:eager,"
            "32:C:leaf:eager,32:D:leaf:eager"
        )
        completed = self._run(
            env=self._environment(
                TASK31_TEST_FAIL_PROBE="16:A",
                TASK31_TEST_FAIL_CANDIDATE=failures,
                **poisoned,
            )
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        summary = json.loads((self.run_root / "summary.json").read_text())
        self.assertEqual(summary["status"], "COMPLETE")
        self.assertEqual(
            summary["terminal_state"],
            "external-acceptance-candidate",
        )
        self.assertEqual(
            summary["bucket_decisions"]["M16"]["selected_tactic"],
            "C",
        )
        self.assertEqual(
            summary["bucket_decisions"]["M32"]["selected_tactic"],
            "A",
        )
        self.assertEqual(
            summary["tactic_decisions"]["M16-A"]["status"],
            "preflight-failed",
        )

        events = self._events()
        runner_events = [event for event in events if event["kind"] == "runner"]
        identity_events = [
            event for event in runner_events if event["candidate"] == "identity.py"
        ]
        candidate_events = [
            event for event in runner_events if event["candidate"] == "candidate.py"
        ]
        self.assertEqual(len(identity_events), len(LANES))
        self.assertFalse(
            any(
                event["tactic"] == "A" and "_m16_" in event["task"]
                for event in candidate_events
            )
        )
        self.assertEqual(
            {
                (event["warmup"], event["repeat"], event["series"])
                for event in runner_events
            },
            {(TIMING["warmup"], TIMING["repeat"], TIMING["series"])},
        )
        for event in runner_events:
            child = event["environment"]
            self.assertIsNone(child["CUDA_PATH"])
            self.assertIsNone(child["CUTE_DSL_KEEP"])
            self.assertIsNone(child["CUTE_DSL_TEST_POISON"])
            self.assertIsNone(child["CUTE_EXPERIMENTAL_DSL_KEEP"])
            self.assertIsNone(child["CUTE_EXPERIMENTAL_DSL_TEST_POISON"])
            self.assertIsNone(child["SGLANG_TEST_POISON"])
            self.assertIsNone(child["TRITON_TEST_POISON"])
            self.assertEqual(child["CUTE_DSL_ARCH"], "sm_100a")
            self.assertEqual(
                child["CUTE_EXPERIMENTAL_DSL_ARCH"],
                "sm_100a",
            )
            self.assertEqual(
                child["PYTHONPATH"],
                f"{self.sglang / 'python'}:{self.kernel_harness}",
            )

        proof_events = [
            event for event in events if event["kind"] == "probe" and not event["warm"]
        ]
        warm_events = [
            event for event in events if event["kind"] == "probe" and event["warm"]
        ]
        self.assertEqual(len(proof_events), 8)
        self.assertEqual(len(warm_events), 7)
        self.assertTrue(all(event["arch"] == "sm_100a" for event in proof_events))
        self.assertTrue(all(event["arch"] == "sm_100a" for event in warm_events))
        self.assertTrue(all(event["keep"] == "ir,ptx,cubin" for event in proof_events))
        self.assertTrue(all(event["keep"] is None for event in warm_events))

        cache = summary["cache"]
        self.assertEqual(
            cache["sealed"]["seal_contract"],
            "directories-0555-files-0444",
        )
        self.assertFalse((self.run_root / "IN_PROGRESS").exists())
        self.assertTrue((self.run_root / "COMPLETE.json").is_file())
        self.assertFalse(self.run_root.stat().st_mode & stat.S_IWUSR)
        self.assertFalse((self.run_root / "cache").stat().st_mode & stat.S_IWUSR)


if __name__ == "__main__":
    unittest.main()
