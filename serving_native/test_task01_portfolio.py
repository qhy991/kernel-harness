"""GPU-free fault-injection tests for the Task01 one-shot portfolio."""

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

from serving_native.task01_bundle import (
    EXPECTED_LEASE_SENTINEL,
    LANES,
    MIN_FREE_BYTES,
    PRODUCTION_PYTHON,
    TIMING,
    _configuration,
    _run_capture,
)
from serving_native.task01_cache_manifest import freeze, verify, verify_sealed
from serving_native.task01_preflight import (
    DEEP_GEMM_TEMPLATE,
    EXPECTED_LAUNCH,
    EXPECTED_SOURCE_CONFIGURATION,
    _canonical_target_identity,
    _identity_compiled_dims,
    _kernel_configuration,
    _validate_nvdisasm,
    _validate_target_launch,
)

HERE = Path(__file__).resolve().parent
BUNDLE_DRIVER = HERE / "task01_bundle.py"
REAL_CACHE_TOOL = HERE / "task01_cache_manifest.py"


class Task01StaticContractTest(unittest.TestCase):
    def test_production_configuration_preserves_venv_entrypoint(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            config = _configuration()
        self.assertEqual(config.python, PRODUCTION_PYTHON)
        self.assertNotEqual(config.python, PRODUCTION_PYTHON.resolve())

    def test_kernel_configuration_extracts_fixed_a1_shape(self) -> None:
        arguments = ["0"] * 29
        arguments[0:2] = [
            "cute::UMMA::Major::K",
            "cute::UMMA::Major::K",
        ]
        arguments[2:5] = ["128", "128", "128"]
        arguments[5:8] = ["0", "2624", "6144"]
        arguments[8:11] = ["32", "32", "128"]
        arguments[11] = "1"
        arguments[12:15] = ["128", "128", "64"]
        arguments[15] = "24"
        arguments[16:18] = ["128", "128"]
        arguments[18:25] = [
            "1",
            "false",
            "148",
            "0",
            "true",
            "GemmType::Normal",
            "false",
        ]
        arguments[25:29] = [
            "cutlass::float_e4m3_t",
            "cutlass::float_e4m3_t",
            "cutlass::bfloat16_t",
            "epilogue::transform::EpilogueIdentity",
        ]
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "kernel.cu"
            source.write_text(
                f"using Kernel = {DEEP_GEMM_TEMPLATE}" + ", ".join(arguments) + ">;\n"
            )
            configuration = _kernel_configuration(source)
        self.assertEqual(configuration["compiled_dims"], (0, 2624, 6144))
        self.assertEqual(configuration["block"], (32, 32, 128))
        self.assertEqual(configuration["num_multicast"], 1)
        self.assertEqual(configuration["num_sms"], 148)
        self.assertEqual(configuration["swizzle"], (128, 128, 64))
        self.assertEqual(configuration["num_stages"], 24)
        self.assertIs(configuration["swap_ab"], False)
        self.assertIs(configuration["ensure_zero_padding"], True)
        for field, expected in EXPECTED_SOURCE_CONFIGURATION.items():
            self.assertEqual(configuration[field], expected)

    def test_codegen_proof_requires_one_cta_tmem_and_tma(self) -> None:
        valid = "EIATTR_TCGEN05_1CTA_USED\nUTMALDG\nUTMASTG\nUTMACCTL.PF"
        markers = _validate_nvdisasm(valid)
        self.assertTrue(markers["tcgen05_1cta"])
        self.assertFalse(markers["tcgen05_2cta"])
        with self.assertRaisesRegex(RuntimeError, "failed 1-SM"):
            _validate_nvdisasm(valid + "\nEIATTR_TCGEN05_2CTA_USED")
        with self.assertRaisesRegex(RuntimeError, "failed 1-SM"):
            _validate_nvdisasm("EIATTR_TCGEN05_1CTA_USED\nUTMALDG")

    def test_graph_launch_requires_exact_grid_block_and_smem(self) -> None:
        nodes = [{"kernel": "target", **EXPECTED_LAUNCH}]
        self.assertEqual(
            _validate_target_launch(nodes, target_index=0, label="fixture"),
            EXPECTED_LAUNCH,
        )
        nodes[0]["grid"] = [82, 1, 1]
        with self.assertRaisesRegex(RuntimeError, "launch geometry drifted"):
            _validate_target_launch(nodes, target_index=0, label="fixture")

    def test_kernel_identity_parser_accepts_profiler_and_graph_spellings(
        self,
    ) -> None:
        prefix = (
            "void deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl<"
            "(cute::UMMA::Major)0, (cute::UMMA::Major)0, "
            "128u, 128u, 128u, "
        )
        suffix = ", " + ", ".join(["0u"] * 21) + ">(int*)"
        eager_stock = prefix + "0u, 0u, 0u" + suffix
        eager_candidate = prefix + "0u, 2624u, 6144u" + suffix
        self.assertEqual(_identity_compiled_dims(eager_stock), (0, 0, 0))
        self.assertEqual(
            _identity_compiled_dims(eager_candidate),
            (0, 2624, 6144),
        )
        self.assertEqual(
            _identity_compiled_dims(
                "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implELj0ELj0ELj0E"
            ),
            (0, 0, 0),
        )
        self.assertEqual(
            _identity_compiled_dims(
                "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implELj0ELj2624ELj6144E"
            ),
            (0, 2624, 6144),
        )
        self.assertEqual(
            _canonical_target_identity(eager_stock),
            _canonical_target_identity(
                "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implELj0ELj0ELj0E"
            ),
        )
        self.assertEqual(
            _canonical_target_identity(eager_candidate),
            _canonical_target_identity(
                "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implELj0ELj2624ELj6144E"
            ),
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

    def test_sealed_cache_verifier_accepts_only_read_only_content_match(
        self,
    ) -> None:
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
                self.assertEqual(
                    sealed["seal_contract"],
                    "directories-0555-files-0444",
                )
                cache.chmod(0o755)
                with self.assertRaisesRegex(RuntimeError, "writable directory"):
                    verify_sealed(cache, manifest)
            finally:
                cache.chmod(0o755)
                nested.chmod(0o755)
                artifact.chmod(0o644)

    def test_timeout_terminates_the_complete_child_process_group(self) -> None:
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
                self.fail("timed-out child process remained alive")
            self.assertIn("[timed_out]\ntrue", log.read_text())


class Task01BundleFaultInjectionTest(unittest.TestCase):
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
        subprocess.run(
            ["git", "init", "-q", str(root)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(root), "config", "user.email", "fixture@example.com"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(root), "config", "user.name", "Fixture"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(root), "add", "."],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(root), "commit", "-qm", "fixture"],
            check=True,
        )

    def _script(self, name: str, contents: str, *, executable: bool = False) -> Path:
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
    with open(os.environ["TASK01_TEST_EVENT_LOG"], "a", encoding="utf-8") as stream:
        stream.write(json.dumps({"kind": kind, **fields}, sort_keys=True) + "\\n")
"""
        self.ready_tool = self._script(
            "fake_ready.py",
            common
            + """
import sys
event(
    "ready",
    dg_runtime_api=os.environ.get("DG_JIT_USE_RUNTIME_API"),
    dg_test_poison=os.environ.get("DG_TEST_POISON"),
    pythonpath=os.environ.get("PYTHONPATH"),
    sglang_test_poison=os.environ.get("SGLANG_TEST_POISON"),
    tvm_ffi_arch=os.environ.get("TVM_FFI_CUDA_ARCH_LIST"),
)
if os.environ.get("TASK01_TEST_FAIL_READY") == "1":
    raise SystemExit(7)
print(json.dumps({
    "status": "READY",
    "variant": "a1-compiled-nk-v3",
    "contract_sha256": "c" * 64,
    "kernel_harness": {"head": "fixture"},
    "sglang": {"head": "fixture"},
}))
""",
        )
        self.preflight = self._script(
            "fake_preflight.py",
            common
            + """
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--cache-root", type=Path, required=True)
parser.add_argument("--codegen-dir", type=Path, required=True)
parser.add_argument("--ready", type=Path, required=True)
args = parser.parse_args()
event("preflight")
if os.environ.get("TASK01_TEST_FAIL_PREFLIGHT") == "1":
    raise SystemExit(8)
cache = args.cache_root / "deepgemm" / "cache"
cache.mkdir(parents=True)
(cache / "kernel.cubin").write_bytes(b"fixture-cubin")
args.codegen_dir.mkdir()
(args.codegen_dir / "proof.txt").write_text("one-sm\\n")
args.output.write_text(json.dumps({"status": "GPU_PREFLIGHT_PASS"}) + "\\n")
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
record = {
    "task": args.task,
    "candidate": str(args.candidate),
    "mode": args.execution_mode,
    "warmup": args.warmup,
    "repeat": args.repeat,
    "series": args.series,
    "environment": {
        name: os.environ.get(name)
        for name in (
            "CUDA_PATH",
            "DG_JIT_USE_RUNTIME_API",
            "DG_TEST_POISON",
            "KERNEL_HARNESS_PYTHON",
            "PYTHONPATH",
            "SGLANG_TEST_POISON",
            "SGL_DG_TEST_POISON",
            "TRITON_TEST_POISON",
            "TVM_FFI_CUDA_ARCH_LIST",
            "TVM_FFI_TEST_POISON",
        )
    },
}
event("runner", **record)
args.output.write_text(json.dumps(record) + "\\n")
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
m = 16 if record["task"].endswith("_m16") else 32
failed_m = os.environ.get("TASK01_TEST_FAIL_CANDIDATE_M")
passed = not identity and failed_m != str(m)
event("audit", task=record["task"], mode=record["mode"], passed=passed)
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
                "TASK01_DRIVER_TEST_MODE": "1",
                "TASK01_TEST_ROOT": str(self.kernel_harness),
                "TASK01_TEST_SGLANG_ROOT": str(self.sglang),
                "TASK01_TEST_PYTHON": sys.executable,
                "TASK01_TEST_CACHE_ROOT": str(self.cache_root),
                "TASK01_TEST_GPU_LOCK_ROOT": str(self.gpu_lock_root),
                "TASK01_TEST_READY_TOOL": str(self.ready_tool),
                "TASK01_TEST_PREFLIGHT": str(self.preflight),
                "TASK01_TEST_CACHE_TOOL": str(self.cache_tool),
                "TASK01_TEST_RUNNER": str(self.runner),
                "TASK01_TEST_AUDITOR": str(self.auditor),
                "TASK01_TEST_CANDIDATE": str(self.candidate),
                "TASK01_TEST_IDENTITY_CANDIDATE": str(self.identity),
                "TASK01_TEST_NVIDIA_SMI": str(self.nvidia_smi),
                "TASK01_TEST_RUN_ROOT": str(self.run_root),
                "TASK01_TEST_FREE_BYTES": str(MIN_FREE_BYTES + 1),
                "TASK01_TEST_EVENT_LOG": str(self.events),
                "TASK01_FLEXIBLE_GPU_LEASE_SENTINEL": EXPECTED_LEASE_SENTINEL,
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
        completed = self._run(env=self._environment(TASK01_TEST_FAIL_READY="1"))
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

    def test_preflight_failure_consumes_and_seals_exactly_one_attempt(self) -> None:
        completed = self._run(env=self._environment(TASK01_TEST_FAIL_PREFLIGHT="1"))
        self.assertNotEqual(completed.returncode, 0)
        attempt = self.cache_root / "ONE_ATTEMPT_CONSUMED"
        self.assertTrue((attempt / "CLAIMED.json").is_file())
        self.assertTrue((attempt / "FAILED.json").is_file())
        self.assertFalse(attempt.stat().st_mode & stat.S_IWUSR)
        kinds = [event["kind"] for event in self._events()]
        self.assertEqual(kinds[:3], ["ready", "nvidia_smi", "preflight"])
        self.assertNotIn("runner", kinds)

        gpu_calls = kinds.count("nvidia_smi")
        second = self._run()
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("one-attempt sentinel is already consumed", second.stderr)
        self.assertEqual(
            [event["kind"] for event in self._events()].count("nvidia_smi"),
            gpu_calls,
        )

    def test_bundle_creation_failure_seals_claim_before_any_gpu_query(self) -> None:
        self.run_root.mkdir()
        completed = self._run()
        self.assertNotEqual(completed.returncode, 0)
        attempt = self.cache_root / "ONE_ATTEMPT_CONSUMED"
        self.assertTrue((attempt / "CLAIMED.json").is_file())
        failure = json.loads((attempt / "FAILED.json").read_text())
        self.assertEqual(failure["status"], "FAILED")
        self.assertIn("bundle already exists", failure["error"])
        self.assertFalse(attempt.stat().st_mode & stat.S_IWUSR)
        self.assertEqual(
            [event["kind"] for event in self._events()],
            ["ready"],
        )

    def test_portfolio_enforces_timing_identity_and_per_bucket_stop(self) -> None:
        poisoned_names = (
            "CUDA_PATH",
            "DG_JIT_USE_RUNTIME_API",
            "DG_TEST_POISON",
            "KERNEL_HARNESS_PYTHON",
            "PYTHONPATH",
            "SGLANG_TEST_POISON",
            "SGL_DG_TEST_POISON",
            "TRITON_TEST_POISON",
            "TVM_FFI_CUDA_ARCH_LIST",
            "TVM_FFI_TEST_POISON",
        )
        completed = self._run(
            env=self._environment(
                TASK01_TEST_FAIL_CANDIDATE_M="16",
                **{name: "poison" for name in poisoned_names},
            )
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        summary = json.loads((self.run_root / "summary.json").read_text())
        self.assertEqual(summary["status"], "COMPLETE")
        self.assertEqual(summary["terminal_state"], "external-acceptance-candidate")
        self.assertEqual(
            summary["bucket_decisions"]["M16"]["completed_candidate_lanes"],
            1,
        )
        self.assertEqual(
            summary["bucket_decisions"]["M16"]["status"],
            "no-replacement",
        )
        self.assertEqual(
            summary["bucket_decisions"]["M32"]["completed_candidate_lanes"],
            6,
        )
        self.assertEqual(
            summary["bucket_decisions"]["M32"]["status"],
            "local-gates-pass-external-acceptance-pending",
        )
        events = self._events()
        self.assertEqual(
            {
                key: events[0][key]
                for key in (
                    "dg_runtime_api",
                    "dg_test_poison",
                    "pythonpath",
                    "sglang_test_poison",
                    "tvm_ffi_arch",
                )
            },
            {
                "dg_runtime_api": "0",
                "dg_test_poison": None,
                "pythonpath": f"{self.sglang / 'python'}:{self.kernel_harness}",
                "sglang_test_poison": None,
                "tvm_ffi_arch": "10.0",
            },
        )
        runner_events = [event for event in events if event["kind"] == "runner"]
        identity_events = [
            event
            for event in runner_events
            if Path(event["candidate"]).name == "identity.py"
        ]
        candidate_events = [
            event
            for event in runner_events
            if Path(event["candidate"]).name == "candidate.py"
        ]
        self.assertEqual(len(identity_events), len(LANES))
        self.assertEqual(len(candidate_events), 7)
        self.assertEqual(
            {
                (event["warmup"], event["repeat"], event["series"])
                for event in runner_events
            },
            {(TIMING["warmup"], TIMING["repeat"], TIMING["series"])},
        )
        expected_environment = {
            "CUDA_PATH": None,
            "DG_JIT_USE_RUNTIME_API": "0",
            "DG_TEST_POISON": None,
            "KERNEL_HARNESS_PYTHON": sys.executable,
            "PYTHONPATH": f"{self.sglang / 'python'}:{self.kernel_harness}",
            "SGLANG_TEST_POISON": None,
            "SGL_DG_TEST_POISON": None,
            "TRITON_TEST_POISON": None,
            "TVM_FFI_CUDA_ARCH_LIST": "10.0",
            "TVM_FFI_TEST_POISON": None,
        }
        self.assertEqual(
            {
                json.dumps(event["environment"], sort_keys=True)
                for event in runner_events
            },
            {json.dumps(expected_environment, sort_keys=True)},
        )
        environment = json.loads((self.run_root / "environment.json").read_text())
        self.assertTrue(
            set(poisoned_names).issubset(
                environment["sanitized_parent_environment_names"]
            )
        )
        self.assertEqual(
            environment["controlled_child_environment"]["DG_JIT_USE_RUNTIME_API"],
            "0",
        )
        self.assertEqual(
            environment["controlled_child_environment"]["PYTHONPATH"],
            expected_environment["PYTHONPATH"],
        )
        self.assertFalse((self.run_root / "IN_PROGRESS").exists())
        self.assertTrue((self.run_root / "COMPLETE.json").is_file())
        self.assertFalse(self.run_root.stat().st_mode & stat.S_IWUSR)


if __name__ == "__main__":
    unittest.main()
