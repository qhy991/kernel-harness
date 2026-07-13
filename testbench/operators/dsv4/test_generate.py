"""Generator contract for DSV4 task artifacts."""

import json
from pathlib import Path
import unittest

from testbench.operators.dsv4.generate import emit_tasks


class GenerateTest(unittest.TestCase):
    def test_emits_79_complete_task_contracts(self) -> None:
        with self.subTest("all catalog phases"):
            root = Path(self._tmpdir())
            tasks = emit_tasks(root)
            self.assertEqual(len(tasks), 79)

            for task in tasks:
                self.assertEqual(
                    {path.name for path in task.iterdir()},
                    {"definition.json", "reference.py", "solution.py", "task.json", "workload.jsonl", "run.sh"},
                )
                self.assertEqual((task / "reference.py").read_bytes(), (task / "solution.py").read_bytes())
                definition = json.loads((task / "definition.json").read_text())
                self.assertEqual(definition["reference"], (task / "reference.py").read_text())

    def test_preserves_workbook_sweeps_and_alignment_metadata(self) -> None:
        root = Path(self._tmpdir())
        emit_tasks(root)

        embedding = root / "testbench/tasks/glm_52/token_embedding_prefill"
        sweep = [json.loads(line)["axes"] for line in (embedding / "workload.jsonl").read_text().splitlines()]
        self.assertEqual(sweep, [{"M": value} for value in (1, 128, 2048, 8192, 16384)])

        topk = root / "testbench/tasks/deepseek_v4_pro/dsa_topk_transform_512_decode"
        topk_workload = json.loads((topk / "workload.jsonl").read_text().splitlines()[0])
        self.assertEqual(topk_workload["axes"], {"M": 16})
        self.assertEqual(json.loads((topk / "task.json").read_text())["alignment"], "replayable")

        mtp = root / "testbench/tasks/glm_52/mtp_speculative_backend_decode"
        self.assertEqual(json.loads((mtp / "task.json").read_text())["alignment"], "unaligned")

    def _tmpdir(self) -> str:
        import tempfile

        return tempfile.mkdtemp(prefix="dsv4-generate-")


if __name__ == "__main__":
    unittest.main()
