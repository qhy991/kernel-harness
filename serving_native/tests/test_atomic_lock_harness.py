from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_HARNESS = (
    ROOT / "profile" / "dp-allgather-production-b200-20260722" / "harness"
)
TP4_SCRIPTS = (
    CAMPAIGN_HARNESS / "run_tp4_diagnostic.sh",
    CAMPAIGN_HARNESS / "run_tp4_profile.sh",
)
INTENT_LOCK = "8:/home/qinhaiyan/glm52-goal-runs/locks/all4.intent.lock"
FIRST_GPU_LOCK = "9:/home/qinhaiyan/glm52-goal-runs/locks/gpu0.lock"


class AtomicFourGpuLauncherTest(unittest.TestCase):
    def test_launchers_require_inherited_atomic_intent_lock(self):
        for script in TP4_SCRIPTS:
            with self.subTest(script=script.name):
                source = script.read_text()
                self.assertIn(INTENT_LOCK, source)
                self.assertIn(FIRST_GPU_LOCK, source)
                self.assertLess(source.index(INTENT_LOCK), source.index(FIRST_GPU_LOCK))
                self.assertIn('exec "${LOCK}" bash "$0" "$@"', source)


if __name__ == "__main__":
    unittest.main()
