from __future__ import annotations

import importlib.util
import sqlite3
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = (
    REPO_ROOT
    / "profile/dp-allgather-production-b200-20260722/analysis/nsys_collective_report.py"
)
SPEC = importlib.util.spec_from_file_location("dp_allgather_nsys", REPORT_PATH)
assert SPEC is not None and SPEC.loader is not None
report_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report_module)


class NsightCollectiveReportTest(unittest.TestCase):
    def test_nvlink_metrics_are_summarized_without_calling_them_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "trace.sqlite"
            with sqlite3.connect(database) as connection:
                connection.execute(
                    "CREATE TABLE GPU_METRICS "
                    "(timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)"
                )
                connection.execute(
                    "CREATE TABLE TARGET_INFO_GPU_METRICS "
                    "(metricId INTEGER, metricName TEXT, typeId INTEGER)"
                )
                connection.execute(
                    "INSERT INTO TARGET_INFO_GPU_METRICS VALUES "
                    "(1, 'NVLink TX Requests User Data', 7)"
                )
                connection.executemany(
                    "INSERT INTO GPU_METRICS VALUES (?, 7, 1, ?)",
                    [(100, 10.0), (200, 30.0)],
                )
            report = report_module.build_report(database)

        self.assertEqual(report["gpu_metric_window"]["all_metric_samples"], 2)
        metric = report["nvlink_metric_summaries"][0]
        self.assertEqual(metric["samples"], 2)
        self.assertEqual(metric["mean_value"], 20.0)
        self.assertIn("not byte counters", report["nvlink_metric_interpretation"])


if __name__ == "__main__":
    unittest.main()
