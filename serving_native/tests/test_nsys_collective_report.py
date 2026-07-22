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
WINDOW_QUERY_PATH = (
    REPO_ROOT
    / "profile/dp-allgather-production-b200-20260722/analysis/nvlink_kernel_window.sql"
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

    def test_kernel_window_correlation_is_scoped_to_the_launch_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "trace.sqlite"
            with sqlite3.connect(database) as connection:
                connection.executescript(
                    """
                    CREATE TABLE StringIds (id INTEGER, value TEXT);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                        start INTEGER, end INTEGER, globalTid INTEGER,
                        correlationId INTEGER, nameId INTEGER
                    );
                    CREATE TABLE NVTX_EVENTS (
                        start INTEGER, end INTEGER, globalTid INTEGER, text TEXT
                    );
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                        deviceId INTEGER, start INTEGER, end INTEGER,
                        correlationId INTEGER, globalPid INTEGER, shortName INTEGER
                    );
                    CREATE TABLE TARGET_INFO_GPU_METRICS (
                        typeId INTEGER, metricId INTEGER, metricName TEXT
                    );
                    CREATE TABLE GPU_METRICS (
                        timestamp INTEGER, typeId INTEGER, metricId INTEGER,
                        value REAL
                    );
                    INSERT INTO StringIds VALUES
                        (1, 'cudaGraphLaunch_v10000'),
                        (2, 'ncclDevKernel_AllGather_RING_LL');
                    INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                        (10, 20, ((100 << 24) | 7), 42, 1);
                    INSERT INTO NVTX_EVENTS VALUES
                        (0, 30, ((100 << 24) | 7), 'serving_native:reference:0');
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                        (0, 100, 200, 42, (100 << 24), 2),
                        (0, 300, 400, 42, (101 << 24), 2);
                    INSERT INTO TARGET_INFO_GPU_METRICS VALUES
                        (7, 1, 'NVLink TX Requests User Data');
                    INSERT INTO GPU_METRICS VALUES
                        (150, 7, 1, 10.0),
                        (350, 7, 1, 99.0);
                    """
                )
                rows = connection.execute(WINDOW_QUERY_PATH.read_text()).fetchall()

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2], 1)
        self.assertEqual(rows[0][3], 10.0)
        self.assertEqual(rows[0][4], 10.0)


if __name__ == "__main__":
    unittest.main()
