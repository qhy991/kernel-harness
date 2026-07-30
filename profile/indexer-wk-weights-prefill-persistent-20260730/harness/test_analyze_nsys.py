"""Unit checks for Task-13 Nsys launch-shape classification."""

from __future__ import annotations

import unittest

from analyze_nsys import role


def row(name: str, grid: tuple[int, int, int]) -> dict[str, str]:
    return {
        "Name": name,
        "GrdX": str(grid[0]),
        "GrdY": str(grid[1]),
        "GrdZ": str(grid[2]),
        "BlkX": "256",
        "BlkY": "1",
        "BlkZ": "1",
    }


class RoleTest(unittest.TestCase):
    def test_nsys_abbreviated_candidate_kernel(self) -> None:
        for grid in ((5, 32, 1), (3, 32, 1)):
            with self.subTest(grid=grid):
                self.assertEqual(
                    role(
                        row("task13-candidate-ab/device_kernel", grid),
                        "candidate",
                    ),
                    "wk_weights_proj",
                )

    def test_stock_projection(self) -> None:
        self.assertEqual(
            role(
                row("task13-stock-ab/nvjet_sm100_tst", (128, 1, 1)),
                "stock",
            ),
            "wk_weights_proj",
        )

    def test_wrong_candidate_launch_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            role(
                row("task13-candidate-ab/device_kernel", (160, 1, 1)),
                "candidate",
            )


if __name__ == "__main__":
    unittest.main()
