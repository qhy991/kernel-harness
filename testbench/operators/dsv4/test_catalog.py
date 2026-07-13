"""Executable source-of-truth checks for the DSV4 operator catalog."""

import unittest

from testbench.operators.dsv4.catalog import load_catalog


class CatalogTest(unittest.TestCase):
    def test_covers_each_workbook_operator_exactly_once(self) -> None:
        entries = load_catalog()

        self.assertEqual(len(entries), 47)
        self.assertEqual(len({entry.id for entry in entries}), 47)
        self.assertEqual(
            {entry.id for entry in entries},
            {
                *{
                    f"glm52-{operator}"
                    for operator in (
                        "token-embedding", "rmsnorm", "residual-add-rmsnorm",
                        "fused-q-norm-rope", "fused-qk-rope-inplace",
                        "per-token-group-fp8-quant", "dsa-paged-mqa-metadata",
                        "dsa-paged-mqa-index-score", "dsa-topk-transform-512-v2",
                        "sparse-prefill-attention", "sparse-attention-triton-fallback",
                        "dense-shared-fp8-linear", "router-topk-softmax", "moe-route-align",
                        "routed-moe-grouped-gate-up", "moe-combine-sum", "lm-head",
                        "logits-softcap", "mtp-speculative-backend", "trtllm-moe-alternative",
                        "trtllm-gen-moe-alternative",
                    )
                },
                *{
                    f"deepseek-v4-pro-{operator}"
                    for operator in (
                        "token-embedding", "rmsnorm", "residual-add-rmsnorm",
                        "fused-q-norm-rope", "fused-qk-rope-inplace",
                        "per-token-group-fp8-quant", "dsa-paged-mqa-metadata",
                        "dsa-paged-mqa-index-score", "dsa-topk-transform-512-v2",
                        "c4-compressor", "c128-compressor", "mla-concat-k",
                        "mla-concat-absorb-q", "sparse-prefill-attention",
                        "sparse-attention-triton-fallback", "dense-shared-fp8-linear",
                        "router-topk-softmax", "moe-route-align", "routed-moe-grouped-gate-up",
                        "moe-combine-sum", "lm-head", "logits-softcap",
                        "mtp-speculative-backend", "mhc-swa-merge", "trtllm-moe-alternative",
                        "trtllm-gen-moe-alternative",
                    )
                },
            },
        )

    def test_status_counts_and_sparse_b300_boundary(self) -> None:
        entries = load_catalog()

        self.assertEqual(sum(entry.status == "replayable" for entry in entries), 38)
        self.assertEqual(sum(entry.status == "unaligned" for entry in entries), 5)
        self.assertEqual(sum(entry.status == "mapping_only" for entry in entries), 4)
        for entry in entries:
            if entry.operator == "Sparse Prefill Attention":
                self.assertTrue(entry.b200_support)
                self.assertFalse(entry.b300_support)

    def test_every_runnable_entry_has_an_auditable_reference_contract(self) -> None:
        for entry in load_catalog():
            if entry.status == "mapping_only":
                self.assertIsNone(entry.reference)
                continue

            self.assertIsNotNone(entry.reference)
            self.assertTrue(entry.reference.sglang_owner.startswith("python/sglang/"))
            self.assertTrue(entry.reference.sglang_symbol)
            self.assertIn(entry.reference.kind, {"direct", "paged_fixture"})
            self.assertIn(entry.reference.call_kind, {"return", "inplace"})
            self.assertIn(
                entry.reference.fixture_source.repo,
                {"lixiuhong/llm_flops", "b300_operator_sweep"},
            )
            if entry.reference.fixture_source.repo == "lixiuhong/llm_flops":
                self.assertEqual(
                    entry.reference.fixture_source.commit,
                    "ff778438deef9c6302f7b11cf02019e37b50adeb",
                )
            self.assertEqual(entry.reference.alignment, entry.status)


if __name__ == "__main__":
    unittest.main()
