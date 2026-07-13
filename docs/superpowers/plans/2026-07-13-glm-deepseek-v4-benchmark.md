# GLM-5.2 与 DeepSeek-V4-Pro Benchmark 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变评估/计时/正确性框架的前提下，新增 GLM-5.2 与 DeepSeek-V4-Pro 的 47 项算子 catalog、79 个 phase task，以及对应的真实 SGLang 接入/fixture 验证。

**Architecture:** `testbench/operators/dsv4/` 是新增 operator extension 的唯一实现根：catalog 是 47 项来源/状态/shape/**reference 契约**的单一事实来源，extension generator 从它生成新的 task artifact。`llm_flops@ff778438deef9c6302f7b11cf02019e37b50adeb` 只提供可审计的输入/页式 fixture 实现参考，移植后的最小 adapter 留在 extension 内；每个 `reference.py` 仍只调用真实 SGLang dispatch，因而是唯一 correctness oracle 和 latency baseline。既有 harness、evaluator 与 taskgen core 保持不变；唯一框架例外是在 `bin/integrate.py` 追加 DSV4 symbol 的接入 recipe，证明 replayable 候选可以进入真实 SGLang dispatch。

**Tech Stack:** Python 3.12、JSON、PyTorch、SGLang、sgl-kernel、DeepGEMM、Triton、CUPTI、pytest/unittest、远端 `uv` 本地 `.venv`。

## 全局约束

- 只新增 `testbench/operators/dsv4/`、`testbench/tasks/glm_52/`、`testbench/tasks/deepseek_v4_pro/` 及 DSV4 的 `integrate.py` 追加 recipe；不得改 `testbench/harness/`、`bin/evaluate.py`、`bin/selftest.py`、`taskgen/spec.py`、`taskgen/registry.py` 或既有 task。
- `reference.py` 必须逐字等于 `definition.json.reference`，且调用目标机上的真实 SGLang production dispatch；它是唯一 baseline。
- `solution.py` 生成时逐字复制 `reference.py`；后续优化每次只允许编辑一个新 task 的 `solution.py`。
- B200 的 `verda` 是首要测量目标；B300 只做独立兼容性验证，且其 checkout、`.venv`、JIT cache、结果都只能写入 `/mnt/SFS-Shared/users/Agent-lsh/`。
- B200/B300 的 `.baseline_cache.json` 绝不互用；每张卡均以当前 SGLang commit、reference hash 和 timing 参数重新度量 reference。
- 已与生产状态对齐的项目标为 `replayable`；有真实 dispatch 但只构造 paged fixture 的项目标为 `unaligned`，其结果只能标为 `fixture_only`；cubin-only 或无兼容 image/源码的项目标为 `mapping_only`，且不生成 task 或 `solution.py`。
- 当前 `verda-b300` 没有 `uv`，其现有 SFS `.venv` 也不含 torch、SGLang、DeepGEMM、FlashInfer 或 CUPTI。因此 B300 不作为本轮建成的阻塞条件；先完成 B200，再在用户明确批准 SFS 上的环境 bootstrap 后运行 B300 兼容性复核。

## Reference 的生成与验收契约

每个可运行 catalog 项新增 `reference` 对象，包含 SGLang owner/symbol、调用方式
(`return` 或 `inplace`)、fixture 来源（`llm_flops` 的固定 commit/path/adapter）、
layout contract 和 alignment。generator 据此生成 `reference.py`：`get_inputs()` 用固定
seed 创建新输入，`run()` 仅调用该 SGLang production symbol；随后把完全相同的源写入
`definition.json.reference` 和初始 `solution.py`。外部 `llm_flops` 不会被 benchmark
运行时 import，避免 remote checkout、版本漂移或 B300 文件系统状态影响 oracle。

对于 `direct` reference，fixture adapter 构造普通 tensor/参数，并在单测中验证
symbol import、输出结构和原地写入语义。对于 `paged_fixture`，adapter 必须以
FlashMLA/DSA 的 flat paged workspace 为源模型，构造 `req_to_token`、page table、
rebased compressed/SWA index 和 `-1` padding；测试必须验证 page 容量、index 范围、
token→page 映射与 128 对齐，不能仅比对数值输出。`replayable` 再由 `integrate.py`
通过真实 SGLang forward 的 binding/recovery probe 验收；`unaligned` 只运行真实
dispatch 的 fixture probe 并标记 `fixture_only`，不能通过该 probe 获得 drop-in 结论。

---

## Catalog 覆盖表

源工作簿的 47 行必须在 catalog 中各出现一次。期望状态为 38 个 `replayable`、5 个 `unaligned` 和 4 个 `mapping_only`；38 个 replayable catalog 项展开为 74 个 production-aligned task，5 个 unaligned 项各生成一个 fixture task，共 79 个 task（GLM 35 个、DeepSeek 44 个）。

| 模型 | `replayable` | `unaligned` | `mapping_only` |
| --- | --- | --- | --- |
| GLM-5.2 | Token Embedding、RMSNorm、Residual Add + RMSNorm、Fused Q Norm + RoPE、Fused Q/K RoPE、FP8 Quant、Paged-MQA Metadata、Paged-MQA Index Score、Top-K Transform、Sparse Prefill Attention、Dense/Shared FP8 Linear、Router Top-K、MoE Route Align、Grouped Gate/Up、MoE Combine、LM Head、Logits Softcap | Sparse Attention Triton Fallback、MTP Speculative Backend | TRTLLM MoE Alternative、TRTLLM-Gen MoE Alternative |
| DeepSeek-V4-Pro | Token Embedding、RMSNorm、Residual Add + RMSNorm、Fused Q Norm + RoPE、Fused Q/K RoPE、FP8 Quant、Paged-MQA Metadata、Paged-MQA Index Score、Top-K Transform、C4 Compressor、C128 Compressor、MLA Concat K、MLA Concat Absorb Q、Sparse Prefill Attention、Dense/Shared FP8 Linear、Router Top-K、MoE Route Align、Grouped Gate/Up、MoE Combine、LM Head、Logits Softcap | Sparse Attention Triton Fallback、MTP Speculative Backend、mHC / SWA Merge | TRTLLM MoE Alternative、TRTLLM-Gen MoE Alternative |

## Task 1: 建立不可歧义的 DSV4 catalog 与其测试

**Files:**
- Create: `testbench/operators/dsv4/catalog.json`
- Create: `testbench/operators/dsv4/catalog.py`
- Create: `testbench/operators/dsv4/test_catalog.py`

**Interfaces:**
- Consumes: 源工作簿 `GLM5.2_DeepSeekV4_operators_shape_revised.xlsx` 的 47 项精简算子行。
- Produces: `load_catalog() -> list[OperatorEntry]`；每项具有 `id`、`model`、`operator`、`phase_modes`、`dispatch`、`reference`、`status`、`reason`、`b200_support`、`b300_support`、`shapes`、`family`。

- [ ] **Step 1: 写入失败测试，锁定全量覆盖、状态和 B300 限制**

```python
from catalog import load_catalog

def test_catalog_covers_all_47_source_items_once():
    entries = load_catalog()
    assert len(entries) == 47
    assert len({entry.id for entry in entries}) == 47
    assert {entry.status for entry in entries} == {"replayable", "unaligned", "mapping_only"}
    assert sum(entry.status == "replayable" for entry in entries) == 38
    assert sum(entry.status == "unaligned" for entry in entries) == 5
    assert sum(entry.status == "mapping_only" for entry in entries) == 4

def test_sm100_only_sparse_prefill_is_not_scheduled_on_b300():
    entry = next(e for e in load_catalog() if e.id == "glm52-sparse-prefill-attention")
    assert entry.status == "replayable"
    assert entry.b200_support is True
    assert entry.b300_support is False
```

- [ ] **Step 2: 运行测试并确认失败原因是 catalog 尚不存在**

Run: `python3 -m unittest testbench/operators/dsv4/test_catalog.py -v`

Expected: FAIL，提示 `ModuleNotFoundError` 或缺少 `load_catalog`。

- [ ] **Step 3: 实现 JSON catalog 与只读加载器**

`catalog.json` 的每条记录采用下列结构，`shapes` 中直接保存工作簿给出的 prefill/decode/context/expert 数据；不得把 B300 时延写入该文件：

```json
{
  "id": "glm52-token-embedding",
  "model": "glm_52",
  "operator": "Token Embedding",
  "phase_modes": ["prefill", "decode"],
  "dispatch": "torch.nn.functional.embedding",
  "family": "embedding",
  "reference": {
    "kind": "direct",
    "sglang_owner": "python/sglang/...",
    "sglang_symbol": "torch.nn.functional.embedding",
    "call_kind": "return",
    "fixture_source": {"repo": "lixiuhong/llm_flops", "commit": "ff778438deef9c6302f7b11cf02019e37b50adeb", "path": "...", "adapter": "..."},
    "layout_contract": "ordinary",
    "alignment": "replayable"
  },
  "status": "replayable",
  "b200_support": true,
  "b300_support": true,
  "shapes": {"prefill_M": [1, 128, 2048, 8192, 16384], "decode_M": [1, 4, 16, 32, 64, 128], "vocab": 129280, "hidden": 6144}
}
```

`catalog.py` 只读取 JSON、转换为不可变 dataclass，并在加载时拒绝重复 `id`、非法状态或 `replayable` 缺少 dispatch/family/shapes/reference 的条目；它还拒绝没有 SGLang owner/symbol、无效 call kind、或 paged fixture 缺少 layout contract 的 reference。

- [ ] **Step 4: 运行 catalog 测试并确认通过**

Run: `python3 -m unittest testbench/operators/dsv4/test_catalog.py -v`

Expected: PASS；47 项恰好覆盖，状态计数为 `38/5/4`。

- [ ] **Step 5: 提交 catalog**

```bash
git add testbench/operators/dsv4/catalog.json testbench/operators/dsv4/catalog.py testbench/operators/dsv4/test_catalog.py
git commit -m "feat: add DSV4 operator catalog"
```

## Task 2: 以测试驱动方式实现 operator extension generator 与 79 个 task artifact

**Files:**
- Create: `testbench/operators/dsv4/generate.py`
- Create: `testbench/operators/dsv4/recipes.py`
- Create: `testbench/operators/dsv4/test_generate.py`
- Create: 下面“精确生成目录”中的 79 个目录，每个目录均含 `{definition.json,reference.py,solution.py,workload.jsonl,task.json,run.sh}`。

**Interfaces:**
- Consumes: `load_catalog()` 中全部 `replayable` 条目和 recipe source。
- Produces: `emit_tasks(repo_root: Path) -> list[Path]`，精确返回 79 个 task 目录；每个 task 保持现有六文件契约。

**精确生成目录：**

```text
testbench/tasks/glm_52/token_embedding_prefill
testbench/tasks/glm_52/token_embedding_decode
testbench/tasks/glm_52/rmsnorm_prefill
testbench/tasks/glm_52/rmsnorm_decode
testbench/tasks/glm_52/fused_add_rmsnorm_prefill
testbench/tasks/glm_52/fused_add_rmsnorm_decode
testbench/tasks/glm_52/fused_q_norm_rope_prefill
testbench/tasks/glm_52/fused_q_norm_rope_decode
testbench/tasks/glm_52/fused_qk_rope_prefill
testbench/tasks/glm_52/fused_qk_rope_decode
testbench/tasks/glm_52/fp8_quant_prefill
testbench/tasks/glm_52/fp8_quant_decode
testbench/tasks/glm_52/paged_mqa_metadata_prefill
testbench/tasks/glm_52/paged_mqa_metadata_decode
testbench/tasks/glm_52/paged_mqa_index_score_prefill
testbench/tasks/glm_52/paged_mqa_index_score_decode
testbench/tasks/glm_52/topk_transform_512_prefill
testbench/tasks/glm_52/topk_transform_512_decode
testbench/tasks/glm_52/sparse_prefill_attention_prefill
testbench/tasks/glm_52/dense_shared_fp8_linear_prefill
testbench/tasks/glm_52/dense_shared_fp8_linear_decode
testbench/tasks/glm_52/router_topk_softmax_prefill
testbench/tasks/glm_52/router_topk_softmax_decode
testbench/tasks/glm_52/moe_route_align_prefill
testbench/tasks/glm_52/moe_route_align_decode
testbench/tasks/glm_52/routed_moe_gateup_grouped_prefill
testbench/tasks/glm_52/routed_moe_gateup_grouped_decode
testbench/tasks/glm_52/moe_combine_sum_prefill
testbench/tasks/glm_52/moe_combine_sum_decode
testbench/tasks/glm_52/lm_head_prefill
testbench/tasks/glm_52/lm_head_decode
testbench/tasks/glm_52/logits_softcap_prefill
testbench/tasks/glm_52/logits_softcap_decode
testbench/tasks/glm_52/sparse_attention_triton_fallback_decode
testbench/tasks/glm_52/mtp_speculative_backend_decode
testbench/tasks/deepseek_v4_pro/token_embedding_prefill
testbench/tasks/deepseek_v4_pro/token_embedding_decode
testbench/tasks/deepseek_v4_pro/rmsnorm_prefill
testbench/tasks/deepseek_v4_pro/rmsnorm_decode
testbench/tasks/deepseek_v4_pro/fused_add_rmsnorm_prefill
testbench/tasks/deepseek_v4_pro/fused_add_rmsnorm_decode
testbench/tasks/deepseek_v4_pro/fused_q_norm_rope_prefill
testbench/tasks/deepseek_v4_pro/fused_q_norm_rope_decode
testbench/tasks/deepseek_v4_pro/fused_qk_rope_prefill
testbench/tasks/deepseek_v4_pro/fused_qk_rope_decode
testbench/tasks/deepseek_v4_pro/fp8_quant_prefill
testbench/tasks/deepseek_v4_pro/fp8_quant_decode
testbench/tasks/deepseek_v4_pro/paged_mqa_metadata_prefill
testbench/tasks/deepseek_v4_pro/paged_mqa_metadata_decode
testbench/tasks/deepseek_v4_pro/paged_mqa_index_score_prefill
testbench/tasks/deepseek_v4_pro/paged_mqa_index_score_decode
testbench/tasks/deepseek_v4_pro/topk_transform_512_prefill
testbench/tasks/deepseek_v4_pro/topk_transform_512_decode
testbench/tasks/deepseek_v4_pro/c4_compressor_prefill
testbench/tasks/deepseek_v4_pro/c4_compressor_decode
testbench/tasks/deepseek_v4_pro/c128_compressor_prefill
testbench/tasks/deepseek_v4_pro/c128_compressor_decode
testbench/tasks/deepseek_v4_pro/mla_concat_k_prefill
testbench/tasks/deepseek_v4_pro/mla_concat_k_decode
testbench/tasks/deepseek_v4_pro/mla_concat_absorb_q_prefill
testbench/tasks/deepseek_v4_pro/mla_concat_absorb_q_decode
testbench/tasks/deepseek_v4_pro/sparse_prefill_attention_prefill
testbench/tasks/deepseek_v4_pro/dense_shared_fp8_linear_prefill
testbench/tasks/deepseek_v4_pro/dense_shared_fp8_linear_decode
testbench/tasks/deepseek_v4_pro/router_topk_softmax_prefill
testbench/tasks/deepseek_v4_pro/router_topk_softmax_decode
testbench/tasks/deepseek_v4_pro/moe_route_align_prefill
testbench/tasks/deepseek_v4_pro/moe_route_align_decode
testbench/tasks/deepseek_v4_pro/routed_moe_gateup_grouped_prefill
testbench/tasks/deepseek_v4_pro/routed_moe_gateup_grouped_decode
testbench/tasks/deepseek_v4_pro/moe_combine_sum_prefill
testbench/tasks/deepseek_v4_pro/moe_combine_sum_decode
testbench/tasks/deepseek_v4_pro/lm_head_prefill
testbench/tasks/deepseek_v4_pro/lm_head_decode
testbench/tasks/deepseek_v4_pro/logits_softcap_prefill
testbench/tasks/deepseek_v4_pro/logits_softcap_decode
testbench/tasks/deepseek_v4_pro/sparse_attention_triton_fallback_decode
testbench/tasks/deepseek_v4_pro/mtp_speculative_backend_decode
testbench/tasks/deepseek_v4_pro/mhc_swa_merge_decode
```

- [ ] **Step 1: 写入失败测试，锁定多变量 workload 与 solution 初始语义**

```python
def test_emit_tasks_preserves_all_variable_axes(tmp_path):
    paths = emit_tasks(tmp_path)
    assert len(paths) == 79
    topk = tmp_path / "testbench/tasks/glm_52/dsa_topk_transform_decode/workload.jsonl"
    first = json.loads(topk.read_text().splitlines()[0])
    assert first["axes"] == {"M": 16, "context": 4096}

def test_initial_solution_is_exact_reference_copy(tmp_path):
    task = next(p for p in emit_tasks(tmp_path) if p.name == "fused_q_norm_rope_prefill")
    assert (task / "solution.py").read_bytes() == (task / "reference.py").read_bytes()
    assert json.loads((task / "definition.json").read_text())["reference"] == (task / "reference.py").read_text()
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python3 -m unittest testbench/operators/dsv4/test_generate.py -v`

Expected: FAIL，提示 `emit_tasks` 尚未定义。

- [ ] **Step 3: 实现 generator，且不触碰 `TaskSpec.write_task()`**

`generate.py` 必须直接渲染已有 task contract；它不导入、不修改 `testbench.taskgen.spec`。
每个 workload 行写出全部变量轴、custom 输入占位和完整 tolerance，例如：

```python
line = {
    "uuid": f"{entry.id}-{phase}-{index:05d}",
    "axes": axes,
    "inputs": {name: {"type": "custom"} for name in recipe.inputs},
    "tolerance": recipe.tolerance,
}
```

`recipes.py` 必须仅定义真实 SGLang dispatch 的 `get_inputs()`/`run()` source：复用已有 embedding、rmsnorm、fused-add-rmsnorm、FP8 quant、router、route-align、grouped-MoE、moe-sum、LM head、softcap 的接口约定；新增 DSV4 recipe 覆盖 `fused_q_norm_rope`、`fused_rope_inplace`、`get_paged_mqa_logits_metadata`、`fp8_mqa_logits`、`topk_transform_512_v2`、`compress_forward`、`concat_mla_k`、`concat_mla_absorb_q` 和 B200 FlashMLA sparse prefill。所有 `run()` 必须调用 catalog 指定的 production symbol，不能以 PyTorch 参考实现替代。

每个生成出的 `task.json` 必须把 catalog 的 `b200_support`、`b300_support` 和 `status`（写为 `alignment`）透传为 metadata，使 B300 调度器无需查看外部工作簿即可跳过不兼容 task，并使结果汇总可以区分 production-aligned 与 fixture-only 数据。

- [ ] **Step 4: 运行 extension 单测与框架 structural selftest**

Run: `python3 -m unittest testbench/operators/dsv4/test_catalog.py testbench/operators/dsv4/test_generate.py -v`

Expected: PASS；79 个 task、reference/solution 字节相同、变量轴完整。

Run: `python3 testbench/bin/selftest.py`

Expected: PASS；既有 82 个 task 加新增 79 个 task 均为 `0 problems`。

- [ ] **Step 5: 提交生成器、recipe 与生成的 task artifact**

```bash
git add testbench/operators/dsv4 testbench/tasks/glm_52 testbench/tasks/deepseek_v4_pro
git commit -m "feat: add GLM and DeepSeek V4 operator tasks"
```

## Task 3: 添加 DSV4 的真实 SGLang 接入验证

**Files:**
- Modify: `testbench/bin/integrate.py:689-776`
- Create: `testbench/operators/dsv4/test_integration_contract.py`

**Interfaces:**
- Consumes: 74 个生成 task 的 `family`、最小 workload axes、reference 的真实 dispatch 绑定。
- Produces: `python testbench/bin/integrate.py testbench/tasks/glm_52/fused_q_norm_rope_decode` 在 replayable task 上只在候选实际被 SGLang forward 调用、输出匹配且 symbol 已恢复时退出 `0`。

- [ ] **Step 1: 写入失败测试，要求 DSV4 family 都有 integration recipe**

```python
from integrate import RECIPES

def test_every_replayable_dsv4_family_has_a_recipe():
    assert {
        "dsv4-qnorm-rope", "dsv4-rope", "dsv4-paged-mqa-metadata",
        "dsv4-mqa-logits", "dsv4-topk-transform", "dsv4-compress",
        "dsv4-concat-mla-k", "dsv4-concat-mla-absorb-q", "dsv4-sparse-prefill"
    } <= RECIPES.keys()
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python3 -m unittest testbench/operators/dsv4/test_integration_contract.py -v`

Expected: FAIL，缺少上述 DSV4 family 注册。

- [ ] **Step 3: 仅追加 DSV4 recipe 与注册项**

在 `integrate.py` 的 DSA recipe 区域之后新增 `_DSV4_JIT` 映射与 `_integ_dsv4_jit()`：它从 task 载入 `reference.py`、创建相同输入副本、保存并替换 reference module 中绑定的 symbol、驱动 reference 的真实 forward、计数 probe 调用、恢复原 symbol，最后运行 candidate 并复用现有 `_compare()`。每个 DSV4 family 的真实 forward 必须来自对应 SGLang module；不能修改任何现有 `RECIPES` handler 或 evaluator 语义。

- [ ] **Step 4: 运行 recipe 注册测试与 B200 上的 representative integration 测试**

Run: `python3 -m unittest testbench/operators/dsv4/test_integration_contract.py -v`

Expected: PASS。

Run on `verda`: `.venv/bin/python testbench/bin/integrate.py testbench/tasks/glm_52/fused_q_norm_rope_decode`

Expected: exit `0`，输出 candidate invoked、match 和 restored。

- [ ] **Step 5: 提交最小接入扩展**

```bash
git add testbench/bin/integrate.py testbench/operators/dsv4/test_integration_contract.py
git commit -m "feat: integrate DSV4 operator tasks with SGLang"
```

## Task 4: 验证 unaligned fixture 与 mapping-only 边界不被混淆

**Files:**
- Create: `testbench/operators/dsv4/test_nonreplayable.py`
- Create: `testbench/operators/dsv4/REPORT.md`

**Interfaces:**
- Consumes: 47 项 catalog。
- Produces: 人和工具均可读的状态报告；列出 38 个 replayable、5 个 unaligned fixture 与 4 个 mapping-only 的精确边界。

- [ ] **Step 1: 写入失败测试，允许 unaligned task、禁止 mapping-only task**

```python
def test_mapping_only_entries_have_no_task_directory(tmp_path):
    emit_tasks(tmp_path)
    for entry in load_catalog():
        if entry.status == "mapping_only":
            assert not task_path_for(entry, "decode", tmp_path).exists()

def test_unaligned_mtp_uses_a_paged_metadata_fixture(tmp_path):
    emit_tasks(tmp_path)
    task = task_path_for_id("glm52-mtp-speculative-backend", tmp_path)
    assert "req_to_token" in (task / "definition.json").read_text()
    assert "decode_cuda_graph_metadata" in (task / "reference.py").read_text()
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python3 -m unittest testbench/operators/dsv4/test_nonreplayable.py -v`

Expected: FAIL，`task_path_for_id` 或 unaligned fixture 尚未实现。

- [ ] **Step 3: 实现状态过滤与报告**

报告必须逐项列出：两个模型的 Sparse Triton fallback 和 MTP 为 `unaligned`；DeepSeek mHC/SWA 为 `unaligned`；两模型各自的 TRTLLM/Gen alternative 为 `mapping_only`。MTP fixture 必须使用实际的 `req_to_token`、batch page-table 容量、decode/target-verify metadata 约定；Sparse fixture 必须使用 FlashMLA/DSA 的 paged KV 和 index 布局。B200 可回放、B300 无 kernel image 的 Sparse Prefill Attention 保持 `replayable`，并在兼容矩阵标记 `B300=false`。

- [ ] **Step 4: 运行测试和 structural selftest**

Run: `python3 -m unittest testbench/operators/dsv4/test_nonreplayable.py -v && python3 testbench/bin/selftest.py`

Expected: PASS；只存在 79 个新增 task，全部 task `0 problems`。

- [ ] **Step 5: 提交不可运行项边界与报告**

```bash
git add testbench/operators/dsv4/test_nonreplayable.py testbench/operators/dsv4/REPORT.md
git commit -m "docs: record DSV4 benchmark coverage boundaries"
```

## Task 5: 在 B200 首先建立真实 SGLang baseline 与接入证据

**Files:**
- Create on `verda`: `/home/Agent-lsh/repo/kernel-harness/testbench/harness.env`
- Create on `verda`: `/home/Agent-lsh/repo/kernel-harness/testbench/operators/dsv4/results/b200/`
- Create: `testbench/operators/dsv4/results/README.md`

**Interfaces:**
- Consumes: 已同步的 commit、B200、仓库本地 `.venv`、`SGLANG_DIR`。
- Produces: 每个 task 的实时 reference baseline cache、完整 `VERDICT_JSON`、hardware metadata；replayable task 另有 production integration 输出，unaligned task 另有 fixture 约定输出；不将结果提交进 task 目录的 source artifact。

- [ ] **Step 1: 执行 B200 环境预检**

Run on `verda`:

```bash
cd /home/Agent-lsh/repo/kernel-harness
printf 'SGLANG_DIR=/root/repo/sglang\nCUDA_HOME=/usr/local/cuda\n' > testbench/harness.env
./testbench/setup_env.sh
.venv/bin/python testbench/bin/check_env.py
python3 testbench/bin/selftest.py
```

Expected: `check_env.py` 与 selftest 成功；环境不满足时停止，不开始 benchmark。

- [ ] **Step 2: 对每个 runnable task 执行失败优先的正确性 gate**

Run on `verda`:

```bash
find testbench/tasks/glm_52 testbench/tasks/deepseek_v4_pro -mindepth 1 -maxdepth 1 -type d -print0 | while IFS= read -r -d '' task_dir; do
  .venv/bin/python testbench/bin/evaluate.py "$task_dir" --max-workloads 1 --no-baseline || exit $?
done
```

Expected: 初始 solution 与 reference 相同，79 个 task 全部正确；任何 import/symbol/shape 错误先修 task extension，不改 evaluator。

- [ ] **Step 3: 建立权威 B200 baseline 并验证真实接入**

Run on `verda` for every replayable task:

```bash
find testbench/tasks/glm_52 testbench/tasks/deepseek_v4_pro -mindepth 1 -maxdepth 1 -type d -print0 | while IFS= read -r -d '' task_dir; do
  grep -q '"alignment": "replayable"' "${task_dir}/task.json" || continue
  .venv/bin/python testbench/bin/evaluate.py "$task_dir" --repeat 3 --refresh-baseline || exit $?
  .venv/bin/python testbench/bin/integrate.py "$task_dir" || exit $?
done
```

Run on `verda` for every unaligned task:

```bash
find testbench/tasks/glm_52 testbench/tasks/deepseek_v4_pro -mindepth 1 -maxdepth 1 -type d -print0 | while IFS= read -r -d '' task_dir; do
  grep -q '"alignment": "unaligned"' "${task_dir}/task.json" || continue
  .venv/bin/python testbench/bin/evaluate.py "$task_dir" --repeat 3 --refresh-baseline || exit $?
done
```

Expected: baseline 来自真实 SGLang fixture reference；初始 solution 正确但不要求比 baseline 快；replayable task 的 integration 全部通过，unaligned task 的报告固定标注 `fixture_only`，不能写入生产 speedup 汇总。

- [ ] **Step 4: 保存可审计的 B200 结果索引**

将每个命令 stdout、`VERDICT_JSON`、GPU/driver/CUDA/SGLang commit、reference hash、iteration 参数写入时间戳目录；`results/README.md` 只说明结果根目录格式和复现命令，不硬编码性能数字。

- [ ] **Step 5: 提交结果格式说明，不提交机器 cache 或大日志**

```bash
git add testbench/operators/dsv4/results/README.md
git commit -m "docs: document B200 DSV4 benchmark evidence"
```

## Task 6: 取得明确授权后，用 B300 做兼容性复核，不复制 B200 baseline

**Files:**
- Create on `verda-b300`: `/mnt/SFS-Shared/users/Agent-lsh/kernel-harness-dsv4/`
- Create on `verda-b300`: `/mnt/SFS-Shared/users/Agent-lsh/kernel-harness-dsv4/results/b300/`

**Interfaces:**
- Consumes: 同一 source commit、独立的 SFS-backed `.venv` 和 B300。
- Produces: 独立 B300 正确性/性能证据，仅覆盖 `b300_support=true` 的 runnable task。

- [ ] **Step 1: 从 B200 同步源码到 SFS，并在 B300 上 bootstrap 环境**

Run on `verda`:

```bash
rsync -a --delete --exclude '.venv' --exclude '.baseline_cache.json' /home/Agent-lsh/repo/kernel-harness/ /mnt/SFS-Shared/users/Agent-lsh/kernel-harness-dsv4/
```

Run on `verda-b300` only after placing an approved `uv` executable on SFS:

```bash
cd /mnt/SFS-Shared/users/Agent-lsh/kernel-harness-dsv4
PATH=/mnt/SFS-Shared/users/Agent-lsh/tools/bin:$PATH ./testbench/setup_env.sh
.venv/bin/python testbench/bin/check_env.py
```

Expected: 所有写入发生在 SFS；不向已满根盘创建 checkout、venv 或 JIT cache。若 `uv` bootstrap 或 `check_env.py` 失败，记录 B300 为 `environment_unavailable` 并停止，不修改 benchmark source 或 B200 结果。

- [ ] **Step 2: 仅跑 B300 兼容 task 的正确性与 baseline**

Run on `verda-b300`:

```bash
find testbench/tasks/glm_52 testbench/tasks/deepseek_v4_pro -mindepth 1 -maxdepth 1 -type d -print0 | while IFS= read -r -d '' task_dir; do
  grep -q '"b300_support": true' "${task_dir}/task.json" || continue
  .venv/bin/python testbench/bin/evaluate.py "$task_dir" --max-workloads 1 --no-baseline || exit $?
  .venv/bin/python testbench/bin/evaluate.py "$task_dir" --repeat 3 --refresh-baseline || exit $?
done
```

Expected: 每个 B300 baseline 独立生成；SM100-only Sparse Prefill task 被 catalog scheduler 跳过并记录 `unsupported_on_sm103`，不是失败。

- [ ] **Step 3: 保存兼容矩阵并复核不混用 baseline**

检查 B300 的 `.baseline_cache.json` 只位于 SFS checkout，且 B200 结果目录没有被读取或复制；结果报告以 GPU 名称、driver、CUDA、SGLang commit 分组。

- [ ] **Step 4: 更新 B300 兼容性结论**

只提交源码/文档中的兼容性规则变化；不提交 B300 `.baseline_cache.json`、Triton/DeepGEMM JIT cache 或原始日志。

---

## 计划自检

- 覆盖性：Task 1 的 47 项表、Task 2 的 79 个 task、Task 4 的 5 个 unaligned 与 4 个 mapping-only、Task 5/6 的 B200/B300 证据分别覆盖了所有设计要求。
- 占位符：经扫描，计划不含未定义步骤。
- 一致性：所有 task 的 source 只由 catalog/recipe 生成；reference 是唯一 baseline；solution 初始复制 reference；B200/B300 cache 隔离；integration 只为新增 DSV4 symbol 追加 recipe。
