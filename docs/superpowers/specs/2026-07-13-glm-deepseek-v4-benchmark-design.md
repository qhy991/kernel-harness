# GLM-5.2 与 DeepSeek-V4-Pro Benchmark 设计

## 目标

为 B300 算子清单中的 47 个 GLM-5.2 / DeepSeek-V4-Pro 项目建立完整、可追溯的
benchmark catalog，同时诚实地区分可独立回放的内核、依赖运行时状态的路径和仅有
二进制实现的路径。`verda` 上的 B200 是首要 benchmark 目标；`verda-b300` 上的
B300 用于兼容性验证。

## 框架边界

本次只扩充 GLM-5.2 和 DeepSeek-V4-Pro 算子，不修改现有 benchmark 框架逻辑。
下列文件和目录是冻结边界：`testbench/harness/`、`testbench/bin/evaluate.py`、
`testbench/bin/selftest.py`、`testbench/taskgen/spec.py`、`testbench/taskgen/registry.py`
以及所有已有 task。新增内容只能是这两个模型的 operator catalog、operator 专属
recipe 和新 task 目录。

唯一的例外是 `testbench/bin/integrate.py`：允许为 GLM-5.2 / DeepSeek-V4-Pro 的
新增 dispatch symbol 追加 operator-specific integration recipe 与注册项。该改动只可
调用新增 task 的 `run(...)`，绑定并恢复对应 SGLang symbol，驱动真实 SGLang 前向；
不得改变已有 family 的 recipe、通用验收流程、计时或正确性判断。

现有 evaluator 不依赖单一 `M` 轴：它从每条 `workload.jsonl` 的 `axes` 读取完整
变量集合，`harness.inputs.resolve_axes` 也能解析多个变量轴与表达式。因此 context、
batch、专家数等 shape 可以作为新增 operator task 的数据直接写入，无需改 evaluator
或计时/正确性逻辑。

现有 `TaskSpec.write_task()` 只会写出 `{"M": m}` 的 workload，不能生成多变量的
DSV4 shape。为保持框架冻结，新增算子不改变这个通用 writer；operator extension
从 catalog 生成自身 task artifact，并写出符合既有 task contract 的
`definition.json`、`workload.jsonl` 等文件。生成后的 task 仍由原封不动的
`selftest.py`、`evaluate.py` 和 harness 执行。

## 单一事实来源

shape 清单的唯一来源是
`/Users/lishuaiheng/Project/sglang/outputs/b300_operator_sweep/20260710-090329/GLM5.2_DeepSeekV4_operators_shape_revised.xlsx`，其中使用精简算子目录和
`GLM-5.2任务Shape` 页。工作簿中的 B300 时延只用于选取 shape，绝不写入任何
benchmark 的比较分母。

每个可运行任务的语义 oracle 都是其对应的实时 SGLang 调度符号。`reference.py`
必须和 `definition.json` 内嵌的 reference 字节完全相同，并同时充当正确性 oracle
和被测基线。

## Reference 实现计划

`llm_flops` 是本次 fixture 语义的实现参考，而不是 oracle 或性能分母。catalog 将它
固定到提交 `ff778438deef9c6302f7b11cf02019e37b50adeb`，并为每个采用其构造方式的项
记录原始文件路径、构造函数和适用阶段。其已有的 GLM prefill/decode、DSA projection/
indexer 和 MoE benchmark 会用于核对张量维度、随机数据分布、metadata 以及页式 KV
布局；移植的最小构造代码放在本仓库的 `testbench/operators/dsv4/` 内，不在运行时
import 外部 checkout。这样 benchmark 在 B200/B300 上只依赖已验证的 SGLang 环境，
而 fixture 的来源仍可审计。

每个 catalog 条目的 `reference` 字段是 reference 的唯一生成契约，至少包含：

```json
{
  "kind": "direct | paged_fixture",
  "sglang_owner": "python/sglang/.../module.py",
  "sglang_symbol": "module.symbol",
  "call_kind": "return | inplace",
  "fixture_source": {
    "repo": "lixiuhong/llm_flops",
    "commit": "ff778438deef9c6302f7b11cf02019e37b50adeb",
    "path": "source-file.py",
    "adapter": "fixture function name"
  },
  "layout_contract": "ordinary | flashmla_paged",
  "alignment": "replayable | unaligned"
}
```

生成出的 `reference.py` 始终做两件独立的事：`get_inputs()` 按上述 fixture 契约产生
新张量，`run()` 只调用 catalog 指定的未改写 SGLang production dispatch（若 SGLang
直接绑定 `sgl_kernel`/DeepGEMM 叶子符号，则记录这条 SGLang 绑定路径）。因此，
llm_flops 只能决定如何构造输入，不能决定输出、容差或时延 baseline。

Reference 有两种构造路径：

| 路径 | 适用项 | reference 行为 | 必要验证 |
| --- | --- | --- | --- |
| `direct` | embedding、norm、RoPE、量化、GEMM/MoE、compress、concat 等可独立调度项 | 用工作簿 shape 和固定 seed 直接构造参数/输入，调用真实 SGLang symbol。 | 符号 import、返回/原地写入契约、与 SGLang forward probe 一致。 |
| `paged_fixture` | Paged-MQA、sparse prefill/fallback、MTP metadata 等依赖页表的项 | 复用 llm_flops 的数据语义，并按 FlashMLA/DSA 约定构造 `req_to_token`、页表、flat paged workspace、rebased index 和 `-1` padding，再调用真实 SGLang symbol。 | page-table 容量、index 范围、token→page 映射、128 对齐、原地 buffer 以及 dispatch probe。 |

`unaligned` 的 MTP reference 只能构造真实 DSA/FlashMLA paged metadata，不伪造完整
调度器、CUDA graph 或线上 KV 生命周期；它调用生产的 metadata dispatch，但报告会写
明 `fixture_only`。Sparse fallback 和 mHC/SWA 同理。它们的 fixture probe 证明“调用到
了真实符号”，但不能替代 production forward integration。相反，所有 `replayable`
任务必须由 `integrate.py` 通过真实 SGLang forward 的替换/恢复 probe；这才是可声称
drop-in 的接入证明。

## Baseline 策略

Benchmark 的唯一 baseline 是目标机上实际安装的 SGLang production kernel：
`reference.py` 必须以未改写的调用方式调用该 dispatch symbol，`evaluate.py` 用
CUPTI 在同一批新鲜输入上测量它的每个 shape 时延。`solution.py` 与
`reference.py` 的结果比较正确性，并只和本次实时测得的 reference 时延比较快慢。

工作簿中的 B300 结果、`task.json` 中的历史说明数值和已有 cache 都不能充当
baseline 分母。B200 与 B300 都必须独立运行 reference：B200 的 `.baseline_cache.json`
只对同一 B200 环境有效，B300 也必须生成自己的 cache。若 SGLang commit、
`reference.py` hash、GPU 或 timing 参数变化，旧 cache 必须失效并重测。

## Catalog 模型

每个 catalog 行表示一个模型、算子和阶段族。每一个源项目只登记一次，并且恰有
以下三种状态之一：

| 状态 | 含义 | Benchmark 行为 |
| --- | --- | --- |
| `replayable` | 输入、输出、调度符号和独立 SGLang 调用已与生产约定对齐。 | 生成正常 harness task，并要求真实 SGLang 接入验证。 |
| `unaligned` | 有真实 dispatch 和可构造 fixture，但 fixture 尚未覆盖生产运行时的全部状态/布局。 | 生成可优化 task；结果标注为 fixture-only，不能外推为生产收益。 |
| `mapping_only` | 核心实现是 cubin，或没有兼容的 kernel image / 源码路径。 | 仅登记后端、硬件支持度和优化边界；不创建候选优化任务。 |

Catalog 是状态和来源信息的语义所有者。生成出的 harness task 文件只能由 catalog
推导，task 本地 metadata 不能成为第二个权威来源。

## 可运行任务契约

每一个 `replayable` 或 `unaligned` 项在对应模型的 `testbench/tasks/` 子目录下拥有
独立算子/阶段目录。`reference.py` 调用
真实 SGLang 符号；`solution.py` 初始与其相同；`workload.jsonl` 写入由源表导出的
shape。只有当工作簿给出了一个算子的 token 族时，才采用通用 prefill/decode sweep；
上下文敏感算子保留工作簿中的明确 context shape。容差继续遵循现有 family 级策略。

任务构造优先复用现有声明式 `TaskSpec` writer 和已有 recipe。只有具备可回放调度
符号的 DSV4 专有接口才增加 recipe。生成器必须产出 `reference.py`、`solution.py`、
`definition.json`、`workload.jsonl`、`task.json` 和 `run.sh`，以便已有 structural
selftest 验证它们。

## `solution.py` 生命周期

`solution.py` 不是第二套 baseline，也不是 catalog 的事实来源。对于每个
`replayable` task，生成时它与 `reference.py` 字节完全相同，因此“未优化”状态必然
正确且不会伪造加速。每次优化只处理一个 task 的 `solution.py`：候选实现必须保留
`reference.py` 的 `run(...)` 签名、输出和原地修改语义；输入构造、shape sweep、容差
与计时器均不可修改。

候选的验收顺序固定为：

1. 先用 `evaluate.py --max-workloads 1 --no-baseline` 做一个 shape 的正确性检查。
2. 再用完整 `evaluate.py --repeat 3` 对全部 shape 和实时 SGLang baseline 做
   authoritative 比较。
3. 只有所有 shape 正确且均快于对应 reference 时，才允许运行 `integrate.py` 验证它
   真正能绑定进 SGLang dispatch。

`mapping_only` 项没有 `solution.py`，也不会伪造空实现、fallback 或“未优化”任务。
`unaligned` 项允许创建 `solution.py` 并对构造 fixture 进行优化，但报告必须记录
fixture 的 paged layout、metadata、原地写入和未覆盖的生产状态；它们只能在补齐
真实运行时等价证据后升级为 `replayable`。

`integrate.py` 当前只登记既有 family 的 integration recipe，尚未覆盖 DSV4 的新
调度符号。本次会为每一个 `replayable` DSV4 task 追加最小的 operator-specific
integration recipe，使其与现有 task 一样完成真实 SGLang 接入验证。`unaligned`
task 也必须绑定到真实 dispatch，但其测试输出只能是 `fixture_only`，不得替代
生产 drop-in 证明。

MTP 是首个 `unaligned` 例子：它读取 `req_to_token`，使用
`decode_cuda_graph_metadata[bs].page_table_1.shape[1]` 约束 page-table 容量，并在
decode/target-verify 两种 mode 下构造不同 metadata。fixture 必须复用 FlashMLA/DSA
paged 约定构造这些张量，而不是以连续 KV 或任意随机 index 替代。Sparse Triton
fallback 与 mHC/SWA 也先按相同标准标为 `unaligned`。

## 硬件兼容性与证据

B200 与 B300 共享 shape 定义和正确性容差。时延缓存按硬件独立保存，并记录 GPU
名称、计算能力、驱动、CUDA/toolchain、SGLang commit、reference hash 和 harness
迭代参数。B200 结果绝不与 B300 结果比较，也绝不作为 B300 的基线复用。

`verda` 是第一且权威的执行目标。其 benchmark checkout 使用仓库本地 `.venv`，并在
每次评估前运行 `check_env.py`。`verda-b300` 只运行兼容性检查，并且只在环境预检
通过后独立测量任务。其根文件系统已满，源 checkout、虚拟环境、JIT cache 和结果都
必须置于 `/mnt/SFS-Shared/users/Agent-lsh/`。

SM100-only cubin 和 B300 不兼容的 kernel image 必须明确标为 `mapping_only`；B300
无法加载这类 image 不属于 benchmark 结果。面向架构的候选实现可以按检测到的
计算能力分派，但两条分支都必须遵守同一份 SGLang I/O 与原地修改契约。

## 验证

1. operator extension 的 catalog 测试验证精确包含源清单项目，且每项都有一个合法状态。
2. `python3 testbench/bin/selftest.py` 在无 GPU 环境下验证全部生成的
   `replayable` task。
3. 在 B200 上，先运行 `.venv/bin/python testbench/bin/check_env.py`，再对每个
   `replayable` task 做一个 shape 的仅正确性检查；完整
   `evaluate.py --repeat 3` 建立权威的 B200 分 shape 基线。
4. 在 B300 上，先做同样的环境预检与仅正确性检查，以建立兼容性证据。只有
   SFS 环境确认可用后，才为兼容且 `replayable` 的任务做完整时延测量。
5. Catalog report 必须分别统计 `replayable`、`unaligned` 和 `mapping_only`；它不能把
   `unaligned` 的 fixture 收益汇总为生产胜利。

## 不在本次范围内

本工作不修改 SGLang reference kernel、评估器的计时/正确性逻辑、workload 容差或
已有 task solution。它不声称 catalog 中的项目已被优化、可部署或已完成端到端模型
验证。`unaligned` 项在拥有 production-equivalent runtime fixture 前不能作为生产
接入或端到端收益结论。
