"""Materialize verified DSV4 task artifacts without touching taskgen core."""

from __future__ import annotations

import json
from pathlib import Path

from testbench.operators.dsv4.catalog import OperatorEntry, load_catalog


_SOURCE_REPO_ROOT = Path(__file__).resolve().parents[3]


_EMBEDDING_REFERENCE = '''"""SGLang's production vocab embedding baseline."""

import torch
import torch.nn.functional as F


def get_inputs(axes_and_scalars: dict, device: torch.device) -> dict:
    m = axes_and_scalars["M"]
    vocab = axes_and_scalars["V"]
    hidden = axes_and_scalars["H"]
    return {
        "input_ids": torch.randint(0, vocab, (m,), device=device, dtype=torch.long),
        "weight": torch.randn(vocab, hidden, device=device, dtype=torch.bfloat16),
    }


@torch.no_grad()
def run(input_ids, weight):
    return F.embedding(input_ids, weight)
'''

_EXACT_TOL = {"max_atol": 0.0, "max_rtol": 0.0, "required_matched_ratio": 1.0}
_RUN_SH = '''#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HERE/../../../bin/evaluate.py" "$HERE" "$@"
'''

# driver.py executes with testbench/harness ahead of the stdlib on sys.path.  SGLang
# imports cProfile, which imports profile by module name; preload the real stdlib module
# inside the new operator reference instead of changing the frozen harness path logic.
_STDLIB_PROFILE_SHIM = '''import importlib.util
import os
import sys
import sysconfig

_profile_path = os.path.join(sysconfig.get_path("stdlib"), "profile.py")
_profile_spec = importlib.util.spec_from_file_location("profile", _profile_path)
_profile_module = importlib.util.module_from_spec(_profile_spec)
_profile_spec.loader.exec_module(_profile_module)
sys.modules["profile"] = _profile_module

'''

_RECIPE_NAMES = {
    "rmsnorm": "rmsnorm.py",
    "fused_add_rmsnorm": "fused_add_rmsnorm.py",
    "fp8_quant": "minimax_act_quant.py",
    "moe_combine": "minimax_moe_combine.py",
    "lm_head": "kimi_lm_head.py",
    "fp8_linear": "fp8_linear_gemm.py",
    "grouped_moe_contiguous": "grouped_moe_contiguous.py",
}

_FAMILY_CONTRACTS = {
    "rmsnorm": (
        "rmsnorm",
        {"x": {"shape": ["M", "H"], "dtype": "bfloat16"}, "weight": {"shape": ["H"], "dtype": "bfloat16"}},
        {"output": {"shape": ["M", "H"], "dtype": "bfloat16"}},
        {"max_atol": 0.02, "max_rtol": 0.01, "required_matched_ratio": 0.999},
    ),
    "fused_add_rmsnorm": (
        "fused_add_rmsnorm",
        {"x": {"shape": ["M", "H"], "dtype": "bfloat16"}, "residual": {"shape": ["M", "H"], "dtype": "bfloat16"}, "weight": {"shape": ["H"], "dtype": "bfloat16"}, "eps": {"shape": [], "dtype": "float32"}},
        {"output": {"shape": ["M", "H"], "dtype": "bfloat16"}, "residual_out": {"shape": ["M", "H"], "dtype": "bfloat16"}},
        {"max_atol": 0.02, "max_rtol": 0.01, "required_matched_ratio": 0.999},
    ),
    "fp8_quant": (
        "fp8_quant",
        {"x": {"shape": ["M", "K"], "dtype": "bfloat16"}},
        {"q": {"shape": ["M", "K"], "dtype": "float8_e4m3fn"}, "scale": {"shape": ["M", "K_div_512"], "dtype": "int32"}},
        {"max_atol": 0.1, "max_rtol": 0.05, "required_matched_ratio": 0.999},
    ),
    "moe_combine": (
        "moe_combine_sum",
        {"input_tensor": {"shape": ["M", "top_k", 256], "dtype": "bfloat16"}, "output_tensor": {"shape": ["M", 256], "dtype": "bfloat16"}},
        {"output": {"shape": ["M", 256], "dtype": "bfloat16"}},
        {"max_atol": 0.02, "max_rtol": 0.01, "required_matched_ratio": 0.999},
    ),
    "lm_head": (
        "lm_head",
        {"hidden_states": {"shape": ["M", "H"], "dtype": "bfloat16"}, "lm_head_weight": {"shape": ["V", "H"], "dtype": "bfloat16"}},
        {"logits": {"shape": ["M", "V"], "dtype": "bfloat16"}},
        {"max_atol": 0.02, "max_rtol": 0.01, "required_matched_ratio": 0.999},
    ),
    "fp8_linear": (
        "fp8_linear",
        {"x_fp8": {"shape": ["M", "K"], "dtype": "float8_e4m3fn"}, "x_scale": {"shape": [], "dtype": "float32"}, "w_fp8": {"shape": ["N", "K"], "dtype": "float8_e4m3fn"}, "w_scale": {"shape": [], "dtype": "float32"}},
        {"output": {"shape": ["M", "N"], "dtype": "bfloat16"}},
        {"max_atol": 0.1, "max_rtol": 0.05, "required_matched_ratio": 0.999},
    ),
    "grouped_moe_contiguous": (
        "routed_moe_grouped_gate_up",
        {"a_fp8": {"shape": [], "dtype": "float8_e4m3fn"}, "a_s": {"shape": [], "dtype": "float32"}, "b_fp8": {"shape": [], "dtype": "float8_e4m3fn"}, "b_s": {"shape": [], "dtype": "float32"}, "out": {"shape": [], "dtype": "bfloat16"}, "m_indices": {"shape": [], "dtype": "int32"}},
        {"output": {"shape": [], "dtype": "bfloat16"}},
        {"max_atol": 0.1, "max_rtol": 0.05, "required_matched_ratio": 0.999},
    ),
}

# These references deliberately invoke the production DSV4/SGLang symbols named in
# catalog.json.  Fixture construction happens in get_inputs and is outside timing.
_CUSTOM_SOURCES = {
    "dsv4_qnorm_rope": '''import torch
from sglang.jit_kernel.dsv4.elementwise import fused_q_norm_rope
def get_inputs(a, device):
    m=a["M"]; freqs=torch.polar(torch.ones((32768,32),device=device), torch.randn((32768,32),device=device)).to(torch.complex64)
    return {"q_input":torch.randn(m,8,512,device=device,dtype=torch.bfloat16),"q_output":torch.empty(m,8,512,device=device,dtype=torch.bfloat16),"freqs_cis":freqs,"positions":torch.randint(0,32768,(m,),device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q_input,q_output,freqs_cis,positions):
    fused_q_norm_rope(q_input,q_output,1e-6,freqs_cis,positions); return q_output
''',
    "dsv4_rope": '''import torch
from sglang.jit_kernel.dsv4.elementwise import fused_rope_inplace
def get_inputs(a, device):
    m=a["M"]; freqs=torch.polar(torch.ones((32768,32),device=device), torch.randn((32768,32),device=device)).to(torch.complex64)
    return {"q":torch.randn(m,8,64,device=device,dtype=torch.bfloat16),"k":torch.randn(m,1,64,device=device,dtype=torch.bfloat16),"freqs_cis":freqs,"positions":torch.randint(0,32768,(m,),device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q,k,freqs_cis,positions):
    fused_rope_inplace(q,k,freqs_cis,positions); return q
''',
    "dsv4_paged_mqa_metadata": '''import torch
from sglang.jit_kernel.dsv4.attn import get_paged_mqa_logits_metadata
def get_inputs(a, device): return {"seq_lens":torch.full((a["M"],),1024,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(seq_lens): return get_paged_mqa_logits_metadata(seq_lens,64,16)
''',
    "dsv4_topk_transform": '''import torch
from sglang.jit_kernel.dsv4.topk import plan_topk_v2, topk_transform_512_v2
def get_inputs(a, device):
    m=a["M"]; lens=torch.full((m,),1024,device=device,dtype=torch.int32)
    return {"scores":torch.randn(m,1024,device=device,dtype=torch.float32),"seq_lens":lens,"page_tables":torch.arange(16,device=device,dtype=torch.int32).expand(m,16).contiguous(),"out_page_indices":torch.full((m,512),-1,device=device,dtype=torch.int32),"metadata":plan_topk_v2(lens)}
@torch.no_grad()
def run(scores,seq_lens,page_tables,out_page_indices,metadata):
    topk_transform_512_v2(scores,seq_lens,page_tables,out_page_indices,64,metadata)
    # The persistent kernel has no ordering guarantee for equally partitioned
    # selections.  Page-index membership is the SGLang contract; canonicalize
    # that set here so the harness does not reject equivalent permutations.
    return torch.sort(out_page_indices, dim=-1).values
''',
    "dsv4_concat_mla_k": '''import torch
from sglang.jit_kernel.concat_mla import concat_mla_k
def get_inputs(a, device):
    m=a["M"]; return {"k":torch.empty(m,128,192,device=device,dtype=torch.bfloat16),"k_nope":torch.randn(m,128,128,device=device,dtype=torch.bfloat16),"k_rope":torch.randn(m,1,64,device=device,dtype=torch.bfloat16)}
@torch.no_grad()
def run(k,k_nope,k_rope): concat_mla_k(k,k_nope,k_rope); return k
''',
    "dsv4_concat_mla_absorb_q": '''import torch
from sglang.jit_kernel.concat_mla import concat_mla_absorb_q
def get_inputs(a, device):
    m=a["M"]; return {"a":torch.randn(m,128,512,device=device,dtype=torch.bfloat16),"b":torch.randn(m,128,64,device=device,dtype=torch.bfloat16)}
@torch.no_grad()
def run(a,b): return concat_mla_absorb_q(a,b)
''',
    "router": '''import torch
from sgl_kernel import topk_softmax
def get_inputs(a, device):
    m=a["M"]; k=a["top_k"]; e=a["E"]; return {"scores":torch.randn(m,e,device=device,dtype=torch.float32),"weights":torch.empty(m,k,device=device,dtype=torch.float32),"ids":torch.empty(m,k,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(scores,weights,ids): topk_softmax(weights,ids,scores,True); return ids
''',
    "softcap": '''import torch
from sglang.srt.layers.triton_ops.softcap import softcap_inplace_logits
def get_inputs(a, device): return {"logits":torch.randn(a["M"],a["E"],device=device,dtype=torch.bfloat16)}
@torch.no_grad()
def run(logits): return softcap_inplace_logits(logits,30.0)
''',
    "dsv4_mqa_logits": '''import torch
import deep_gemm
def _fp8(x):
    s=x.view(*x.shape[:-1],-1,128).abs().float().amax(-1).clamp_min(1e-6)/448
    return (x.view(*x.shape[:-1],-1,128).float()/s.unsqueeze(-1)).to(torch.float8_e4m3fn).view_as(x),s
def get_inputs(a, device):
    m=a["M"]; h=a["index_heads"]; q,qs=_fp8(torch.randn(m,h,128,device=device,dtype=torch.bfloat16)); k,ks=_fp8(torch.randn(256,128,device=device,dtype=torch.bfloat16))
    return {"q":q,"k":k,"k_scale":ks.squeeze(-1),"weights":torch.ones(m,h,device=device),"ks":torch.zeros(m,device=device,dtype=torch.int32),"ke":torch.full((m,),256,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q,k,k_scale,weights,ks,ke): return deep_gemm.fp8_mqa_logits(q,(k,k_scale),weights,ks,ke,clean_logits=False,max_seqlen_k=256)
''',
    "dsv4_sparse_prefill": '''import torch
from sgl_kernel.flash_mla import flash_mla_sparse_fwd
def get_inputs(a, device):
    m=a["M"]; return {"q":torch.randn(m,128,512,device=device,dtype=torch.bfloat16),"kv":torch.randn(256,1,512,device=device,dtype=torch.bfloat16),"indices":torch.randint(0,256,(m,1,64),device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q,kv,indices): return flash_mla_sparse_fwd(q,kv,indices,512**-0.5)[0]
''',
    "dsv4_sparse_fallback": '''import torch
from sglang.srt.layers.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
def get_inputs(a, device):
    return {"q_nope":torch.randn(4,128,512,device=device).to(torch.float8_e4m3fn),"q_rope":torch.randn(4,128,64,device=device).to(torch.float8_e4m3fn),"kv":torch.randn(256,1,576,device=device).to(torch.float8_e4m3fn),"indices":torch.randint(0,256,(4,1,64),device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q_nope,q_rope,kv,indices): return triton_sparse_mla_fwd(q_nope,q_rope,kv,indices,576**-0.5)
''',
    "moe_route_align": '''import torch
from sgl_kernel import moe_align_block_size
def get_inputs(a, device):
    m,e,k=a["M"],a["E"],a["top_k"]; n=m*k; cap=((n+e*128+127)//128)*128
    return {"topk_ids":torch.randint(0,e,(m,k),device=device,dtype=torch.int32),"sorted_token_ids":torch.full((cap,),-1,device=device,dtype=torch.int32),"expert_ids":torch.full((cap//128,),-1,device=device,dtype=torch.int32),"num_tokens_post_pad":torch.full((1,),-1,device=device,dtype=torch.int32),"cumsum":torch.full((e+1,),-1,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(topk_ids,sorted_token_ids,expert_ids,num_tokens_post_pad,cumsum):
    moe_align_block_size(topk_ids,NUM_EXPERTS,128,sorted_token_ids,expert_ids,num_tokens_post_pad,cumsum); return cumsum
''',
    "dsv4_mtp_metadata": '''import torch
from sglang.srt.layers.attention.triton_ops.dsa_metadata import fused_dsa_decode_metadata
def get_inputs(a, device):
    bs=a["M"]; max_len=128; seq=torch.full((bs,),64,device=device,dtype=torch.int32); req=torch.arange(bs,device=device,dtype=torch.int32); r2t=torch.arange(bs*max_len,device=device,dtype=torch.int32).view(bs,max_len)
    return {"seq_lens":seq,"req_pool_indices":req,"req_to_token":r2t,"cache_seqlens":torch.empty(bs,device=device,dtype=torch.int32),"cu_seqlens_k":torch.empty(bs+1,device=device,dtype=torch.int32),"page_table_1":torch.empty(bs,max_len,device=device,dtype=torch.int32),"dsa_cache_seqlens":torch.empty(bs,device=device,dtype=torch.int32),"dsa_cu_seqlens_k":torch.empty(bs+1,device=device,dtype=torch.int32),"real_page_table":torch.empty(bs,1,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(seq_lens,req_pool_indices,req_to_token,cache_seqlens,cu_seqlens_k,page_table_1,dsa_cache_seqlens,dsa_cu_seqlens_k,real_page_table):
    fused_dsa_decode_metadata(seq_lens,req_pool_indices,req_to_token,cache_seqlens,cu_seqlens_k,page_table_1,dsa_cache_seqlens,dsa_cu_seqlens_k,real_page_table,seq_lens.numel(),128,64,128); return real_page_table
''',
    "mhc_swa": '''import torch
from sglang.srt.layers.mhc import mhc_fused_post_pre
def get_inputs(a, device):
    m,h=a["M"],a["H"]; c=2; return {"x":torch.randn(m,h,device=device,dtype=torch.bfloat16),"residual":torch.randn(m,c,h,device=device,dtype=torch.bfloat16),"post_layer_mix":torch.randn(m,c,device=device),"comb_res_mix":torch.randn(m,c,c,device=device),"fn":torch.randn(c*2+c*c,c*h,device=device),"hc_scale":torch.ones(3,device=device),"hc_base":torch.ones(c*2+c*c,device=device)}
@torch.no_grad()
def run(x,residual,post_layer_mix,comb_res_mix,fn,hc_scale,hc_base): return mhc_fused_post_pre(x,residual,post_layer_mix,comb_res_mix,fn,hc_scale,hc_base,1e-6,1e-6,1e-6,1.0,1)[-1]
''',
    "dsv4_compress": '''import torch
from sglang.jit_kernel.dsv4.compress import CompressorDecodePlan, CompressorPrefillPlan, compress_forward
def get_inputs(a, device):
    m=a["M"]
    if IS_PREFILL:
        plan=CompressorPrefillPlan.generate_legacy(RATIO,torch.zeros(1,device=device,dtype=torch.int64),torch.tensor([m],dtype=torch.int64),torch.tensor([m],dtype=torch.int64),m,device)
    else:
        plan=CompressorDecodePlan.generate_legacy(RATIO,torch.arange(m,device=device,dtype=torch.int64),torch.full((m,),RATIO,device=device,dtype=torch.int64))
    return {"buffer":torch.randn(B0,B1,IN_DIM,device=device,dtype=torch.bfloat16),"input":torch.randn(m,IN_DIM,device=device,dtype=torch.bfloat16),"ape":torch.randn(APE_ROWS,512,device=device,dtype=torch.bfloat16),"plan":plan}
@torch.no_grad()
def run(buffer,input,ape,plan): return compress_forward(buffer,input,ape,plan,head_dim=512,compress_ratio=RATIO)
''',
}

_CUSTOM_CONTRACTS = {
    "dsv4_qnorm_rope": (["q_input", "q_output", "freqs_cis", "positions"], "q_output"),
    "dsv4_rope": (["q", "k", "freqs_cis", "positions"], "q"),
    "dsv4_paged_mqa_metadata": (["seq_lens"], "metadata"),
    "dsv4_topk_transform": (["scores", "seq_lens", "page_tables", "out_page_indices", "metadata"], "out_page_indices"),
    "dsv4_concat_mla_k": (["k", "k_nope", "k_rope"], "k"),
    "dsv4_concat_mla_absorb_q": (["a", "b"], "output"),
    "router": (["scores", "weights", "ids"], "ids"),
    "softcap": (["logits"], "logits"),
    "dsv4_mqa_logits": (["q", "k", "k_scale", "weights", "ks", "ke"], "output"),
    "dsv4_sparse_prefill": (["q", "kv", "indices"], "output"),
    "dsv4_sparse_fallback": (["q_nope", "q_rope", "kv", "indices"], "output"),
    "moe_route_align": (["topk_ids", "sorted_token_ids", "expert_ids", "num_tokens_post_pad", "cumsum"], "cumsum"),
    "dsv4_mtp_metadata": (["seq_lens", "req_pool_indices", "req_to_token", "cache_seqlens", "cu_seqlens_k", "page_table_1", "dsa_cache_seqlens", "dsa_cu_seqlens_k", "real_page_table"], "real_page_table"),
    "mhc_swa": (["x", "residual", "post_layer_mix", "comb_res_mix", "fn", "hc_scale", "hc_base"], "output"),
    "dsv4_compress": (["buffer", "input", "ape", "plan"], "output"),
}


def _emit_embedding(entry: OperatorEntry, phase: str, repo_root: Path) -> Path:
    model = entry.model
    name = f"token_embedding_{phase}"
    task = repo_root / "testbench" / "tasks" / model / name
    task.mkdir(parents=True, exist_ok=True)
    model_dims = entry.shapes["model"]
    sweep = entry.shapes["axes"][phase]["N"]
    if entry.family == "grouped_moe_contiguous":
        sweep = [entry.shapes["parameters"]["m_per_expert"][phase]]
    definition = {
        "name": f"{model}_{name}", "hf_id": "nvidia/GLM-5.2-NVFP4" if model == "glm_52" else "deepseek-ai/DeepSeek-V4-Pro",
        "description": "Production SGLang embedding dispatch (F.embedding).",
        "axes": {"M": {"type": "var"}, "V": {"type": "const", "value": model_dims["vocab"]}, "H": {"type": "const", "value": model_dims["hidden"]}},
        "custom_inputs_entrypoint": "get_inputs",
        "inputs": {"input_ids": {"shape": ["M"], "dtype": "int64"}, "weight": {"shape": ["V", "H"], "dtype": "bfloat16"}},
        "outputs": {"output": {"shape": ["M", "H"], "dtype": "bfloat16"}},
        "reference": _EMBEDDING_REFERENCE,
    }
    (task / "definition.json").write_text(json.dumps(definition, indent=2) + "\n")
    (task / "reference.py").write_text(_EMBEDDING_REFERENCE)
    (task / "solution.py").write_text(_EMBEDDING_REFERENCE)
    (task / "workload.jsonl").write_text("".join(json.dumps({"uuid": f"{entry.id}-{phase}-{m:05d}", "axes": {"M": m}, "inputs": {"input_ids": {"type": "custom"}, "weight": {"type": "custom"}}, "tolerance": _EXACT_TOL}) + "\n" for m in sweep))
    (task / "task.json").write_text(json.dumps({"name": name, "model": model, "op": entry.operator, "phase": phase, "family": entry.family, "alignment": entry.status, "b200_support": entry.b200_support, "b300_support": entry.b300_support, "sweep": sweep, "backend": entry.dispatch, "tolerance": _EXACT_TOL, "baseline": {"source": "live", "measure": "reference.py timed by the harness CUPTI runtime (median device-kernel us)", "denominator": "live SGLang reference"}}, indent=2) + "\n")
    (task / "run.sh").write_text(_RUN_SH)
    (task / "run.sh").chmod(0o755)
    return task


def _emit_existing_recipe(entry: OperatorEntry, phase: str, repo_root: Path) -> Path:
    name_prefix, inputs, outputs, tolerance = _FAMILY_CONTRACTS[entry.family]
    name = f"{name_prefix}_{phase}"
    task = repo_root / "testbench" / "tasks" / entry.model / name
    task.mkdir(parents=True, exist_ok=True)
    source = (_SOURCE_REPO_ROOT / "testbench" / "recipes" / _RECIPE_NAMES[entry.family]).read_text()
    if entry.family in {"fp8_quant", "fp8_linear", "grouped_moe_contiguous"}:
        source = _STDLIB_PROFILE_SHIM + source
    sweep = entry.shapes["axes"][phase]["N"]
    definition = {
        "name": f"{entry.model}_{name}", "hf_id": "nvidia/GLM-5.2-NVFP4" if entry.model == "glm_52" else "deepseek-ai/DeepSeek-V4-Pro",
        "description": f"SGLang production baseline: {entry.dispatch}.",
        "axes": {"M": {"type": "var"}, "H": {"type": "const", "value": entry.shapes["model"]["hidden"]}, **({"K": {"type": "const", "value": entry.shapes["model"]["hidden"]}, "K_div_512": {"type": "const", "value": entry.shapes["model"]["hidden"] // 512}} if entry.family == "fp8_quant" else {}), **({"K": {"type": "const", "value": entry.shapes["model"]["hidden"]}, "N": {"type": "const", "value": entry.shapes["parameters"]["w"][0]}} if entry.family == "fp8_linear" else {}), **({"E": {"type": "const", "value": entry.shapes["parameters"]["experts"]}, "K": {"type": "const", "value": entry.shapes["parameters"]["K"]}, "N": {"type": "const", "value": entry.shapes["parameters"]["N"]}} if entry.family == "grouped_moe_contiguous" else {}), **({"top_k": {"type": "const", "value": entry.shapes["model"]["topk"]}} if entry.family == "moe_combine" else {}), **({"V": {"type": "const", "value": entry.shapes["model"]["vocab"]}} if entry.family == "lm_head" else {})},
        "custom_inputs_entrypoint": "get_inputs", "inputs": inputs, "outputs": outputs, "reference": source,
    }
    (task / "definition.json").write_text(json.dumps(definition, indent=2) + "\n")
    (task / "reference.py").write_text(source)
    (task / "solution.py").write_text(source)
    custom_inputs = {key: {"type": "custom"} for key in inputs}
    (task / "workload.jsonl").write_text("".join(json.dumps({"uuid": f"{entry.id}-{phase}-{m:05d}", "axes": {"M": m}, "inputs": custom_inputs, "tolerance": tolerance}) + "\n" for m in sweep))
    (task / "task.json").write_text(json.dumps({"name": name, "model": entry.model, "op": entry.operator, "phase": phase, "family": entry.family, "alignment": entry.status, "b200_support": entry.b200_support, "b300_support": entry.b300_support, "sweep": sweep, "backend": entry.dispatch, "tolerance": tolerance, "baseline": {"source": "live", "measure": "reference.py timed by the harness CUPTI runtime (median device-kernel us)", "denominator": "live SGLang reference"}}, indent=2) + "\n")
    (task / "run.sh").write_text(_RUN_SH)
    (task / "run.sh").chmod(0o755)
    return task


def _emit_custom_reference(entry: OperatorEntry, phase: str, repo_root: Path) -> Path:
    """Emit a direct production-symbol reference with its fixture-owned signature."""
    name = f"{entry.family}_{phase}"
    # Keep public task names stable and readable rather than exposing catalog internals.
    names = {
        "dsv4_qnorm_rope": "fused_q_norm_rope",
        "dsv4_rope": "fused_qk_rope_inplace",
        "dsv4_paged_mqa_metadata": "dsa_paged_mqa_metadata",
        "dsv4_topk_transform": "dsa_topk_transform_512",
        "dsv4_concat_mla_k": "mla_concat_k",
        "dsv4_concat_mla_absorb_q": "mla_concat_absorb_q",
        "router": "router_topk_softmax",
        "softcap": "logits_softcap",
        "dsv4_mqa_logits": "dsa_paged_mqa_index_score",
        "dsv4_sparse_prefill": "sparse_prefill_attention",
        "dsv4_sparse_fallback": "sparse_attention_triton_fallback",
        "moe_route_align": "moe_route_align",
        "dsv4_mtp_metadata": "mtp_speculative_backend",
        "mhc_swa": "mhc_swa_merge",
    }
    prefix = names.get(entry.family)
    if entry.family == "dsv4_compress":
        prefix = "c4_compressor" if entry.shapes["parameters"]["compress_ratio"] == 4 else "c128_compressor"
    name = f"{prefix}_{phase}"
    task = repo_root / "testbench" / "tasks" / entry.model / name
    task.mkdir(parents=True, exist_ok=True)
    raw_source = _CUSTOM_SOURCES[entry.family]
    source = raw_source.replace("NUM_EXPERTS", str(entry.shapes["model"]["router_experts"]))
    if entry.family == "dsv4_compress":
        params = entry.shapes["parameters"]
        ape_rows = params["ape"][phase][0] if hasattr(params["ape"], "get") else params["ape"][0]
        if ape_rows == "N":
            ape_rows = "m"
        source = (source.replace("RATIO", str(params["compress_ratio"]))
                 .replace("B0", str(params["buffer"][0]))
                 .replace("B1", str(params["buffer"][1]))
                 .replace("IN_DIM", str(params["input"][1]))
                 .replace("APE_ROWS", str(ape_rows))
                 .replace("IS_PREFILL", "True" if phase == "prefill" else "False"))
    source = _STDLIB_PROFILE_SHIM + source
    input_names, output_name = _CUSTOM_CONTRACTS[entry.family]
    sweep = entry.shapes["axes"][phase]["N"]
    model = entry.shapes["model"]
    axes = {
        "M": {"type": "var"},
        "E": {"type": "const", "value": model["router_experts"]},
        "top_k": {"type": "const", "value": model["topk"]},
        "index_heads": {"type": "const", "value": model["index_heads"]},
        "H": {"type": "const", "value": model["hidden"]},
    }
    inputs = {key: {"shape": [], "dtype": "bfloat16"} for key in input_names}
    outputs = {output_name: {"shape": [], "dtype": "bfloat16"}}
    definition = {
        "name": f"{entry.model}_{name}",
        "hf_id": "nvidia/GLM-5.2-NVFP4" if entry.model == "glm_52" else "deepseek-ai/DeepSeek-V4-Pro",
        "description": f"Direct SGLang production baseline: {entry.dispatch}.",
        "axes": axes, "custom_inputs_entrypoint": "get_inputs", "inputs": inputs,
        "outputs": outputs, "reference": source,
    }
    (task / "definition.json").write_text(json.dumps(definition, indent=2) + "\n")
    (task / "reference.py").write_text(source)
    (task / "solution.py").write_text(source)
    (task / "workload.jsonl").write_text("".join(json.dumps({"uuid": f"{entry.id}-{phase}-{m:05d}", "axes": {"M": m}, "inputs": {key: {"type": "custom"} for key in input_names}, "tolerance": {"max_atol": 0.02, "max_rtol": 0.01, "required_matched_ratio": 0.999}}) + "\n" for m in sweep))
    (task / "task.json").write_text(json.dumps({"name": name, "model": entry.model, "op": entry.operator, "phase": phase, "family": entry.family, "alignment": entry.status, "b200_support": entry.b200_support, "b300_support": entry.b300_support, "sweep": sweep, "backend": entry.dispatch, "tolerance": {"max_atol": 0.02, "max_rtol": 0.01, "required_matched_ratio": 0.999}, "baseline": {"source": "live", "measure": "reference.py timed by the harness CUPTI runtime (median device-kernel us)", "denominator": "live SGLang reference"}}, indent=2) + "\n")
    (task / "run.sh").write_text(_RUN_SH)
    (task / "run.sh").chmod(0o755)
    return task


def emit_tasks(repo_root: Path) -> list[Path]:
    """Emit the currently implementation-backed DSV4 tasks.

    The full 79-task contract test remains intentionally red until every family has
    a verified production fixture; this function never emits a fake fallback task.
    """
    emitted = []
    for entry in load_catalog():
        for phase in entry.phase_modes:
            if entry.family == "embedding":
                emitted.append(_emit_embedding(entry, phase, repo_root))
            elif entry.family in _RECIPE_NAMES:
                emitted.append(_emit_existing_recipe(entry, phase, repo_root))
            elif entry.family in _CUSTOM_SOURCES:
                emitted.append(_emit_custom_reference(entry, phase, repo_root))
    return emitted
