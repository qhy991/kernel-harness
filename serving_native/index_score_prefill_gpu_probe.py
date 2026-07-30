#!/usr/bin/env python3
"""GLM-5.2 index_score PREFILL — DeepGEMM `sm100_mqa_logits` leaf probe.

One lease, one B200, one arm per worker process. Each arm points DeepGEMM's JIT
at its own include root (``deep_gemm._C.init``) and its own JIT cache, so no
installed package is ever modified and no arm can silently reuse another arm's
cubin -- DeepGEMM caches the include hash in a *process*-static, which is why
the arms cannot share a process.

Every arm proves which binary it actually ran: the SASS of the cubin the JIT
produced is compared against the CPU-compiled reference cubin for that arm, and
a mismatch fails the run rather than reporting a number.

Arms
  stock          the installed DeepGEMM header, byte-for-byte
  v1             infini_kernel identity 1 (one tcgen05 wait per token)
  v2             infini_kernel identity 2 (two-token TMEM staging)
  diag_noreduce  DIAGNOSTIC, numerically wrong: the FP32 epilogue is deleted so
                 the UMMA + TMEM + store floor can be measured. Never promotable.

Fixture: the locked "M4096 balanced" prefill lane -- eight local requests,
extend 512 each, context 8192 each => M=4096 query rows, N=65536 ragged KV,
`clean_logits=False`, exactly as `Indexer._get_topk_ragged` calls it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys

# The locked balanced prefill lane (serving_native/workloads.py:71-95 of the
# goal-17 harness): "Official balanced TP8/DP8 prefill lane: local M=4096,
# eight local requests, K=65536".
NUM_REQUESTS = 8
EXTEND_LEN = 512
SEQ_LEN = 8192
INDEX_N_HEADS = 32
INDEX_HEAD_DIM = 128
FP8_MAX = 448.0

ARMS = ("stock", "v1", "v2", "diag_noreduce")
# diag is numerically wrong by construction; only the real identities are
# required to be bit-exact against stock.
BIT_EXACT_ARMS = ("v1", "v2")


# ──────────────────────────────────────────────────────────────────────────
# fixture
# ──────────────────────────────────────────────────────────────────────────
def build_fixture(device, seed: int = 0):
    import torch

    g = torch.Generator(device=device).manual_seed(seed)
    m = NUM_REQUESTS * EXTEND_LEN
    n = NUM_REQUESTS * SEQ_LEN

    def _quant(x):
        v = x.view(*x.shape[:-1], INDEX_HEAD_DIM // 128, 128)
        s = (v.abs().float().amax(dim=-1) / FP8_MAX).clamp(min=1e-12)
        q = (v.float() / s.unsqueeze(-1)).to(torch.float8_e4m3fn)
        return q.view(*x.shape), s

    q_bf16 = torch.randn(m, INDEX_N_HEADS, INDEX_HEAD_DIM, dtype=torch.bfloat16,
                         device=device, generator=g)
    q_fp8, q_scale = _quant(q_bf16)
    k_bf16 = torch.randn(n, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=device, generator=g)
    k_fp8, k_scale = _quant(k_bf16)

    # sglang folds the per-token q scale and the index softmax scale into
    # `weights` before the call; fp8_mqa_logits takes no separate q scale.
    softmax_scale = INDEX_HEAD_DIM ** -0.5
    weights = (torch.randn(m, INDEX_N_HEADS, dtype=torch.float32, device=device, generator=g)
               * q_scale.squeeze(-1) * softmax_scale)

    # dsa_backend._cal_indexer_k_start_end: per request, ks is the request's KV
    # base and ke walks the causal staircase over the extend window.
    ks = torch.empty(m, dtype=torch.int32, device=device)
    ke = torch.empty(m, dtype=torch.int32, device=device)
    k_off = 0
    row = 0
    for _ in range(NUM_REQUESTS):
        ks[row:row + EXTEND_LEN] = k_off
        ke[row:row + EXTEND_LEN] = k_off + torch.arange(
            SEQ_LEN - EXTEND_LEN + 1, SEQ_LEN + 1, dtype=torch.int32, device=device)
        k_off += SEQ_LEN
        row += EXTEND_LEN
    assert row == m and k_off == n
    return dict(q_fp8=q_fp8, k_fp8=k_fp8.contiguous(), k_scale=k_scale.squeeze(-1).contiguous(),
                weights=weights, ks=ks, ke=ke, M=m, N=n)


def call(dg, fx):
    return dg.fp8_mqa_logits(fx["q_fp8"], (fx["k_fp8"], fx["k_scale"]), fx["weights"],
                             fx["ks"], fx["ke"], clean_logits=False)


def valid_digest(logits, fx) -> dict:
    """Bit-level fingerprint of the in-range [ks, ke) region only.

    Outside that range the kernel is documented don't-care (`clean_logits=False`
    leaves stale bytes there and the top-k re-masks by ks/ke), so comparing it
    would fail an identity that is in fact correct. Hashing rather than dumping
    keeps a 1 GiB logits buffer off a nearly-full disk; arms run in separate
    processes, so the digest is what crosses the boundary.
    """
    import torch

    rows = []
    h = hashlib.sha256()
    cols = torch.arange(logits.shape[1], device=logits.device, dtype=torch.int32)
    for lo in range(0, logits.shape[0], 512):
        hi = min(lo + 512, logits.shape[0])
        blk = logits[lo:hi]
        m = (cols[None, :] >= fx["ks"][lo:hi, None]) & (cols[None, :] < fx["ke"][lo:hi, None])
        v = blk.masked_fill(~m, 0.0)
        h.update(v.cpu().numpy().tobytes())
        rows.append(v.double().sum().item())
    return dict(sha256=h.hexdigest(), sum=sum(rows))


# ──────────────────────────────────────────────────────────────────────────
# worker
# ──────────────────────────────────────────────────────────────────────────
def sass_of(cubin: pathlib.Path) -> str:
    out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "--dump-sass", str(cubin)],
                         capture_output=True, text=True, check=True).stdout
    # Drop encodings/addresses so the comparison is over instructions only.
    keep = [re.sub(r"/\*[0-9a-fx]+\*/", "", ln).strip()
            for ln in out.splitlines() if "/*" in ln and "*/" in ln]
    return "\n".join(k for k in keep if k)


def run_worker(arm: str, roots: pathlib.Path, refdir: pathlib.Path,
               series: int, reps: int, warmup: int, dump: str | None) -> dict:
    import torch

    cache = pathlib.Path(os.environ["DG_JIT_CACHE_DIR"])
    root = roots / arm
    import deep_gemm
    from deep_gemm.cuda_helpers import find_cuda_home

    # Re-point the JIT at this arm's include root. Must happen before the first
    # launch: DeepGEMM hashes the includes once per process.
    deep_gemm._C.init(str(root), find_cuda_home())

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    fx = build_fixture(dev)

    out = call(deep_gemm, fx)          # triggers the JIT compile
    torch.cuda.synchronize()

    # Fail-closed: prove this process ran THIS arm's kernel.
    cubins = sorted(cache.glob("cache/kernel.sm100_mqa_logits.*/kernel.cubin"))
    if len(cubins) != 1:
        raise SystemExit(f"{arm}: expected exactly 1 jitted mqa_logits cubin, found {len(cubins)}")
    got = sass_of(cubins[0])
    ref = refdir / f"{arm}.cubin"
    want = sass_of(ref)
    if got != want:
        raise SystemExit(f"{arm}: jitted SASS != CPU-compiled reference {ref}")
    sass_sha = hashlib.sha256(got.encode()).hexdigest()

    digest = valid_digest(out, fx)

    def timed(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(n):
            call(deep_gemm, fx)
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / n

    for _ in range(warmup):
        call(deep_gemm, fx)
    torch.cuda.synchronize()
    lat = [timed(reps) for _ in range(series)]

    # Graph-replay lane. Production prefill actually reaches this call eagerly
    # (`pcg/bcg_dsa_indexer_prefill_split` is a declared graph break), but the
    # plan gates on a graph leaf, and replay strips launch overhead identically
    # from every arm, so it is the cleaner device-only ratio.
    PER_GRAPH = 8
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            call(deep_gemm, fx)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(PER_GRAPH):
            call(deep_gemm, fx)

    def timed_graph(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(n):
            graph.replay()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / (n * PER_GRAPH)

    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    glat = [timed_graph(max(1, reps // PER_GRAPH)) for _ in range(series)]

    return dict(arm=arm, ms=lat, ms_graph=glat, ms_median=statistics.median(lat),
                M=fx["M"], N=fx["N"], sass_sha256=sass_sha,
                sass_instructions=len(want.splitlines()), logits=digest,
                gpu=props.name, gpu_uuid=os.environ.get("GLM52_PHYSICAL_GPU_UUID", "?"),
                cubin=str(cubins[0]))


# ──────────────────────────────────────────────────────────────────────────
# driver
# ──────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", required=True)
    ap.add_argument("--refdir", required=True, help="dir with the CPU-compiled <arm>.cubin")
    ap.add_argument("--cache", required=True, help="parent dir for per-arm JIT caches")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--series", type=int, default=3)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--worker")
    ap.add_argument("--dump")
    a = ap.parse_args()

    roots, refdir = pathlib.Path(a.roots), pathlib.Path(a.refdir)
    outdir = pathlib.Path(a.outdir)

    if a.worker:
        print(json.dumps(run_worker(a.worker, roots, refdir,
                                    a.series, a.reps, a.warmup, a.dump)))
        return 0

    outdir.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if x]
    # Order-balanced: every arm is visited once forward and once backward, so a
    # monotone drift in machine state cannot favour either end of the list.
    order = arms + arms[::-1]

    results: dict[str, list[dict]] = {}
    for arm in order:
        cache = pathlib.Path(a.cache) / arm
        cache.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, DG_JIT_CACHE_DIR=str(cache), SGLANG_DG_CACHE_DIR=str(cache))
        cmd = [sys.executable, __file__, "--worker", arm, "--roots", str(roots),
               "--refdir", str(refdir), "--cache", a.cache, "--outdir", str(outdir),
               "--series", str(a.series), "--reps", str(a.reps), "--warmup", str(a.warmup)]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            print(f"ARM {arm} FAILED:\n{p.stdout}\n{p.stderr}", file=sys.stderr)
            return 1
        results.setdefault(arm, []).append(json.loads(p.stdout.strip().splitlines()[-1]))
        print(f"{arm:14s} {results[arm][-1]['ms']}", flush=True)

    # bit-exactness against stock, over the valid [ks, ke) region only
    ref = results["stock"][0]["logits"]
    exact = {}
    for arm in BIT_EXACT_ARMS:
        if arm in results:
            got = results[arm][0]["logits"]
            exact[arm] = dict(bit_exact=got["sha256"] == ref["sha256"],
                              sum=got["sum"], stock_sum=ref["sum"])
    # A stock worker must reproduce itself across processes, or the digest is
    # measuring process nondeterminism rather than the identity.
    if len(results["stock"]) > 1:
        exact["stock_self"] = dict(
            bit_exact=results["stock"][1]["logits"]["sha256"] == ref["sha256"],
            sum=results["stock"][1]["logits"]["sum"], stock_sum=ref["sum"])

    summary = {}
    stock_ms = statistics.median([m for r in results["stock"] for m in r["ms"]])
    stock_g = statistics.median([m for r in results["stock"] for m in r["ms_graph"]])
    for arm, runs in results.items():
        allms = [m for r in runs for m in r["ms"]]
        allg = [m for r in runs for m in r["ms_graph"]]
        summary[arm] = dict(
            ms_all=allms, ms_median=statistics.median(allms),
            speedup_vs_stock=stock_ms / statistics.median(allms),
            worst_series_speedup=min(stock_ms / m for m in allms),
            ms_graph_all=allg, ms_graph_median=statistics.median(allg),
            graph_speedup_vs_stock=stock_g / statistics.median(allg),
            graph_worst_series_speedup=min(stock_g / m for m in allg),
            sass_sha256=runs[0]["sass_sha256"], sass_instructions=runs[0]["sass_instructions"],
        )
    doc = dict(fixture=dict(requests=NUM_REQUESTS, extend_len=EXTEND_LEN, seq_len=SEQ_LEN,
                            M=results["stock"][0]["M"], N=results["stock"][0]["N"],
                            heads=INDEX_N_HEADS, head_dim=INDEX_HEAD_DIM,
                            clean_logits=False),
               gpu=results["stock"][0]["gpu"], gpu_uuid=results["stock"][0]["gpu_uuid"],
               order=order, series=a.series, reps=a.reps,
               correctness=exact, summary=summary)
    (outdir / "probe.json").write_text(json.dumps(doc, indent=2))

    print("\n=== leaf probe (median over all series) ===")
    print(f"GPU {doc['gpu']} {doc['gpu_uuid']}   fixture M={doc['fixture']['M']} N={doc['fixture']['N']}")
    for arm in arms:
        s = summary[arm]
        note = ""
        if arm in exact:
            note = "bit-exact" if exact[arm]["bit_exact"] else \
                   f"NOT bit-exact (sum {exact[arm]['sum']!r} vs {exact[arm]['stock_sum']!r})"
        if arm == "diag_noreduce":
            note = "DIAGNOSTIC, numerically invalid"
        print(f"  {arm:14s} eager {s['ms_median']*1e3:7.2f}us {s['speedup_vs_stock']:6.4f}x "
              f"(worst {s['worst_series_speedup']:6.4f}x) | graph {s['ms_graph_median']*1e3:7.2f}us "
              f"{s['graph_speedup_vs_stock']:6.4f}x (worst {s['graph_worst_series_speedup']:6.4f}x)  {note}")
    print("\n  gate: leaf AND containing region >= 1.03 on every series")
    return 0


if __name__ == "__main__":
    sys.exit(main())
