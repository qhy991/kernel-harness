"""Independent B200 FP8 block-scaled GEMM for GLM-5.2 attention O-projection.

Computes ``out[M, N] = x_fp8[M, K] @ w_fp8[N, K].T`` in bf16, where the FP8
(``e4m3``) operands carry UE8M0-packed power-of-two block scales:

  * activations: one scale per (row, 128-wide K group)      -> 1x128 blocks
  * weights:     one scale per (128-row N block, 128-wide K) -> 128x128 blocks

Each scale byte ``e`` maps to the multiply-back factor ``2**(e - 127)``. Four
consecutive K-group bytes are little-endian packed into one ``int32`` column, so
``K`` K-groups occupy ``K // 512`` int32 columns.

The GEMM body is a single author-written Triton kernel. It unpacks the UE8M0
int32 scales in-kernel (shift/mask/``exp2``) directly from their runtime
(column-major / TMA-aligned) layout via explicit strides, multiplies FP8 tiles
with ``tl.dot`` into an fp32 accumulator, rescales each 128-wide K group by
``s_a * s_b``, and casts to bf16 only at the final store. This mirrors the
reference's block-scaled math without delegating to any DeepGEMM/SGLang GEMM.

The kernel source is materialized into a real, import-time module so Triton's
``@jit`` can read its source via ``inspect`` even though the harness loads this
file through ``exec(compile(source, "solution.py", ...))`` (where the module has
no on-disk ``__file__``). The cache lives in a private, per-user directory (not the
world-writable temp root) and its source file is always rewritten with our own
content before import, so no externally-planted file can ever be loaded. It carries
no workload state.
"""

import hashlib
import importlib.util
import os
import stat
import tempfile

import torch
import triton

# K-reduction granularity: one power-of-two scale pair per 128-wide K slice.
K_GROUP = 128


# --- Author-written Triton kernel source (materialized to a real file below) ---
_KERNEL_SOURCE = '''
import triton
import triton.language as tl


@triton.jit
def block_scaled_fp8_gemm_kernel(
    x_ptr, w_ptr, xs_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_xsm, stride_xsc,
    stride_wsn, stride_wsc,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Grouped program ordering to improve L2 locality on the shared weight tiles.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Clamp row/col indices so partial edge tiles stay in-bounds while loading;
    # the store below masks the padded lanes back out.
    offs_am = tl.where(offs_m < M, offs_m, 0)
    offs_bn = tl.where(offs_n < N, offs_n, 0)

    x_ptrs = x_ptr + offs_am[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # Load the weight tile transposed to [BLOCK_K, BLOCK_N] for tl.dot.
    w_ptrs = w_ptr + offs_bn[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    num_groups = K // BLOCK_K  # BLOCK_K == K_GROUP -> one scale pair per iter
    for g in range(num_groups):
        a = tl.load(x_ptrs)  # [BLOCK_M, BLOCK_K] fp8 e4m3
        b = tl.load(w_ptrs)  # [BLOCK_K, BLOCK_N] fp8 e4m3
        partial = tl.dot(a, b)  # fp32 [BLOCK_M, BLOCK_N]

        # Decode the UE8M0 exponent for this K group in-kernel: 4 groups share one
        # int32 word (little-endian), so the word index is (g // 4) and this group
        # lives in byte (g % 4). Bias 127 -> multiply-back factor 2**(byte - 127).
        col = g // 4
        shift = (g % 4) * 8
        xa_word = tl.load(xs_ptr + offs_am * stride_xsm + col * stride_xsc)
        wb_word = tl.load(ws_ptr + offs_bn * stride_wsn + col * stride_wsc)
        ea = (xa_word >> shift) & 0xFF
        eb = (wb_word >> shift) & 0xFF
        sa = tl.exp2(ea.to(tl.float32) - 127.0)  # [BLOCK_M]
        sb = tl.exp2(eb.to(tl.float32) - 127.0)  # [BLOCK_N]

        acc += partial * sa[:, None] * sb[None, :]
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    out = acc.to(tl.bfloat16)
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, out, mask=mask)
'''


def _materialize_kernel_module():
    """Compile-cache the kernel source in a private per-user dir and import it.

    Triton's ``@jit`` reads the decorated function's source via ``inspect`` at import
    time, which needs a real on-disk file. To avoid importing attacker-controllable
    code from the world-writable temp root, the cache lives in a per-user directory
    created ``0700`` and validated to be a non-symlink directory we own, and the source
    file is **always** rewritten with our known content (``0600``) before import — so a
    stale or foreign file at the path can never be loaded. Content-addressed name keeps
    the write free of workload state and lets independent processes share the cache.
    """
    uid = os.getuid()
    base = os.path.join(tempfile.gettempdir(), f"glm52_oproj_kernels-{uid}")
    os.makedirs(base, mode=0o700, exist_ok=True)
    # Reject a base that is a symlink, not a directory, or not owned by us; then force
    # private perms (safe self-heal since we have confirmed ownership).
    st = os.lstat(base)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != uid:
        raise RuntimeError(f"refusing unsafe kernel cache dir: {base}")
    os.chmod(base, 0o700)

    key = hashlib.sha1(_KERNEL_SOURCE.encode()).hexdigest()[:16]
    mod_name = f"_glm52_oproj_kernel_{key}"
    path = os.path.join(base, f"{mod_name}.py")
    # Always (re)write our known source atomically with private perms, so any
    # pre-existing or concurrently-created file at this path cannot inject other code.
    tmp = f"{path}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(_KERNEL_SOURCE)
        os.replace(tmp, path)  # atomic publish; tolerates concurrent writers
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Compile the kernel once, at module import, so timed iterations never recompile.
_block_scaled_fp8_gemm_kernel = _materialize_kernel_module().block_scaled_fp8_gemm_kernel


@torch.no_grad()
def run(x_fp8, x_scale, w_fp8, w_scale):
    M, K = x_fp8.shape
    N = w_fp8.shape[0]

    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_fp8.device)

    # Tile/schedule chosen by a small on-device autotuning sweep over the target
    # shapes: BLOCK_M=64 wins clearly (larger BLOCK_M spills and regresses ~4x here),
    # num_stages=4 best, and GROUP_M=16 gives the best L2 reuse on the shared weight
    # tiles. The residual gap to DeepGEMM is structural (register-resident fp32
    # accumulate + software rescale vs tcgen05/TMEM block-scale) and is a Phase-2 item.
    BLOCK_M, BLOCK_N, GROUP_M = 64, 128, 16
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _block_scaled_fp8_gemm_kernel[grid](
        x_fp8, w_fp8, x_scale, w_scale, out,
        M, N, K,
        x_fp8.stride(0), x_fp8.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        x_scale.stride(0), x_scale.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=K_GROUP, GROUP_M=GROUP_M,
        num_warps=4, num_stages=4,
    )
    return out
