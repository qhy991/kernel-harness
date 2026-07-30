# Task 09 build and exact-binary evidence

## Bounded portfolio

KernelWiki's B200 two-SM, TMEM-ownership, TMA/mbarrier, and CLC constraints
bounded B1 to two CUTLASS 4.2.1 material binaries:

| Variant | Per-CTA tile | Overall two-CTA tile | Cluster | Graph grid | Dynamic shared memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1-128 | `128x128x128` | `256x128x128` | `2x1x1` | `[48,32,1]` | `223232 B` |
| B1-256 | `128x256x128` | `256x256x128` | `2x1x1` | `[32,24,1]` | `204800 B` |

Both consume production packed int32 UE8M0 K128 scales directly, allocate no
scale workspace, launch one GEMM node, and store directly to caller-owned
BF16 output. The built module is:

```text
f7ef56c4aa0987fc98deeb25d86f730502fdafc0c7d98a86dcd71978d4a61681
```

The source SHA is
`df65ff4189f161de01cd24451799bf67cc1312711a34375563e09dd42bd6115b`.
`builds/cutlass_build_manifest.json` records the exact CUTLASS 4.2.1 headers,
build fingerprint, cache root, portfolio, and module.

## PTX intent and SASS truth

The final audit binds every measured stock cubin plus the exact measured B1
module. PTX is recorded only as compiler intent; executed SASS is the
mechanism truth; paired containing-region latency decides promotion.

For the measured B1 module, the audit counted:

- 12 PTX `tcgen05.mma.cta_group::2` and two group-2 TMEM allocations;
- 24 SASS `UTCQMMA.2CTA`;
- 18 PTX and 8 SASS CLC markers;
- 152 PTX and 54 SASS mbarrier markers;
- 20 PTX and 68 SASS TMA markers;
- zero SASS local-memory load/store instructions.

ELF metadata independently records two `tcgen05` two-CTA attributes, two
two-SM TMEM attributes, and two CLC attributes. The exact graph nodes show one
kernel with cluster `[2,1,1]` for each variant. Stock is also one group-2
DeepGEMM kernel with grid `[148,1,1]`.

The wider kernel uses 165 registers; the narrower kernel uses 75. Both report
zero stack and local memory, with 1024 bytes static shared memory in the ELF
resource record. No spills justified a refinement, and latency was far outside
the within-3% trigger.

`results/binary.json` is the structured audit.
`binary_truth/` retains exact kernel symbols, resource reports, compressed
SASS, embedded B1 PTX, and separately compiled stock-instantiation PTX.

## Dynamic versus fixed DeepGEMM

The deciding measured cubins were:

| Lane | Cubin SHA256 |
| --- | --- |
| A0 dynamic | `49432588536a204decaffb9a28122f0dab730e71505465d1541aef988762f05c` |
| A1 NK dynamic | `f62593387371be5525d52dbdbfa01a5286db5882b2cf86e60117c462285e003a` |
| A1 fixed NK | `61bf25bb56fe51f32ebfcec0d9f28cf6cfdc9bd3b4a310e10d974ef3359a436b` |
| A1 MNK dynamic | `fd449a516c1be32678f9c719377a18be9b3d3d0e23e83941cfa17935b8e44145` |
| A1 fixed MNK | `a6ca2c8967a54f872feb6364ac1311f8c665f07b874c4465ae65bfdd830fae80` |
| authoritative B1 stock | `44868f3894e1ee506daa9e26b17e3c06e4c82e15f92eae026e078bc9dd5994b0` |

Dynamic cubin packaging differs across processes even when generated source
is byte-identical. Each exact measured cubin—not an assumed equivalent—was
disassembled and audited.
