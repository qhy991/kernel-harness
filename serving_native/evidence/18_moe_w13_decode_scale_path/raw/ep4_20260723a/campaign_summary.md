# Goal 18 EP4 diagnostic

These world-size-4 results are not TP8/DP8/EP8 evidence.

| Arm | Task | Reference p50 ms | Candidate p50 ms | Paired p50 | Paired p10 | Minimum |
|---|---|---:|---:|---:|---:|---:|
| direct | ep4_deepep_ll_moe_region_decode_m16 | 0.602144 | 0.570592 | 1.035463x | 0.947457x | 0.736218x |
| direct | ep4_deepep_ll_moe_region_decode_m32 | 0.599808 | 0.580848 | 1.024553x | 0.964487x | 0.914951x |
| identity | ep4_deepep_ll_combine_decode_m16 | 0.045408 | 0.045216 | 0.986330x | 0.700696x | 0.529300x |
| identity | ep4_deepep_ll_combine_decode_m32 | 0.043472 | 0.046048 | 0.957018x | 0.596279x | 0.575517x |
| identity | ep4_deepep_ll_dispatch_decode_m16 | 0.060320 | 0.051088 | 1.069652x | 0.703438x | 0.596303x |
| identity | ep4_deepep_ll_dispatch_decode_m32 | 0.047616 | 0.054320 | 0.869214x | 0.587444x | 0.346409x |
| identity | ep4_deepep_ll_moe_region_decode_m16 | 0.574704 | 0.574384 | 0.992547x | 0.912148x | 0.845963x |
| identity | ep4_deepep_ll_moe_region_decode_m32 | 0.636560 | 0.632080 | 1.008019x | 0.906971x | 0.870843x |
| registry | ep4_deepep_ll_moe_region_decode_m16 | 0.604192 | 0.640096 | 0.908235x | 0.102873x | 0.066438x |
| registry | ep4_deepep_ll_moe_region_decode_m32 | 0.621936 | 0.658224 | 0.925301x | 0.068731x | 0.054521x |

Strict errors: 0
