# Isolated codegen proof for the l2ep store instruction

nvcc -arch=sm_100a -cubin, CUDA 13.2 V13.2.78, host-side extension also
compiles clean with the full delta (torch cpp_extension, TVM_FFI_CUDA_ARCH_LIST=10.0a).

## stock (cute::SM90_TMA_STORE_2D form)
```
        /*00c0*/                   UTMASTG.2D [UR8], [UR12] ;     /* 0x000000080c0073b5 */
```

## l2ep (same instruction plus the .L2::cache_hint policy operand)
```
        /*00d0*/                   UTMASTG.2D [UR8], [UR14], desc[UR12] ;  /* 0x00000c080e0073b5 */
```

The identity adds exactly one descriptor operand to the store the epilogue
already issues. No extra instruction, barrier, transaction, allocation or
synchronization appears, which is what the pre-timing identity gate requires.
