# Provisional evidence invalidated by ELF audit

The candidate artifact (SHA-256 `208b78ba5f91da44f9ad28c9724f83dc7b777011f3a3226329e31d799bb5f1c4`)
lacks `DT_SYMBOLIC` and contains a dynamic `JUMP_SLOT` relocation for the weak
SM100 V32 sparse launcher. Because the candidate imported stock FlashMLA first,
the custom DSO could bind that call to stock. These correctness, timing and
profiler files do not prove execution of commit `5fa2b1f` and must not support a
candidate claim. They remain tracked as provisional provenance only.
