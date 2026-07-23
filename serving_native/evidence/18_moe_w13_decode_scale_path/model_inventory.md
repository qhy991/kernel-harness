# Local GLM-5.2 model inventory

Inspected at `2026-07-23T14:55Z` under the configured model and Hugging Face
cache roots:

```text
/mnt/OS-oKqEXySb/models
/home/qinhaiyan/.cache/huggingface/hub
```

The only GLM-5.2-named entries are:

```text
/mnt/OS-oKqEXySb/models/GLM-5.2-NVFP4
/home/qinhaiyan/.cache/huggingface/hub/models--nvidia--GLM-5.2-NVFP4
```

The first directory is empty. The Hugging Face snapshot
`aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa` contains only `config.json` and
`generation_config.json`; it has no weight shards. Its configuration has
`quant_algo: NVFP4` and `quant_method: modelopt`, and the configuration SHA256
is:

```text
d3783a603e5aa9cb58eff7a5d8ac9c42d83156b229efe185c72e9e2dc8444923
```

No exact FP8 GLM-5.2 checkpoint is present in either configured root. NVFP4 is
a different expert dtype/recipe path and cannot be used as FP8 W13 or server
acceptance evidence. Consequently, the exact FP8 TP8/DP8/EP8 SGLang server
lane remains an external validation requirement.
