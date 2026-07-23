# Provisional smoke only

Correctness passed for M16 and M32, but inspection of the generated
specializations found `kNumSMs=128`. The isolated overlay had retained
DeepGEMM's module default instead of SGLang's production `get_num_sms()==148`.
The loader now mirrors stock runtime launch configuration; attempt d uses a
fresh cache and is the first production-grid smoke.
