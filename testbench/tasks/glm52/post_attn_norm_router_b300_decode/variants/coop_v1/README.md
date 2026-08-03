# coop_v1

First mechanism probe for the post-attention norm/router boundary. It launches a
single 256-CTA cooperative kernel with two grid barriers:

1. exact FP32 residual-add/RMSNorm reduction and observable BF16 stores;
2. one CTA per router expert, using the dsv3 128-thread dot-product tree;
3. one CTA per live row for sigmoid + correction bias + top-8.

The launch fails closed unless CUDA occupancy reports that all 256 CTAs can be
resident simultaneously. This variant is experimental and is not wired into
SGLang production dispatch.
