"""SGLang's production vocab embedding baseline."""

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
