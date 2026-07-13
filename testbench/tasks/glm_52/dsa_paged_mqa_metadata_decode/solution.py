import importlib.util
import os
import sys
import sysconfig

_profile_path = os.path.join(sysconfig.get_path("stdlib"), "profile.py")
_profile_spec = importlib.util.spec_from_file_location("profile", _profile_path)
_profile_module = importlib.util.module_from_spec(_profile_spec)
_profile_spec.loader.exec_module(_profile_module)
sys.modules["profile"] = _profile_module

import torch
from sglang.jit_kernel.dsv4.attn import get_paged_mqa_logits_metadata
def get_inputs(a, device): return {"seq_lens":torch.full((a["M"],),1024,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(seq_lens): return get_paged_mqa_logits_metadata(seq_lens,64,16)
