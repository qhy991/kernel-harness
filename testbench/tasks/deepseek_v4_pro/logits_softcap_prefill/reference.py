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
from sglang.srt.layers.triton_ops.softcap import softcap_inplace_logits
def get_inputs(a, device): return {"logits":torch.randn(a["M"],a["E"],device=device,dtype=torch.bfloat16)}
@torch.no_grad()
def run(logits): return softcap_inplace_logits(logits,30.0)
