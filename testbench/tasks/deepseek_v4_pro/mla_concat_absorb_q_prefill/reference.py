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
from sglang.jit_kernel.concat_mla import concat_mla_absorb_q
def get_inputs(a, device):
    m=a["M"]; return {"a":torch.randn(m,128,512,device=device,dtype=torch.bfloat16),"b":torch.randn(m,128,64,device=device,dtype=torch.bfloat16)}
@torch.no_grad()
def run(a,b): return concat_mla_absorb_q(a,b)
