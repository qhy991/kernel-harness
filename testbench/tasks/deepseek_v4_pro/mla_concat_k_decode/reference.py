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
from sglang.jit_kernel.concat_mla import concat_mla_k
def get_inputs(a, device):
    m=a["M"]; return {"k":torch.empty(m,128,192,device=device,dtype=torch.bfloat16),"k_nope":torch.randn(m,128,128,device=device,dtype=torch.bfloat16),"k_rope":torch.randn(m,1,64,device=device,dtype=torch.bfloat16)}
@torch.no_grad()
def run(k,k_nope,k_rope): concat_mla_k(k,k_nope,k_rope); return k
