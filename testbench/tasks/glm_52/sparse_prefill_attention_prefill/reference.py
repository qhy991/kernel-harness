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
from sgl_kernel.flash_mla import flash_mla_sparse_fwd
def get_inputs(a, device):
    m=a["M"]; return {"q":torch.randn(m,128,512,device=device,dtype=torch.bfloat16),"kv":torch.randn(256,1,512,device=device,dtype=torch.bfloat16),"indices":torch.randint(0,256,(m,1,64),device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q,kv,indices): return flash_mla_sparse_fwd(q,kv,indices,512**-0.5)[0]
