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
from sglang.srt.layers.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
def get_inputs(a, device):
    return {"q_nope":torch.randn(4,128,512,device=device).to(torch.float8_e4m3fn),"q_rope":torch.randn(4,128,64,device=device).to(torch.float8_e4m3fn),"kv":torch.randn(256,1,576,device=device).to(torch.float8_e4m3fn),"indices":torch.randint(0,256,(4,1,64),device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q_nope,q_rope,kv,indices): return triton_sparse_mla_fwd(q_nope,q_rope,kv,indices,576**-0.5)
