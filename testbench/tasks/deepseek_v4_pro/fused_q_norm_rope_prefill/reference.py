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
from sglang.jit_kernel.dsv4.elementwise import fused_q_norm_rope
def get_inputs(a, device):
    m=a["M"]; freqs=torch.polar(torch.ones((32768,32),device=device), torch.randn((32768,32),device=device)).to(torch.complex64)
    return {"q_input":torch.randn(m,8,512,device=device,dtype=torch.bfloat16),"q_output":torch.empty(m,8,512,device=device,dtype=torch.bfloat16),"freqs_cis":freqs,"positions":torch.randint(0,32768,(m,),device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q_input,q_output,freqs_cis,positions):
    fused_q_norm_rope(q_input,q_output,1e-6,freqs_cis,positions); return q_output
