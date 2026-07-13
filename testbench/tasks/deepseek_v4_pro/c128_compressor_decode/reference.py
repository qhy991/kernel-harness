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
from sglang.jit_kernel.dsv4.compress import CompressorDecodePlan, CompressorPrefillPlan, compress_forward
def get_inputs(a, device):
    m=a["M"]
    if False:
        plan=CompressorPrefillPlan.generate_legacy(128,torch.zeros(1,device=device,dtype=torch.int64),torch.tensor([m],dtype=torch.int64),torch.tensor([m],dtype=torch.int64),m,device)
    else:
        plan=CompressorDecodePlan.generate_legacy(128,torch.arange(m,device=device,dtype=torch.int64),torch.full((m,),128,device=device,dtype=torch.int64))
    return {"buffer":torch.randn(1024,128,1024,device=device,dtype=torch.bfloat16),"input":torch.randn(m,1024,device=device,dtype=torch.bfloat16),"ape":torch.randn(128,512,device=device,dtype=torch.bfloat16),"plan":plan}
@torch.no_grad()
def run(buffer,input,ape,plan): return compress_forward(buffer,input,ape,plan,head_dim=512,compress_ratio=128)
