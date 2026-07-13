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
import deep_gemm
def _fp8(x):
    s=x.view(*x.shape[:-1],-1,128).abs().float().amax(-1).clamp_min(1e-6)/448
    return (x.view(*x.shape[:-1],-1,128).float()/s.unsqueeze(-1)).to(torch.float8_e4m3fn).view_as(x),s
def get_inputs(a, device):
    m=a["M"]; h=a["index_heads"]; q,qs=_fp8(torch.randn(m,h,128,device=device,dtype=torch.bfloat16)); k,ks=_fp8(torch.randn(256,128,device=device,dtype=torch.bfloat16))
    return {"q":q,"k":k,"k_scale":ks.squeeze(-1),"weights":torch.ones(m,h,device=device),"ks":torch.zeros(m,device=device,dtype=torch.int32),"ke":torch.full((m,),256,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(q,k,k_scale,weights,ks,ke): return deep_gemm.fp8_mqa_logits(q,(k,k_scale),weights,ks,ke,clean_logits=False,max_seqlen_k=256)
