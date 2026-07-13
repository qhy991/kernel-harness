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
from sglang.srt.layers.mhc import mhc_fused_post_pre
def get_inputs(a, device):
    m,h=a["M"],a["H"]; c=2; return {"x":torch.randn(m,h,device=device,dtype=torch.bfloat16),"residual":torch.randn(m,c,h,device=device,dtype=torch.bfloat16),"post_layer_mix":torch.randn(m,c,device=device),"comb_res_mix":torch.randn(m,c,c,device=device),"fn":torch.randn(c*2+c*c,c*h,device=device),"hc_scale":torch.ones(3,device=device),"hc_base":torch.ones(c*2+c*c,device=device)}
@torch.no_grad()
def run(x,residual,post_layer_mix,comb_res_mix,fn,hc_scale,hc_base): return mhc_fused_post_pre(x,residual,post_layer_mix,comb_res_mix,fn,hc_scale,hc_base,1e-6,1e-6,1e-6,1.0,1)[-1]
