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
from sglang.jit_kernel.dsv4.topk import plan_topk_v2, topk_transform_512_v2
def get_inputs(a, device):
    m=a["M"]; lens=torch.full((m,),1024,device=device,dtype=torch.int32)
    return {"scores":torch.randn(m,1024,device=device,dtype=torch.float32),"seq_lens":lens,"page_tables":torch.arange(16,device=device,dtype=torch.int32).expand(m,16).contiguous(),"out_page_indices":torch.full((m,512),-1,device=device,dtype=torch.int32),"metadata":plan_topk_v2(lens)}
@torch.no_grad()
def run(scores,seq_lens,page_tables,out_page_indices,metadata):
    topk_transform_512_v2(scores,seq_lens,page_tables,out_page_indices,64,metadata)
    # The persistent kernel has no ordering guarantee for equally partitioned
    # selections.  Page-index membership is the SGLang contract; canonicalize
    # that set here so the harness does not reject equivalent permutations.
    return torch.sort(out_page_indices, dim=-1).values
