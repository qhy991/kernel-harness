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
from sgl_kernel import moe_align_block_size
def get_inputs(a, device):
    m,e,k=a["M"],a["E"],a["top_k"]; n=m*k; cap=((n+e*128+127)//128)*128
    return {"topk_ids":torch.randint(0,e,(m,k),device=device,dtype=torch.int32),"sorted_token_ids":torch.full((cap,),-1,device=device,dtype=torch.int32),"expert_ids":torch.full((cap//128,),-1,device=device,dtype=torch.int32),"num_tokens_post_pad":torch.full((1,),-1,device=device,dtype=torch.int32),"cumsum":torch.full((e+1,),-1,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(topk_ids,sorted_token_ids,expert_ids,num_tokens_post_pad,cumsum):
    moe_align_block_size(topk_ids,256,128,sorted_token_ids,expert_ids,num_tokens_post_pad,cumsum); return cumsum
