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
from sglang.srt.layers.attention.triton_ops.dsa_metadata import fused_dsa_decode_metadata
def get_inputs(a, device):
    bs=a["M"]; max_len=128; seq=torch.full((bs,),64,device=device,dtype=torch.int32); req=torch.arange(bs,device=device,dtype=torch.int32); r2t=torch.arange(bs*max_len,device=device,dtype=torch.int32).view(bs,max_len)
    return {"seq_lens":seq,"req_pool_indices":req,"req_to_token":r2t,"cache_seqlens":torch.empty(bs,device=device,dtype=torch.int32),"cu_seqlens_k":torch.empty(bs+1,device=device,dtype=torch.int32),"page_table_1":torch.empty(bs,max_len,device=device,dtype=torch.int32),"dsa_cache_seqlens":torch.empty(bs,device=device,dtype=torch.int32),"dsa_cu_seqlens_k":torch.empty(bs+1,device=device,dtype=torch.int32),"real_page_table":torch.empty(bs,1,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(seq_lens,req_pool_indices,req_to_token,cache_seqlens,cu_seqlens_k,page_table_1,dsa_cache_seqlens,dsa_cu_seqlens_k,real_page_table):
    fused_dsa_decode_metadata(seq_lens,req_pool_indices,req_to_token,cache_seqlens,cu_seqlens_k,page_table_1,dsa_cache_seqlens,dsa_cu_seqlens_k,real_page_table,seq_lens.numel(),128,64,128); return real_page_table
