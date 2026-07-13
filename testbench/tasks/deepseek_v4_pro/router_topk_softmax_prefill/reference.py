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
from sgl_kernel import topk_softmax
def get_inputs(a, device):
    m=a["M"]; k=a["top_k"]; e=a["E"]; return {"scores":torch.randn(m,e,device=device,dtype=torch.float32),"weights":torch.empty(m,k,device=device,dtype=torch.float32),"ids":torch.empty(m,k,device=device,dtype=torch.int32)}
@torch.no_grad()
def run(scores,weights,ids): topk_softmax(weights,ids,scores,True); return ids
