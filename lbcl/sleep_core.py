"""Additive subject adapters in PyTorch's [output,input] weight convention."""
import torch
from torch import nn
from torch.nn import functional as F

class SubjectAdapter(nn.Module):
    def __init__(self,in_features,out_features,rank=8,alpha=32,device=None,dtype=None):
        super().__init__()
        factory={'device':device,'dtype':dtype}
        self.A=nn.Parameter(torch.empty(rank,in_features,**factory))
        self.M1=nn.Parameter(torch.empty(rank,rank,**factory))
        self.M2=nn.Parameter(torch.empty(rank,rank,**factory))
        self.B=nn.Parameter(torch.zeros(out_features,rank,**factory))
        for p in [self.A,self.M1,self.M2]:nn.init.normal_(p,mean=0,std=0.02)
        self.scaling=alpha/rank

    def forward(self,x):
        return F.linear(F.linear(F.linear(F.linear(x,self.A),self.M1),self.M2),self.B)*self.scaling

    def delta_weight(self):
        return (self.B@self.M2@self.M1@self.A)*self.scaling

class ContinualLinear(nn.Module):
    def __init__(self,base,rank=8,alpha=32):
        super().__init__()
        self.base=base
        self.base.requires_grad_(False)
        self.adapters=nn.ModuleList()
        self.rank=rank;self.alpha=alpha

    def add_subject(self):
        self.adapters.requires_grad_(False)
        for parameter in self.adapters.parameters():
            parameter.grad=None
        current=SubjectAdapter(self.base.in_features,self.base.out_features,self.rank,self.alpha,device=self.base.weight.device,dtype=self.base.weight.dtype)
        self.adapters.append(current)
        return current

    def forward(self,x):
        result=self.base(x)
        # Every previously seen adapter contributes at training AND evaluation.
        for adapter in self.adapters:result=result+adapter(x)
        return result

    def orthogonal_penalty(self):
        if len(self.adapters)<2:
            return self.base.weight.new_zeros((),dtype=torch.float32)
        current=self.adapters[-1].A.T.float()
        U,_=torch.linalg.qr(current,mode='reduced')
        loss=U.new_zeros(())
        for adapter in self.adapters[:-1]:
            with torch.no_grad():history,_=torch.linalg.qr(adapter.A.T.float(),mode='reduced')
            loss=loss+(history.T@U).square().sum()
        return loss

    @torch.no_grad()
    def merged_copy(self):
        layer=nn.Linear(self.base.in_features,self.base.out_features,bias=self.base.bias is not None,device=self.base.weight.device,dtype=self.base.weight.dtype)
        weight=self.base.weight.clone()
        for adapter in self.adapters:weight.add_(adapter.delta_weight())
        layer.weight.copy_(weight)
        if self.base.bias is not None:layer.bias.copy_(self.base.bias)
        layer.requires_grad_(False)
        return layer


class CachedLinear(ContinualLinear):
 def __init__(self,base,rank=8,alpha=32):
  super().__init__(base,rank,alpha);self.cache_enabled=True;self._qr=[];self._signature=None
 def signature(self):return tuple((a.A.data_ptr(),a.A._version) for a in list(self.adapters)[:-1])
 @torch.no_grad()
 def refresh_history(self):
  self._qr=[torch.linalg.qr(a.A.T.float(),mode='reduced')[0].detach() for a in list(self.adapters)[:-1]];self._signature=self.signature()
 def add_subject(self):
  current=super().add_subject();self.refresh_history();return current
 def orthogonal_penalty(self):
  if not self.cache_enabled:return super().orthogonal_penalty()
  if len(self.adapters)<2:return self.base.weight.new_zeros((),dtype=torch.float32)
  if self._signature!=self.signature():self.refresh_history()
  u=torch.linalg.qr(self.adapters[-1].A.T.float(),mode='reduced')[0];loss=u.new_zeros(())
  for history in self._qr:loss=loss+(history.T@u).square().sum()
  return loss
assert CachedLinear.forward is ContinualLinear.forward


def inject(model):
    model.requires_grad_(False)
    modules = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.rsplit('.', 1)[-1] in {'q_proj', 'v_proj'}:
            parent, attr = name.rsplit('.', 1)
            wrapper = CachedLinear(module, 8, 32)
            setattr(model.get_submodule(parent), attr, wrapper)
            modules.append((name, wrapper))
    if len(modules) != 56:
        raise ValueError('Expected 56 Q/V projections in Qwen2.5-1.5B')
    return modules


def add_subject(modules):
    params = []
    for _, module in modules:
        # Preserve BF16 initialization RNG before converting trainable adapters
        # to FP32. M1/M2 still consume normal draws before identity replacement.
        adapter = module.add_subject().float()
        with torch.no_grad():
            adapter.M1.copy_(torch.eye(8, device=adapter.A.device))
            adapter.M2.copy_(torch.eye(8, device=adapter.A.device))
        module.refresh_history()
        params.extend(adapter.parameters())
    return params


def state(modules):
    return {name: {k: v.detach().cpu().clone() for k, v in module.adapters.state_dict().items()}
            for name, module in modules}


def restore(modules, saved):
    for name, module in modules:
        module.adapters.load_state_dict(saved[name], strict=True)
        module.refresh_history()
