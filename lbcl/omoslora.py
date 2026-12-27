"""O-MoSLoRA Q/V adapter layers with fused frozen history and cached per-stage QR orthonormal bases.
Call refresh(mods) after add_subject and after any restore()."""
import torch
from torch import nn
from torch.nn import functional as F
class Adapter(nn.Module):
 def __init__(self,inside,outside,mixers,rank=8,alpha=32,device=None):
  super().__init__();self.A=nn.Parameter(torch.empty(rank,inside,device=device,dtype=torch.float32));self.B=nn.Parameter(torch.zeros(outside,rank,device=device,dtype=torch.float32));self.mixers=nn.ParameterList([nn.Parameter(torch.eye(rank,device=device)) for _ in range(mixers)]);nn.init.normal_(self.A,std=.02);self.scale=alpha/rank
 def forward(self,x):
  z=F.linear(x,self.A)
  for m in self.mixers:z=F.linear(z,m)
  return F.linear(z,self.B)*self.scale
class Wrapped(nn.Module):
 def __init__(self,base,mixers):
  super().__init__();self.base=base;self.adapters=nn.ModuleList();self.nmixers=mixers;self.base.requires_grad_(False);self.nhist=0;self.cache=None;self.active=[]
 def add(self):
  self.adapters.requires_grad_(False)
  for p in self.adapters.parameters():p.grad=None
  a=Adapter(self.base.in_features,self.base.out_features,self.nmixers,device=self.base.weight.device);self.adapters.append(a)
  self.nhist=0;self.cache=None;self.active=list(self.adapters);return a
 @torch.no_grad()
 def freeze_history(self):
  hist=list(self.adapters)[:-1];self.nhist=len(hist);self.active=list(self.adapters)[self.nhist:]
  if not hist:self.cache=None;return
  A=torch.cat([h.A for h in hist],0);B=torch.cat([h.B for h in hist],1)
  M=[torch.stack([h.mixers[i] for h in hist]) for i in range(self.nmixers)]
  V=torch.cat([torch.linalg.qr(h.A.T.float(),mode='reduced')[0] for h in hist],1)
  self.cache={'A32':A.detach().clone(),'A':A.to(torch.bfloat16),'B':B.to(torch.bfloat16),'M':[m.to(torch.bfloat16) for m in M],'V':V,'k':len(hist),'rank':hist[0].A.shape[0],'scale':hist[0].scale}
 def forward(self,x):
  y=self.base(x);c=self.cache
  if c is not None:
   sh=x.shape;z=F.linear(x.reshape(-1,sh[-1]),c['A']).view(-1,c['k'],c['rank'])
   for m in c['M']:z=torch.einsum('nkr,ksr->nks',z,m)
   y=y+(F.linear(z.reshape(-1,c['k']*c['rank']),c['B'])*c['scale']).view(*sh[:-1],-1)
  for a in (self.active if self.nhist or self.active else self.adapters):y=y+a(x)
  return y
 def orth(self,kind):
  if len(self.adapters)<2:return self.base.weight.new_zeros((),dtype=torch.float32)
  a=self.adapters[-1].A;c=self.cache
  assert c is not None and self.nhist==len(self.adapters)-1,'stale history cache: call C.refresh(mods)'
  if kind=='qr':
   u=torch.linalg.qr(a.T.float(),mode='reduced')[0]
   return (c['V'].T@u).square().sum()
  return a.new_zeros(())
def inject(model,mixers):
 model.requires_grad_(False);mods=[]
 for name,m in list(model.named_modules()):
  if isinstance(m,nn.Linear) and name.split('.')[-1] in ['q_proj','v_proj']:
   parent,attr=name.rsplit('.',1);w=Wrapped(m,mixers);setattr(model.get_submodule(parent),attr,w);mods.append((name,w))
 assert mods,'No Q/V linear projections; unsupported backbone must not silently run'
 return mods
def adapter_parameters(mods):return [p for _,m in mods for p in m.adapters.parameters()]
def state(mods):return {n:{k:v.detach().cpu().clone() for k,v in m.adapters.state_dict().items()} for n,m in mods}
def refresh(mods):
 for _,m in mods:m.freeze_history()
def restore(mods,s):
 for n,m in mods:m.adapters.load_state_dict(s[n],strict=True)
 refresh(mods)
def add_subject(mods):return [p for _,m in mods for p in m.add().parameters()]
