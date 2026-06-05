import torch
from torch import nn
import torch.nn.functional as F

class mha(nn.Module):
    def __init__(self,nh,d):
        super().__init__()
        self.nh=nh
        self.d=d
        assert d % nh ==0
        self.hd=d//nh
        self.q=nn.Linear(d,d)
        self.k=nn.Linear(d,d)
        self.v=nn.Linear(d,d)
        self.o=nn.Linear(d,d)
    def forward(self,x,mask):
        b,l,d=x.size()
        qv=self.q(x).view(b,l,self.nh,self.hd).transpose(1,2)
        kv=self.k(x).view(b,l,self.nh,self.hd).transpose(1,2)
        vv=self.v(x).view(b,l,self.nh,self.hd).transpose(1,2)
        scores=F.softmax(torch.matmul(qv,kv.transpose(-1,-2))/self.hd**0.5,-1)
        if mask is not None:
            scores=scores.masked_fill(mask,-float('inf')) 
        ov=torch.matmul(scores,vv).transpose(1,2).contiguous().view(b,l,d)
        return self.o(ov)

class gqa(nn.Module):
    def __init__(self,d,qh,kh):
        super().__init__()
        self.d=d
        self.qh=qh
        self.kh=kh
        
        assert d % qh==0
        assert qh%kh==0
        self.q=nn.Linear(d,d)
        self.o=nn.Linear(d,d)
        self.k=nn.Linear(d,d//qh*kh)
        self.v=nn.Linear(d,d//qh*kh)
        
    def forward(self,x,mask=None):
        b,l,_=x.size()
        qv=self.q(x).view(b,l,-1,self.d//self.qh).transpose(1,2)
        kv=self.k(x).view(b,l,-1,self.d//self.qh).transpose(1,2).repeat_interleave(self.qh//self.kh,dim=1)
        vv=self.v(x).view(b,l,-1,self.d//self.qh).transpose(1,2).repeat_interleave(self.qh//self.kh,dim=1)
        attscore=torch.matmul(qv,kv.transpose(-1,-2))//(self.d//self.qh)**0.5
        if mask is not None:
            attscore=attscore.masked_fill(mask,-float('inf'))
        ov=torch.matmul(F.softmax(attscore,-1),vv).transpose(1,2).contiguous().view(b,l,-1)
        return self.o(ov)