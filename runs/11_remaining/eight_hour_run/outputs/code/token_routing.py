"""Token-level bidirectional fusion and question-predicted soft routing."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class TokenRoutingVQA(nn.Module):
    def __init__(self,answer_count,category_count,closed_support,open_support,
                 routing=True,patch_dim=768,text_dim=512,hidden_dim=128,dropout=.2):
        super().__init__();self.routing=routing;self.h=hidden_dim
        self.pnorm=nn.LayerNorm(patch_dim);self.tnorm=nn.LayerNorm(text_dim)
        self.q1=nn.Linear(text_dim,hidden_dim);self.k1=nn.Linear(patch_dim,hidden_dim);self.v1=nn.Linear(patch_dim,hidden_dim)
        self.q2=nn.Linear(hidden_dim,hidden_dim);self.k2=nn.Linear(text_dim,hidden_dim);self.v2=nn.Linear(text_dim,hidden_dim)
        self.fnorm=nn.LayerNorm(2*hidden_dim)
        def head(out):return nn.Sequential(nn.Linear(2*hidden_dim,256),nn.ReLU(),nn.Dropout(dropout),nn.Linear(256,out))
        self.answer_head=head(answer_count)
        self.closed_head=head(answer_count);self.open_head=head(answer_count)
        self.type_head=nn.Linear(text_dim,2);self.category_head=nn.Linear(text_dim,category_count)
        self.register_buffer('closed_support',torch.as_tensor(closed_support,dtype=torch.bool))
        self.register_buffer('open_support',torch.as_tensor(open_support,dtype=torch.bool))
        if not self.closed_support.any() or not self.open_support.any():raise ValueError('Both training supports must be nonempty')
        if not (self.closed_support|self.open_support).all():raise ValueError('Training vocabulary must be covered')
        # Construct all modules for paired initialisation, freeze unused answer modules.
        self.answer_head.requires_grad_(not routing)
        self.closed_head.requires_grad_(routing);self.open_head.requires_grad_(routing)
    def forward(self,patches,tokens,valid):
        if not valid.any(1).all():raise ValueError('Each question must contain a valid token')
        p=self.pnorm(patches);t=self.tnorm(tokens);weights=valid.to(t.dtype)
        scores=self.q1(t)@self.k1(p).transpose(-1,-2)/math.sqrt(self.h)
        token_attention=scores.softmax(-1)
        attention=(token_attention*weights.unsqueeze(-1)).sum(1)/weights.sum(1,keepdim=True)
        visual=(token_attention@self.v1(p)*weights.unsqueeze(-1)).sum(1)/weights.sum(1,keepdim=True)
        back=(self.q2(visual).unsqueeze(1)@self.k2(t).transpose(-1,-2)).squeeze(1)/math.sqrt(self.h)
        back=back.masked_fill(~valid,float('-inf')).softmax(-1)
        text=(back.unsqueeze(1)@self.v2(t)).squeeze(1)
        fused=self.fnorm(torch.cat([visual,text],-1))
        pooled=(t*weights.unsqueeze(-1)).sum(1)/weights.sum(1,keepdim=True)
        type_logits=self.type_head(pooled);category_logits=self.category_head(pooled)
        if self.routing:
            closed=F.log_softmax(self.closed_head(fused).masked_fill(~self.closed_support,float('-inf')),-1)
            opened=F.log_softmax(self.open_head(fused).masked_fill(~self.open_support,float('-inf')),-1)
            gate=F.log_softmax(type_logits,-1)
            log_probs=torch.logaddexp(closed+gate[:,0:1],opened+gate[:,1:2])
        else:log_probs=F.log_softmax(self.answer_head(fused),-1)
        return log_probs,attention,attention.clamp_min(1e-30).log(),type_logits,category_logits
