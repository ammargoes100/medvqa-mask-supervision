"""Controls for frozen contextual CLIP patch features."""
import math
import torch
from torch import nn
from .attention import PatchAttentionVQA

def uniform_forward(model, patches, question):
    """Inference intervention: keep learned values/classifier, replace weights."""
    p=model.patch_norm(patches)
    q=model.question_norm(question)
    values=model.value(p)
    attention=torch.full(patches.shape[:2],1/patches.shape[1],device=patches.device,dtype=patches.dtype)
    context=values.mean(dim=1)
    logits=model.classifier(torch.cat([model.context_norm(context),q],dim=-1))
    return logits,attention,attention.log()

class UniformAttentionVQA(PatchAttentionVQA):
    """Train with uniform weights throughout; question still reaches classifier."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.query.requires_grad_(False)
        self.key.requires_grad_(False)
    def forward(self, patches, question):
        return uniform_forward(self,patches,question)

class ImageOnlyVQA(nn.Module):
    """Mean contextual patch head; no question input used, full-frame geometry."""
    def __init__(self,patch_dim=768,question_dim=512,hidden_dim=128,answer_count=220,dropout=0.2):
        super().__init__()
        self.patch_norm=nn.LayerNorm(patch_dim)
        self.value=nn.Linear(patch_dim,hidden_dim)
        self.context_norm=nn.LayerNorm(hidden_dim)
        self.classifier=nn.Sequential(nn.Linear(hidden_dim,256),nn.ReLU(),nn.Dropout(dropout),nn.Linear(256,answer_count))
    def forward(self,patches,question=None):
        context=self.value(self.patch_norm(patches)).mean(dim=1)
        attention=torch.full(patches.shape[:2],1/patches.shape[1],device=patches.device,dtype=patches.dtype)
        return self.classifier(self.context_norm(context)),attention,attention.log()
