"""Single-query patch attention for the frozen-CLIP Med-VQA pilot."""
import math
import torch
from torch import nn

class PatchAttentionVQA(nn.Module):
    """Pooled question queries contextual image patches; weights form answer context.

    This is one learned cross-attention query, not token-level bidirectional fusion.
    CLIP encoders are external and frozen. Patch vectors already contain position
    and globally mixed information, so attention is not causal localisation proof.
    """
    def __init__(self, patch_dim=768, question_dim=512, hidden_dim=128,
                 answer_count=220, dropout=0.2):
        super().__init__()
        self.patch_norm = nn.LayerNorm(patch_dim)
        self.question_norm = nn.LayerNorm(question_dim)
        self.query = nn.Linear(question_dim, hidden_dim)
        self.key = nn.Linear(patch_dim, hidden_dim)
        self.value = nn.Linear(patch_dim, hidden_dim)
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + question_dim, 256), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(256, answer_count))
        self.hidden_dim = hidden_dim

    def forward(self, patches, question):
        if patches.ndim != 3 or question.ndim != 2 or patches.shape[0] != question.shape[0]:
            raise ValueError('Expected patches [B,N,D] and questions [B,Q] with matching B')
        p = self.patch_norm(patches)
        q = self.question_norm(question)
        query = self.query(q)
        keys = self.key(p)
        values = self.value(p)
        scores = torch.einsum('bd,bnd->bn', query, keys) / math.sqrt(self.hidden_dim)
        log_attention = scores.log_softmax(dim=-1)
        attention = log_attention.exp()
        context = torch.einsum('bn,bnd->bd', attention, values)
        logits = self.classifier(torch.cat([self.context_norm(context), q], dim=-1))
        return logits, attention, log_attention
