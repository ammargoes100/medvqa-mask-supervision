import torch
import torch.nn.functional as F

def masked_alignment_loss(log_attention, targets, eligible):
    if not bool(eligible.any()):
        return log_attention.sum()*0.0
    return F.kl_div(log_attention[eligible],targets[eligible],reduction='batchmean')
