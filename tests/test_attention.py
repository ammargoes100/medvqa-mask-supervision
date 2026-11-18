"""CPU checks for the exact attention head embedded in notebook 05."""
import sys,json,ast,tempfile
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from medvqa.attention import PatchAttentionVQA

torch.set_num_threads(2)
torch.manual_seed(42)
model=PatchAttentionVQA(patch_dim=16,question_dim=8,hidden_dim=8,answer_count=4,dropout=0)
p=torch.randn(6,196,16);q=torch.randn(6,8);y=torch.arange(6)%4
logits,a,log_a=model(p,q)
assert logits.shape==(6,4) and a.shape==(6,196)
assert torch.allclose(a.sum(-1),torch.ones(6),atol=1e-6)
assert torch.allclose(log_a.exp(),a)
F.cross_entropy(logits,y).backward()
for m in (model.query,model.key,model.value):
 assert m.weight.grad is not None and m.weight.grad.abs().sum()>0 and torch.isfinite(m.weight.grad).all()
# Attention is used in the context; verify the complete formula independently.
model.eval()
with torch.no_grad():
 pn=model.patch_norm(p);qn=model.question_norm(q)
 scores=(model.query(qn)[:,None,:]*model.key(pn)).sum(-1)/(8**.5)
 expected_a=scores.softmax(-1)
 context=(expected_a[:,:,None]*model.value(pn)).sum(1)
 expected_logits=model.classifier(torch.cat([model.context_norm(context),qn],-1))
 assert torch.allclose(logits,expected_logits,atol=1e-6)
 # Permuting patch vectors permutes attention; their weighted context is unchanged.
 perm=torch.randperm(196)
 perm_logits,perm_a,_=model(p[:,perm],q)
 assert torch.allclose(perm_logits,logits,atol=1e-5)
 assert torch.allclose(perm_a,a[:,perm],atol=1e-6)
 # Different question vectors must affect attention on these nondegenerate inputs.
 assert not torch.allclose(model(p,-q)[1],a)
# Tiny-subset overfit catches loss/head integration problems.
opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=0)
for _ in range(100):
 opt.zero_grad();out,_,_=model(p,q);loss=F.cross_entropy(out,y);loss.backward();opt.step()
assert (model(p,q)[0].argmax(-1)==y).all()
with tempfile.TemporaryDirectory() as d:
 path=Path(d)/'head.pt';torch.save(model.state_dict(),path)
 other=PatchAttentionVQA(16,8,8,4,0)
 other.load_state_dict(torch.load(path,weights_only=True))
 assert torch.equal(other(p,q)[0],model(p,q)[0])
nb=json.loads((Path(__file__).resolve().parents[1]/'notebooks/05_cross_attention/05_cross_attention_baseline.ipynb').read_text())
embedded=next(c['source'] for c in nb['cells'] if c['cell_type']=='code' and 'class PatchAttentionVQA' in c['source'])
head_ast=next(n for n in ast.parse(embedded).body if isinstance(n,ast.ClassDef))
source_ast=next(n for n in ast.parse((Path(__file__).resolve().parents[1]/'src/medvqa/attention.py').read_text()).body if isinstance(n,ast.ClassDef))
assert ast.dump(head_ast)==ast.dump(source_ast)
print('PASS: shapes, probability sums, Q/K/V gradients, exact context formula, patch permutation, question sensitivity, tiny overfit, checkpoint roundtrip and notebook/source consistency.')
