import sys,json,ast,base64,zlib,hashlib,io,zipfile
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from medvqa.alignment import masked_alignment_loss
from medvqa.attention import PatchAttentionVQA

torch.set_num_threads(2)
x=torch.zeros(3,4,requires_grad=True);targets=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,0,0]])
flags=torch.tensor([True,True,False])
loss=masked_alignment_loss(x.log_softmax(-1),targets,flags)
assert torch.allclose(loss,torch.log(torch.tensor(4.)))
loss.backward();assert x.grad[2].abs().sum()==0 and x.grad[:2].abs().sum()>0
assert torch.isfinite(x.grad).all()
zero=masked_alignment_loss(x.log_softmax(-1),targets,torch.zeros(3,dtype=torch.bool))
assert zero.item()==0
# Loss decreases when probability is moved toward the eligible target.
y=torch.tensor([[3.,0,0,0],[0,3.,0,0],[0,0,0,0]])
assert masked_alignment_loss(y.log_softmax(-1),targets,flags)<loss
# Only the loss changes between arms: identical initial tensors and RNG stream.
initial=None;grads=[]
for weight in [0.,.1]:
 torch.manual_seed(42);m=PatchAttentionVQA(16,8,8,4,.2)
 if initial is None:initial={k:v.clone() for k,v in m.state_dict().items()}
 else:assert all(torch.equal(initial[k],v) for k,v in m.state_dict().items())
 p=torch.randn(3,4,16);q=torch.randn(3,8)
 logits,a,log_a=m(p,q)
 ce=F.cross_entropy(logits,torch.tensor([0,1,2]))
 total=ce if weight==0 else ce+weight*masked_alignment_loss(log_a,targets,flags)
 total.backward();grads.append(m.query.weight.grad.clone())
assert not torch.allclose(grads[0],grads[1])
root=Path(__file__).resolve().parents[1]
nb=json.loads((root/'notebooks/06_mask_supervision/06_mask_supervision_comparison.ipynb').read_text())
values={}
for cell in nb['cells']:
 if cell['cell_type']!='code':continue
 for n in ast.parse('\n'.join(l for l in cell['source'].splitlines() if not l.startswith('%'))).body:
  if isinstance(n,ast.Assign):
   for t in n.targets:
    if isinstance(t,ast.Name) and t.id in ['INITIAL_SHA256','INITIAL_COMPRESSED_B64','ALLOWLIST']:
     values[t.id]=ast.literal_eval(n.value)
with zipfile.ZipFile(root/'artifacts/notebook_06/notebook_06_assets.zip') as package:
 raw=package.read('initial_head.pt')
assert hashlib.sha256(raw).hexdigest()==values['INITIAL_SHA256']
assert raw==(root/'runs/05_cross_attention/seed42_lambda0/outputs/initial_head.pt').read_bytes()
assert values['ALLOWLIST']==json.loads((root/'runs/04_mask_supervision/reviewed_pilot/pilot_alignment_allowlist.json').read_text())
state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
PatchAttentionVQA().load_state_dict(state,strict=True)
print('PASS: masked KL, empty batch, ineligible gradients, loss direction, paired initialisation, changed supervision gradient, exact companion checkpoint and embedded allowlist.')
