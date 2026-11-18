import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from medvqa.token_routing import TokenRoutingVQA

class TokenRoutingTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(3)
  self.args=dict(answer_count=4,category_count=3,closed_support=[1,1,0,0],open_support=[0,1,1,1],patch_dim=8,text_dim=6,hidden_dim=4,dropout=0)
  self.p=torch.randn(3,5,8);self.t=torch.randn(3,7,6);self.valid=torch.tensor([[1,1,1,0,0,0,0],[1,1,1,1,1,1,1],[1,1,0,0,0,0,0]],dtype=torch.bool)
 def test_padding_invariance(self):
  m=TokenRoutingVQA(**self.args).eval();changed=self.t.clone();changed[~self.valid]=torch.randn_like(changed[~self.valid])*100
  for a,b in zip(m(self.p,self.t,self.valid),m(self.p,changed,self.valid)):self.assertTrue(torch.allclose(a,b,atol=1e-6))
 def test_probabilities_and_all_gradients(self):
  for route in [False,True]:
   m=TokenRoutingVQA(**self.args,routing=route);logp,a,loga,typ,cat=m(self.p,self.t,self.valid)
   self.assertTrue(torch.allclose(logp.exp().sum(-1),torch.ones(3),atol=1e-6))
   self.assertTrue(torch.allclose(a.sum(-1),torch.ones(3),atol=1e-6))
   loss=torch.nn.functional.nll_loss(logp,torch.tensor([0,2,3]))+.3*torch.nn.functional.cross_entropy(typ,torch.tensor([0,1,1]))+.3*torch.nn.functional.cross_entropy(cat,torch.tensor([0,1,2]))
   loss.backward()
   for name,p in m.named_parameters():
    if p.requires_grad:self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
 def test_same_initial_tensors_across_routing(self):
  torch.manual_seed(42);a=TokenRoutingVQA(**self.args,routing=False)
  torch.manual_seed(42);b=TokenRoutingVQA(**self.args,routing=True)
  self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
 def test_refuses_empty_questions(self):
  with self.assertRaises(ValueError):TokenRoutingVQA(**self.args)(self.p,self.t,torch.zeros_like(self.valid))
if __name__=='__main__':unittest.main()
