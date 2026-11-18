import sys,unittest,math
from pathlib import Path
from itertools import combinations
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from medvqa.attention import PatchAttentionVQA
from medvqa.robustness_models import UniformAttentionVQA,ImageOnlyVQA,uniform_forward
from medvqa.robustness_stats import chance_iou,signed_rank_exact

class RobustnessTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.args=dict(patch_dim=8,question_dim=6,hidden_dim=4,answer_count=3,dropout=0)
        self.p=torch.randn(2,5,8);self.q=torch.randn(2,6)
    def test_uniform_matches_zero_query_key(self):
        m=PatchAttentionVQA(**self.args).eval()
        with torch.no_grad():
            m.query.weight.zero_();m.query.bias.zero_()
            expected=m(self.p,self.q)
            actual=uniform_forward(m,self.p,self.q)
        for a,b in zip(expected,actual):self.assertTrue(torch.allclose(a,b,atol=1e-6))
    def test_uniform_training_gradients(self):
        m=UniformAttentionVQA(**self.args);m(self.p,self.q)[0].sum().backward()
        self.assertFalse(m.query.weight.requires_grad)
        self.assertIsNone(m.query.weight.grad)
        self.assertGreater(m.value.weight.grad.abs().sum(),0)
    def test_image_only_question_independent(self):
        m=ImageOnlyVQA(**self.args).eval()
        self.assertTrue(torch.equal(m(self.p,self.q)[0],m(self.p,torch.randn_like(self.q)*100)[0]))
    def test_chance_matches_exhaustive_subsets(self):
        region={0,1,2}
        observed=sum(len(region&set(s))/len(region|set(s)) for s in combinations(range(7),2))/math.comb(7,2)
        self.assertAlmostEqual(chance_iou(3,7,2),observed)
        self.assertEqual(chance_iou(0),0)
        self.assertAlmostEqual(chance_iou(196),40/196)
    def test_signed_rank_extremes_ties_zeros(self):
        self.assertEqual(signed_rank_exact([1,2,3,4,5])['p_two_sided'],.0625)
        self.assertEqual(signed_rank_exact([1,1,1,1,1])['p_two_sided'],.0625)
        self.assertEqual(signed_rank_exact([0,0,0])['p_two_sided'],1)
        self.assertEqual(signed_rank_exact([1,-1])['p_two_sided'],1)
        self.assertEqual(signed_rank_exact([0,1])['p_two_sided'],1)
if __name__=='__main__':unittest.main()
