import sys,json,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src/medvqa/extended'),str(ROOT/'src/medvqa')]
import numpy as np,pandas as pd,torch
from engine import grouped_folds,grouped_holdout,vocab,make_model,transfer_shared,fit,save_predictions
from diagnostics import calibration,confusion,paired_cluster
from robustness_stats import signed_rank_exact

torch.set_num_threads(1)
class SuiteTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
  self.frame=pd.DataFrame([{'row_id':str(i),'img_name':f'im{i//4}','question':f'q{i}',
    'answer_normalized':['yes','no','liver','lung'][i%4],'answer_type':'CLOSED' if i%4<2 else 'OPEN','content_type':'presence' if i%4<2 else 'organ'} for i in range(40)])
  self.features={'image_index':{f'im{i}':i for i in range(10)},'question_index':{f'q{i}':i for i in range(40)},
   'patches':torch.randn(10,196,768).half(),'tokens':torch.randn(40,4,512).half(),'valid':torch.ones(40,4,dtype=torch.bool),
   'global_image':torch.randn(10,512),'global_question':torch.randn(40,512),'bert':torch.randn(40,768)}
 def tearDown(self):self.tmp.cleanup()
 def test_folds_and_train_vocabulary(self):
  for a,b in grouped_folds(self.frame):self.assertFalse(set(self.frame.iloc[a].img_name)&set(self.frame.iloc[b].img_name))
  tr,va=grouped_holdout(self.frame);va=va.copy();va.loc[va.index[0],'answer_normalized']='unseen'
  self.assertNotIn('unseen',vocab(tr)['answers'])
 def test_transfer_preserves_target_output_and_support(self):
  v=vocab(self.frame);spec={'method':'token','routing':True};m=make_model(spec,v);source={k:x.clone()+1 if x.is_floating_point() else ~x for k,x in m.state_dict().items()}
  before={k:x.clone() for k,x in m.state_dict().items()};loaded=transfer_shared(m,source)
  self.assertIn('q1.weight',loaded);self.assertTrue(torch.equal(m.state_dict()['closed_support'],before['closed_support']))
  self.assertTrue(torch.equal(m.state_dict()['closed_head.3.weight'],before['closed_head.3.weight']))
 def test_training_resume_evaluation_calibration(self):
  tr,va=grouped_holdout(self.frame);device=torch.device('cpu');targets={tr.iloc[0].row_id:torch.full((196,),1/196)}
  for method in ['bert','clip_question','image_only','concat','token']:
   spec={'method':method,'routing':True,'lambda':.1,'grid':7};folder=self.root/method
   model,v,done=fit(tr,va,self.features,spec,42,folder,device,targets=targets,epochs=1)
   result=save_predictions(model,va,self.features,v,spec,folder,device,'validation')
   save_predictions(model,va,self.features,v,spec,folder,device,'test')
   self.assertEqual(result['n'],len(va));calibration(folder,v,va,va);confusion(folder)
   loaded,_,again=fit(tr,va,self.features,spec,42,folder,device,targets=targets,epochs=1);self.assertEqual(done,again)
   frame=pd.read_csv(folder/'test_predictions.csv');stats=paired_cluster(frame,frame,folder);self.assertEqual(stats['difference'],0);self.assertEqual(stats['mcnemar_exact_p_descriptive'],1)
 def test_fixed_epoch_cv_no_validation_selection(self):
  a,b=grouped_folds(self.frame)[0];spec={'method':'concat'}
  _,_,done=fit(self.frame.iloc[a],None,self.features,spec,42,self.root/'cv',torch.device('cpu'),epochs=2)
  self.assertEqual(done['best_epoch'],2)
if __name__=='__main__':unittest.main()

class DomainConversionTests(unittest.TestCase):
 def test_projection_transpose_qkv_split_and_strict_keys(self):
  from domain import convert_openai_state
  source={'text_projection':torch.arange(12).reshape(3,4).float(),
    'transformer.resblocks.0.attn.in_proj_weight':torch.arange(27).reshape(9,3).float(),
    'transformer.resblocks.0.attn.in_proj_bias':torch.arange(9).float(),
    'visual.transformer.resblocks.0.ln_1.weight':torch.ones(3)}
  expected={'text_projection.weight':torch.zeros(4,3),'vision_model.encoder.layers.0.layer_norm1.weight':torch.zeros(3)}
  for n in ['q','k','v']:
   expected[f'text_model.encoder.layers.0.self_attn.{n}_proj.weight']=torch.zeros(3,3)
   expected[f'text_model.encoder.layers.0.self_attn.{n}_proj.bias']=torch.zeros(3)
  converted=convert_openai_state(source,expected)
  self.assertTrue(torch.equal(converted['text_projection.weight'],source['text_projection'].T))
  self.assertTrue(torch.equal(converted['text_model.encoder.layers.0.self_attn.k_proj.weight'],source['transformer.resblocks.0.attn.in_proj_weight'][3:6]))
  with self.assertRaises(ValueError):convert_openai_state({**source,'unrecognised':torch.ones(1)},expected)
