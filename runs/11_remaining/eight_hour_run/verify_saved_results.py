from pathlib import Path
import sys,json,hashlib,zipfile
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score
ROOT=Path.cwd();base=ROOT/'runs/11_remaining/eight_hour_run';out=base/'outputs/runs'
sys.path[:0]=[str(ROOT/'src/medvqa/extended'),str(ROOT/'src/medvqa')]
from engine import make_model
from robustness_stats import signed_rank_exact
read=lambda p:json.loads(p.read_text())
load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
# Local torch1.13 weights-only loader does not support BINFLOAT metadata.
# Use a restricted unpickler for this optimizer checkpoint, never unrestricted pickle.
import pickle,types
class RestrictedCheckpointUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  allowed={('collections','OrderedDict'),('torch','BoolStorage'),('torch','ByteStorage'),('torch','FloatStorage'),('torch._utils','_rebuild_tensor_v2')}
  if (module,name) not in allowed:raise pickle.UnpicklingError('Rejected global '+module+'.'+name)
  return super().find_class(module,name)
restricted_pickle=types.ModuleType('restricted_checkpoint_pickle');restricted_pickle.Unpickler=RestrictedCheckpointUnpickler

frames={p.stem.replace('_annotations',''):pd.read_csv(p,keep_default_na=False) for p in out.glob('*_annotations.csv')}
allrows=pd.concat(frames.values()).drop_duplicates('row_id').set_index('row_id')
metrics_checked=0;fits=0;seconds=0
summaries={}
# Source integrity: code exactly matches supplied notebook11 assets.
with zipfile.ZipFile(ROOT/'artifacts/notebook_11/notebook_11_assets.zip') as z:
 for p in (base/'outputs/code').glob('*.py'):assert p.read_bytes()==z.read('assets/'+p.name)

def check_predictions(folder,split,v=None):
 global metrics_checked
 p=pd.read_csv(folder/f'{split}_predictions.csv',keep_default_na=False);m=read(folder/f'{split}_metrics.json')
 truth=allrows.loc[p.row_id]
 assert p.answer_normalized.tolist()==truth.answer_normalized.tolist()
 good=p.prediction.eq(p.answer_normalized)
 actual={'n':len(p),'correct':int(good.sum()),'accuracy':float(good.mean()),'macro_f1':float(f1_score(p.answer_normalized,p.prediction,average='macro'))}
 for kind in ['OPEN','CLOSED']:
  subset=p.answer_type.eq(kind)
  if subset.any():actual[kind.lower()+'_accuracy']=float(good[subset].mean())
 if v is not None:actual['answer_coverage']=float(p.answer_normalized.isin(v['answers']).mean())
 for k,x in actual.items():assert np.isclose(m[k],x,atol=1e-10),(folder,k)
 logs=load(folder/f'{split}_log_probs.pt');assert len(logs)==len(p) and torch.isfinite(logs).all()
 assert torch.allclose(logs.exp().sum(-1),torch.ones(len(p)),atol=1e-5)
 assert np.allclose(logs.exp().max(-1).values.numpy(),p.confidence.astype(float).to_numpy(),atol=1e-6)
 if v:
  assert logs.shape[1]==len(v['answers'])
  assert [v['answers'][i] for i in logs.argmax(-1).tolist()]==p.prediction.tolist()
 att=folder/f'{split}_attention.pt'
 if att.exists():
  maps=load(att);assert torch.isfinite(maps).all() and (maps>=0).all()
  assert len(maps)==len(p) and torch.allclose(maps.sum(-1),torch.ones(len(p)),atol=1e-5)
 metrics_checked+=1
 return m,p

for group,expected in [('cv',180),('grid',24),('domain',12)]:
 complete=list((out/group).rglob('complete.json'));assert len(complete)==expected
 for marker in complete:
  folder=marker.parent;done=read(marker);c=read(folder/'config.json');v=read(folder/'vocab.json');h=pd.read_csv(folder/'history.csv')
  assert done['config_hash']==hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
  train=allrows.loc[c['train_rows']];assert v['answers']==sorted(train.answer_normalized.unique())
  assert len(h)==30==c['epochs'] and h.epoch.tolist()==list(range(1,31)) and np.isfinite(h.train_loss).all()
  if group=='cv':
   assert c['validation_rows'] is None and done['best_epoch']==30
   split='outer_validation'
  else:
   assert done['best_epoch']==int(h.loc[h.validation_accuracy.idxmax(),'epoch']);split='validation'
  state=load(folder/'best_head.pt');assert all(torch.isfinite(x).all() for x in state.values())
  make_model(c['spec'],v).load_state_dict(state,strict=True)
  m,p=check_predictions(folder,split,v)
  assert not set(c['train_rows'])&set(p.row_id)
  assert not set(train.img_name)&set(p.img_name)
  if group!='cv':assert p.row_id.tolist()==c['validation_rows']
  fits+=1;seconds+=done['training_seconds']

for ds in ['slake','rad']:
 r=pd.read_csv(out/f'{ds}_cv_results.csv');assert len(r)==90 and not r.duplicated(['fold','seed','method']).any()
 f=pd.read_csv(out/f'{ds}_cv_folds.csv',keep_default_na=False)
 assert len(f)==len(frames[ds+'_train']) and set(f.row_id)==set(frames[ds+'_train'].row_id)
 assert f.groupby('img_name').fold.nunique().eq(1).all() and set(f.fold)==set(range(5))
 for _,row in r.iterrows():
  folder=out/'cv'/ds/f'fold{row.fold}'/f'seed{row.seed}'/row.method
  p=pd.read_csv(folder/'outer_validation_predictions.csv',keep_default_na=False)
  assert set(p.row_id)==set(f.loc[f.fold==row.fold,'row_id'])
  m=read(folder/'outer_validation_metrics.json')
  for k in ['n','correct','accuracy','macro_f1','answer_coverage']:assert np.isclose(row[k],m[k])
 counts=r.groupby(['fold','method']).correct.sum().unstack();reported=read(out/f'{ds}_cv_wilcoxon.json')
 for method,saved in reported.items():
  recomputed=signed_rank_exact((counts['token_lambda0.1']-counts[method]).astype(int).tolist())
  for k,value in recomputed.items():assert saved[k]==value,(ds,method,k)
 # Weight folds by questions within each seed, then summarise seeds.
 perseed=r.groupby(['method','seed'])[['correct','n']].sum();perseed['accuracy']=perseed.correct/perseed.n
 summary=perseed.groupby('method').accuracy.agg(['mean','std'])*100
 summary.to_csv(base/f'{ds}_verified_cv_summary.csv');summaries[ds+'_cv']=summary.reset_index().to_dict(orient='records')
 print(ds+' pooled out-of-fold accuracy by seed, %\n'+summary.to_string())
for group,file,columns,expected in [('grid','grid_results.csv',['grid','lambda'],24),('domain','domain_validation_results.csv',['encoder_variant','lambda'],12)]:
 r=pd.read_csv(out/file);assert len(r)==expected
 for _,row in r.iterrows():
  folder=(out/'grid'/f'seed{int(row.seed)}'/f'grid{int(row.grid)}_lambda{row["lambda"]:g}' if group=='grid' else out/'domain'/row.encoder_variant/f'seed{int(row.seed)}'/f'lambda{row["lambda"]:g}')
  m=read(folder/'validation_metrics.json')
  for k in ['n','correct','accuracy','macro_f1']:assert np.isclose(row[k],m[k])
 summary=r.groupby(columns).accuracy.agg(['mean','std'])*100;summaries[group]=summary.reset_index().to_dict(orient='records');print(group+'\n'+summary.to_string())
# Frozen notebook09 follow-up: predictions and saved attention.
for folder in (out/'token09_evaluation').glob('seed*/*'):
 v=read(folder/'vocab.json')
 for split in ['validation','test']:check_predictions(folder,split,v)
 loc=pd.read_csv(folder/'localisation_correctness.csv');assert len(loc)==11
# Partial online runs: model tensors, chosen-epoch predictions, and resume payload.
online=[]
for folder in sorted((out/'online').glob('seed*/layers*')):
 h=pd.read_csv(folder/'history.csv');best=int(h.loc[h.accuracy.idxmax(),'epoch'])
 p=pd.read_csv(folder/'validation_predictions.csv',keep_default_na=False)
 assert len(p)==1053 and p.row_id.tolist()==frames['slake_validation'].row_id.tolist()
 acc=float(p.prediction.eq(p.answer_normalized).mean());assert np.isclose(acc,h.accuracy.max())
 state=load(folder/'best_online.pt');assert all(torch.isfinite(t).all() for group in state.values() for t in group.values())
 record={'folder':str(folder.relative_to(out)),'epochs':len(h),'best_epoch':best,'validation_accuracy':acc,'complete':(folder/'complete.json').exists()}
 if record['complete']:
  done=read(folder/'complete.json');assert len(h)==30 and done['best_epoch']==best and np.isclose(done['validation_accuracy'],acc)
 else:
  resume=torch.load(folder/'resume_online.pt',map_location='cpu',pickle_module=restricted_pickle,weights_only=False);assert resume['epoch']==len(h)==6 and len(resume['history'])==6
  assert resume['best_epoch']==best and resume['optimizer']['state'] and resume['generator_state'].numel()>0
  assert resume['cpu_rng'].numel()>0 and len(resume['cuda_rng'])>0
  assert all(torch.isfinite(t).all() for group in ['head','encoder_updates'] for t in resume[group].values())
  record['resume_epoch']=resume['epoch']+1;record['elapsed_seconds']=resume['elapsed_seconds']
 online.append(record)
print('ONLINE',online)
report={'completed_frozen_fits_verified':fits,'prediction_tables_verified':metrics_checked,'frozen_training_seconds':seconds,'summaries':summaries,'online':online,'queue_status':read(out/'queue_status.json'),'scope':'Artifact verification; no full encoder inference or GPU resume rerun locally.'}
(base/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS',fits,'completed frozen fits;',metrics_checked,'prediction tables')
