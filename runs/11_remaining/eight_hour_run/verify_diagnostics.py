from pathlib import Path
import sys,json,tempfile,shutil,io,zipfile
import numpy as np,pandas as pd,torch
root=Path.cwd();base=root/'runs/11_remaining/eight_hour_run';out=base/'outputs/runs'
sys.path[:0]=[str(root/'src/medvqa/extended'),str(root/'src/medvqa')]
from diagnostics import calibration,paired_cluster
read=lambda p:json.loads(p.read_text());load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
val=pd.read_csv(out/'slake_validation_annotations.csv',keep_default_na=False);test=pd.read_csv(out/'slake_test_annotations.csv',keep_default_na=False)
count=0
with tempfile.TemporaryDirectory() as tmp:
 dest=Path(tmp)
 for folder in list((out/'token09_evaluation').glob('seed*/*'))+list((out/'benchmarks/slake').glob('seed*/*/selection')):
  for f in ['validation_log_probs.pt','test_log_probs.pt']:shutil.copy2(folder/f,dest/f)
  calibration(dest,read(folder/'vocab.json'),val,test)
  expected=read(folder/'calibration.json');actual=read(dest/'calibration.json')
  assert expected['validation_known_n']==actual['validation_known_n']
  for key in ['raw','validation_temperature']:
   for field in ['ece','temperature']:assert np.isclose(expected['results'][key][field],actual['results'][key][field],atol=1e-6),(folder,key,field)
   for a,b in zip(expected['results'][key]['bins'],actual['results'][key]['bins']):
    assert a['n']==b['n']
    for field in ['confidence','accuracy']:
     if a[field] is not None:assert np.isclose(a[field],b[field],atol=1e-6)
  count+=1
 paired=0
 for seed in [42,43,44]:
  for routing in [0,1]:
   parent=out/'transfer'/f'seed{seed}'
   comparisons=[('source_lambda0','source_lambda0.1',f'routing{routing}_paired')]+[('target_only',s,f'routing{routing}_target_vs_{s}') for s in ['source_lambda0','source_lambda0.1']]
   for left,right,saved in comparisons:
    a=pd.read_csv(parent/f'routing{routing}_{left}/final/test_predictions.csv',keep_default_na=False)
    b=pd.read_csv(parent/f'routing{routing}_{right}/final/test_predictions.csv',keep_default_na=False)
    actual=paired_cluster(a,b,dest);expected=read(parent/saved/'paired_statistics.json')
    for key in ['difference','image_cluster_ci95','image_cluster_randomisation_p','mcnemar_exact_p_descriptive']:
     assert np.allclose(actual[key],expected[key],atol=1e-10),(saved,key,actual[key],expected[key])
    assert actual['discordant']==expected['discordant']
    paired+=1
with zipfile.ZipFile(root/'artifacts/notebook_11/notebook_11_assets.zip') as z:targets=torch.load(io.BytesIO(z.read('assets/slake_test_targets.pt')),weights_only=True,map_location='cpu')
ious=0
for folder in (out/'token09_evaluation').glob('seed*/*'):
 maps=load(folder/'test_attention.pt');loc=pd.read_csv(folder/'localisation_correctness.csv')
 for i,row in test.iterrows():
  if not targets['test_eligible'][i]:continue
  region=targets['test_regions'][i].bool();chosen=torch.zeros_like(region);chosen[torch.argsort(maps[i],descending=True,stable=True)[:40]]=True
  measured=float((chosen&region).sum()/(chosen|region).sum())
  assert np.isclose(loc.loc[loc.row_id==row.row_id,'iou'].item(),measured,atol=1e-8)
  ious+=1
p=base/'verification.json';v=read(p);v['diagnostics_recomputed']={'calibrations':count,'paired_cluster_comparisons':paired,'localisation_ious':ious};p.write_text(json.dumps(v,indent=2)+'\n')
print('PASS diagnostics:',count,'calibrations,',paired,'paired statistics,',ious,'IoUs.')
