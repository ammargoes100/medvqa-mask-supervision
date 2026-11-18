from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score
ROOT=Path.cwd();base=ROOT/'runs/10_completion/benchmarks_three_seeds';out=base/'outputs/runs'
sys.path[:0]=[str(ROOT/'src/medvqa/extended'),str(ROOT/'src/medvqa')]
from engine import GlobalHead,grouped_holdout
read=lambda p:json.loads(p.read_text())
load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
results=pd.read_csv(out/'benchmark_results.csv');pd.testing.assert_frame_equal(results,pd.read_csv(out/'benchmarks_returned_table.csv'))
expected={(d,s,m) for d in ['slake','rad'] for s in [42,43,44] for m in ['bert','clip_question','image_only','concat']}
assert len(results)==24 and set(results[['dataset','seed','method']].itertuples(index=False,name=None))==expected
fits=0;tables=0;seconds=0;records=[]
for ds in ['slake','rad']:
 train=pd.read_csv(out/f'{ds}_train_annotations.csv',keep_default_na=False);test=pd.read_csv(out/f'{ds}_test_annotations.csv',keep_default_na=False)
 if ds=='slake':inner=train;hold=pd.read_csv(out/'slake_validation_annotations.csv',keep_default_na=False)
 else:inner,hold=grouped_holdout(train)
 assert not set(inner.img_name)&set(hold.img_name)
 for seed in [42,43,44]:
  for method in ['bert','clip_question','image_only','concat']:
   folder=out/'benchmarks'/ds/f'seed{seed}'/method
   selection=read(folder/'selection/complete.json')
   for phase,training in [('selection',inner)]+([('final',train)] if ds=='rad' else []):
    f=folder/phase;c=read(f/'config.json');done=read(f/'complete.json');v=read(f/'vocab.json');h=pd.read_csv(f/'history.csv')
    assert done['config_hash']==hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
    assert c['seed']==seed and c['spec']=={'method':method}
    assert c['train_rows']==training.row_id.tolist()
    assert c['validation_rows']==(hold.row_id.tolist() if phase=='selection' else None)
    assert v['answers']==sorted(training.answer_normalized.unique())
    assert len(h)==c['epochs'] and h.epoch.tolist()==list(range(1,c['epochs']+1))
    assert np.isfinite(h.train_loss).all() and h.eligible_seen.eq(0).all()
    if phase=='selection':assert c['epochs']==30 and done['best_epoch']==int(h.loc[h.validation_accuracy.idxmax(),'epoch'])
    else:assert c['epochs']==selection['best_epoch']==done['best_epoch']
    assert done['transferred_keys']==[]
    state=load(f/'best_head.pt');assert all(torch.isfinite(t).all() for t in state.values())
    GlobalHead(method,len(v['answers'])).load_state_dict(state,strict=True)
    seconds+=done['training_seconds'];fits+=1
   for phase,split,frame in [('selection','validation',hold),('selection' if ds=='slake' else 'final','test',test)]:
    f=folder/phase;v=read(f/'vocab.json');pred=pd.read_csv(f/f'{split}_predictions.csv',keep_default_na=False);metric=read(f/f'{split}_metrics.json')
    assert pred.row_id.tolist()==frame.row_id.tolist() and pred.answer_normalized.tolist()==frame.answer_normalized.tolist()
    correct=pred.answer_normalized.eq(pred.prediction)
    assert pred.correct.tolist()==correct.tolist()
    actual={'n':len(pred),'correct':int(correct.sum()),'accuracy':float(correct.mean()),'macro_f1':float(f1_score(pred.answer_normalized,pred.prediction,average='macro')),'answer_coverage':float(pred.answer_normalized.isin(v['answers']).mean())}
    for kind in ['OPEN','CLOSED']:actual[kind.lower()+'_accuracy']=float(correct[pred.answer_type==kind].mean())
    for k,value in actual.items():assert np.isclose(metric[k],value,atol=1e-10),(f,k)
    logs=load(f/f'{split}_log_probs.pt');assert logs.shape==(len(frame),len(v['answers'])) and torch.isfinite(logs).all()
    assert torch.allclose(logs.exp().sum(-1),torch.ones(len(frame)),atol=1e-5)
    assert [v['answers'][i] for i in logs.argmax(-1).tolist()]==pred.prediction.tolist()
    assert np.allclose(logs.exp().max(-1).values.numpy(),pred.confidence.astype(float).to_numpy(),atol=1e-6)
    if split=='test':
     row=results[(results.dataset==ds)&(results.seed==seed)&(results.method==method)].iloc[0]
     for k,value in actual.items():assert np.isclose(row[k],value,atol=1e-10)
    tables+=1
   records.append({'dataset':ds,'seed':seed,'method':method,'passed':True})
summary=results.groupby(['dataset','method']).accuracy.agg(['mean','std'])*100
saved=pd.read_csv(out/'benchmark_summary.csv',index_col=[0,1]);assert np.allclose(saved.to_numpy(),summary.to_numpy())
summary.to_csv(base/'verified_benchmark_summary.csv')
(base/'verification.json').write_text(json.dumps({'fits_verified':fits,'prediction_tables_verified':tables,'training_seconds':seconds,'comparisons':records,'summary':summary.reset_index().to_dict(orient='records'),'scope':'Saved-artifact consistency verification; no encoder forward pass rerun locally.'},indent=2)+'\n')
print(summary.to_string());print('PASS fits',fits,'tables',tables,'training seconds',seconds)
