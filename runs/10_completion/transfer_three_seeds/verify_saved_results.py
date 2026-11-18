from pathlib import Path
import json,sys,hashlib,zipfile
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score
ROOT=Path.cwd();base=ROOT/'runs/10_completion/transfer_three_seeds';out=base/'outputs/runs'
sys.path.insert(0,str(ROOT/'src/medvqa'));from token_routing import TokenRoutingVQA
read=lambda p:json.loads(p.read_text())
load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
train=pd.read_csv(out/'rad_train_annotations.csv',keep_default_na=False);test=pd.read_csv(out/'rad_test_annotations.csv',keep_default_na=False)
split=pd.read_csv(out/'rad_selection_split.csv',keep_default_na=False)
inner=split[split.role=='inner_train'];hold=split[split.role=='inner_validation']
assert not set(inner.img_name)&set(hold.img_name)
assert set(inner.row_id)|set(hold.row_id)==set(train.row_id)
assert not set(train.row_id)&set(test.row_id)
assert len(train)==3064 and len(test)==451
results=pd.read_csv(out/'transfer_results.csv');returned=pd.read_csv(out/'transfer_returned_table.csv');pd.testing.assert_frame_equal(results,returned)
assert len(results)==18 and not results.duplicated(['seed','routing','source']).any()
checks=[];seconds=0
for seed in [42,43,44]:
 for routing in [False,True]:
  for source in ['target_only','source_lambda0','source_lambda0.1']:
   folder=out/'transfer'/f'seed{seed}'/f'routing{int(routing)}_{source}'
   selected=read(folder/'selection/complete.json')
   for phase,frame,training,which in [('selection',hold,inner,'validation'),('final',test,train,'test')]:
    f=folder/phase;config=read(f/'config.json');complete=read(f/'complete.json');v=read(f/'vocab.json');history=pd.read_csv(f/'history.csv')
    assert complete['config_hash']==hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    assert set(config['train_rows'])==set(training.row_id)
    assert config['seed']==seed and config['spec']['routing']==routing and config['spec']['source_label']==source
    assert config['validation_rows']==(hold.row_id.tolist() if phase=='selection' else None)
    assert len(history)==config['epochs'] and history.epoch.tolist()==list(range(1,config['epochs']+1))
    assert np.isfinite(history.train_loss).all() and history.eligible_seen.eq(0).all()
    if phase=='selection':assert complete['best_epoch']==int(history.loc[history.validation_accuracy.idxmax(),'epoch']) and config['epochs']==30
    else:assert config['epochs']==selected['best_epoch']==complete['best_epoch']
    assert v['answers']==sorted(training.answer_normalized.unique())
    for kind,key in [('CLOSED','closed_support'),('OPEN','open_support')]:assert v[key]==[bool(((training.answer_type==kind)&(training.answer_normalized==a)).any()) for a in v['answers']]
    state=load(f/'best_head.pt');assert all(torch.isfinite(t).all() for t in state.values())
    model=TokenRoutingVQA(answer_count=len(v['answers']),category_count=len(v['categories']),closed_support=v['closed_support'],open_support=v['open_support'],routing=routing)
    model.load_state_dict(state,strict=True)
    assert bool(complete['transferred_keys'])==(source!='target_only')
    assert not any(k in ['closed_support','open_support'] or k.startswith('category_head.') or any(k.startswith(h+'.3.') for h in ['answer_head','closed_head','open_head']) for k in complete['transferred_keys'])
    pred=pd.read_csv(f/f'{which}_predictions.csv',keep_default_na=False);metrics=read(f/f'{which}_metrics.json')
    assert pred.row_id.tolist()==frame.row_id.tolist()
    assert pred.answer_normalized.tolist()==frame.answer_normalized.tolist()
    correct=pred.answer_normalized.eq(pred.prediction)
    measured={'n':len(pred),'correct':int(correct.sum()),'accuracy':float(correct.mean()),'macro_f1':float(f1_score(pred.answer_normalized,pred.prediction,average='macro')),'answer_coverage':float(pred.answer_normalized.isin(v['answers']).mean())}
    for kind in ['OPEN','CLOSED']:measured[kind.lower()+'_accuracy']=float(correct[pred.answer_type==kind].mean())
    for k,value in measured.items():assert np.isclose(metrics[k],value,atol=1e-10),(f,k)
    logs=load(f/f'{which}_log_probs.pt');maps=load(f/f'{which}_attention.pt')
    assert logs.shape==(len(frame),len(v['answers'])) and torch.isfinite(logs).all()
    assert torch.allclose(logs.exp().sum(-1),torch.ones(len(frame)),atol=1e-5)
    assert [v['answers'][i] for i in logs.argmax(-1).tolist()]==pred.prediction.tolist()
    assert np.allclose(logs.exp().max(-1).values.numpy(),pred.confidence.astype(float).to_numpy(),atol=1e-6)
    assert maps.shape==(len(frame),196) and torch.isfinite(maps).all() and (maps>=0).all()
    assert torch.allclose(maps.sum(-1),torch.ones(len(frame)),atol=1e-5)
    if phase=='final':
     row=results[(results.seed==seed)&(results.routing==routing)&(results.source==source)].iloc[0]
     for k,value in measured.items():assert np.isclose(row[k],value,atol=1e-10)
    seconds+=complete['training_seconds'];checks.append({'seed':seed,'routing':routing,'source':source,'phase':phase,'verified':True})
summary=results.groupby(['routing','source']).accuracy.agg(['mean','std'])*100
print(summary.to_string());print('Training seconds',seconds)
summary.to_csv(base/'verified_transfer_summary.csv')
record={'verified_runs':checks,'selection_models':18,'final_models':18,'prediction_tables':36,'training_seconds':seconds,'stage_status':read(out/'stage_status.json'),'scope':'Verified saved predictions, tensors, checkpoint shapes, training records and split/config consistency. No encoder forward pass rerun locally.','summary':summary.reset_index().to_dict(orient='records')}
(base/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
print('PASS: all 36 fits, prediction tables, probability/attention tensors and strict model state loading.')
