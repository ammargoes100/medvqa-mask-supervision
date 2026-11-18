"""Train-only vocabularies, image-grouped evaluation, and transferable token heads."""
import copy, json, random, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from token_routing import TokenRoutingVQA


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def vocab(frame):
    answers=sorted(frame.answer_normalized.unique());cats=sorted(frame.content_type.unique())
    supports=[[bool(((frame.answer_type==kind)&(frame.answer_normalized==a)).any()) for a in answers] for kind in ['CLOSED','OPEN']]
    return {'answers':answers,'categories':cats,'closed_support':supports[0],'open_support':supports[1]}


def grouped_folds(frame,seed=420,folds=5):
    # Stratification is approximate; image grouping is mandatory.
    splitter=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed)
    result=[]
    for tr,va in splitter.split(frame,frame.answer_type,frame.img_name):
        assert not set(frame.iloc[tr].img_name)&set(frame.iloc[va].img_name)
        result.append((tr,va))
    assert sorted(np.concatenate([v for _,v in result]).tolist())==list(range(len(frame)))
    return result


def grouped_holdout(frame,seed=420):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(frame,groups=frame.img_name))
    assert not set(frame.iloc[a].img_name)&set(frame.iloc[b].img_name)
    return frame.iloc[a].copy(),frame.iloc[b].copy()


class GlobalHead(nn.Module):
    def __init__(self,method,answer_count):
        super().__init__();self.method=method
        dim={'image_only':512,'clip_question':512,'concat':1024,'bert':768}[method]
        self.layers=nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,answer_count))
    def forward(self,b):
        x=b['global_image'] if self.method=='image_only' else b['global_question'] if self.method=='clip_question' else b['bert'] if self.method=='bert' else torch.cat([b['global_image'],b['global_question']],-1)
        return F.log_softmax(self.layers(x),-1),None,None,None,None


def make_model(spec,v):
    if spec['method']=='token':
        return TokenRoutingVQA(answer_count=len(v['answers']),category_count=len(v['categories']),
            closed_support=v['closed_support'],open_support=v['open_support'],routing=spec.get('routing',True))
    return GlobalHead(spec['method'],len(v['answers']))


def transfer_shared(model,source):
    """Keep task-compatible representation layers; reset ALL answer outputs/categories.
    Source supports never overwrite target supports. Random and both transferred
    arms start from the same target initialisation before compatible weights load.
    """
    state=model.state_dict();loaded=[]
    for k,value in source.items():
        if k in ('closed_support','open_support') or k.startswith('category_head.') or any(k.startswith(h+'.3.') for h in ['answer_head','closed_head','open_head']):continue
        if k in state and state[k].shape==value.shape:state[k]=value.clone();loaded.append(k)
    model.load_state_dict(state,strict=True)
    if not loaded:raise ValueError('No transferable representation parameters')
    return loaded


def batcher(frame,features,v):
    amap={a:i for i,a in enumerate(v['answers'])};cmap={a:i for i,a in enumerate(v['categories'])}
    def collate(indices):
        rows=frame.iloc[list(indices)];ii=[features['image_index'][s] for s in rows.img_name];qi=[features['question_index'][s] for s in rows.question]
        b={'patches':features['patches'][ii].float(),'tokens':features['tokens'][qi].float(),'valid':features['valid'][qi],
           'global_image':features['global_image'][ii].float(),'global_question':features['global_question'][qi].float(),
           'labels':torch.tensor([amap.get(a,-1) for a in rows.answer_normalized]),'categories':torch.tensor([cmap.get(a,-1) for a in rows.content_type]),
           'types':torch.tensor([0 if a=='CLOSED' else 1 for a in rows.answer_type]),'row_ids':rows.row_id.tolist()}
        if 'bert' in features:b['bert']=features['bert'][qi].float()
        return b
    return collate


def forward(model,b,spec):
    if spec['method']!='token':return model(b)
    p=b['patches']
    if spec.get('grid',14)==7 and p.shape[1]==196:
        p=F.avg_pool2d(p.reshape(len(p),14,14,768).permute(0,3,1,2),2).flatten(2).transpose(1,2)
    return model(p,b['tokens'],b['valid'])


def score(frame,pred):
    from collections import Counter
    truth=frame.answer_normalized.tolist();tc=Counter(truth);pc=Counter(pred);tp=Counter(a for a,b in zip(truth,pred) if a==b);labels=tc.keys()|pc.keys()
    correct=np.array(truth)==np.array(pred)
    out={'n':len(frame),'correct':int(correct.sum()),'accuracy':float(correct.mean()),'macro_f1':float(np.mean([2*tp[a]/(tc[a]+pc[a]) for a in labels]))}
    for kind in ['OPEN','CLOSED']:
        keep=frame.answer_type.eq(kind).to_numpy();out[kind.lower()+'_accuracy']=float(correct[keep].mean()) if keep.any() else None
    return out


@torch.inference_mode()
def predict(model,frame,features,v,spec,device):
    model.eval();logs=[];maps=[]
    loader=DataLoader(range(len(frame)),batch_size=32,collate_fn=batcher(frame,features,v),shuffle=False)
    for b in loader:
        b={k:(x.to(device) if torch.is_tensor(x) else x) for k,x in b.items()}
        logp,a,_,_,_=forward(model,b,spec)
        assert torch.isfinite(logp).all();logs.append(logp.cpu())
        if a is not None:maps.append(a.cpu())
    logs=torch.cat(logs);pred=[v['answers'][i] for i in logs.argmax(-1).tolist()]
    return score(frame,pred),pred,logs,(torch.cat(maps) if maps else None)


def fit(train,validation,features,spec,seed,folder,device,targets=None,source=None,epochs=30):
    """Select on explicit inner validation, or train fixed epochs for outer CV/full refit."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    config={'spec':spec,'seed':seed,'epochs':epochs,'train_rows':train.row_id.tolist(),
            'validation_rows':validation.row_id.tolist() if validation is not None else None}
    if source is not None:
        source_hash=hashlib.sha256()
        for k,x in sorted(source.items()):
            source_hash.update(k.encode());source_hash.update(str(tuple(x.shape)).encode());source_hash.update(x.detach().cpu().contiguous().numpy().tobytes())
        config['source_state_sha256']=source_hash.hexdigest()
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if (folder/'complete.json').exists():
        saved=json.loads((folder/'complete.json').read_text());assert saved['config_hash']==config_hash,'Run configuration changed; use a new output directory'
        v=json.loads((folder/'vocab.json').read_text());model=make_model(spec,v).to(device)
        model.load_state_dict(torch.load(folder/'best_head.pt',weights_only=True,map_location=device));return model,v,saved
    v=vocab(train);seed_all(seed);model=make_model(spec,v).to(device)
    loaded=transfer_shared(model,source) if source is not None else []
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,weight_decay=.01)
    loader=DataLoader(range(len(train)),batch_size=32,shuffle=True,collate_fn=batcher(train,features,v),generator=torch.Generator().manual_seed(seed))
    history=[];best=-1;best_epoch=epochs;started=time.perf_counter()
    expected=sum(r in targets for r in train.row_id) if targets else 0
    for epoch in range(1,epochs+1):
        model.train();total=0;seen=0
        for b in loader:
            ids=b['row_ids'];b={k:(x.to(device) if torch.is_tensor(x) else x) for k,x in b.items()}
            optimizer.zero_grad(set_to_none=True);logp,a,loga,typ,cat=forward(model,b,spec)
            loss=F.nll_loss(logp,b['labels'])
            if typ is not None:loss=loss+.3*F.cross_entropy(typ,b['types'])+.3*F.cross_entropy(cat,b['categories'])
            if targets:
                eligible=[j for j,r in enumerate(ids) if r in targets];seen+=len(eligible)
                if eligible and spec.get('lambda',0) and loga is not None:
                    target=torch.stack([targets[ids[j]] for j in eligible]).to(device)
                    if spec.get('grid',14)==7:target=F.avg_pool2d(target.reshape(-1,1,14,14),2).flatten(1);target=target/target.sum(-1,keepdim=True)
                    loss=loss+spec['lambda']*F.kl_div(loga[eligible],target,reduction='batchmean')
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();total+=float(loss)*len(ids)
        assert seen==expected
        accuracy=predict(model,validation,features,v,spec,device)[0]['accuracy'] if validation is not None else None
        history.append({'epoch':epoch,'train_loss':total/len(train),'eligible_seen':seen,'validation_accuracy':accuracy})
        if validation is None or accuracy>best:
            if accuracy is not None:best=accuracy
            best_epoch=epoch;torch.save({k:x.detach().cpu().clone() for k,x in model.state_dict().items()},folder/'best_head.pt')
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        if epoch%10==0:print(folder.name,'seed',seed,'epoch',epoch,'val',accuracy,flush=True)
    model.load_state_dict(torch.load(folder/'best_head.pt',weights_only=True,map_location=device))
    saved={'config_hash':config_hash,'best_epoch':best_epoch,'training_seconds':time.perf_counter()-started,'transferred_keys':loaded,'train_answer_count':len(v['answers'])}
    (folder/'vocab.json').write_text(json.dumps(v,indent=2));(folder/'config.json').write_text(json.dumps(config,indent=2));(folder/'complete.json').write_text(json.dumps(saved,indent=2))
    return model,v,saved


def save_predictions(model,frame,features,v,spec,folder,device,split):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    metrics,pred,logs,maps=predict(model,frame,features,v,spec,device)
    metrics['answer_coverage']=float(frame.answer_normalized.isin(v['answers']).mean())
    output=frame.copy();output['prediction']=pred;output['correct']=output.prediction.eq(output.answer_normalized);output['confidence']=logs.exp().max(-1).values.tolist()
    output.to_csv(folder/f'{split}_predictions.csv',index=False)
    torch.save(logs,folder/f'{split}_log_probs.pt')
    if maps is not None:torch.save(maps,folder/f'{split}_attention.pt')
    (folder/f'{split}_metrics.json').write_text(json.dumps(metrics,indent=2))
    print('RECOVERY_METRIC '+json.dumps({'folder':str(folder),'split':split,'metrics':metrics}),flush=True)
    for key in ['answer_type','content_type']:
        output.groupby(key).correct.agg(['mean','count']).to_csv(folder/f'{split}_{key}.csv')
    return metrics
