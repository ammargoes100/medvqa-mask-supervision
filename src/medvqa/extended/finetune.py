"""Online CLIP last-layer tuning; deliberately bypasses frozen feature caches."""
import json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel,CLIPProcessor
from engine import seed_all,vocab,make_model,score
from data import CLIP_ID,CLIP_REV


def run_online(train,val,paths,spec,seed,layers,folder,device,targets,epochs=30):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    assert layers in [2,4] and spec['method']=='token'
    config={'seed':seed,'layers':layers,'spec':spec,'epochs':epochs,'encoder_lr':1e-5,'head_lr':.001,'microbatch':4,'effective_batch':32,'clip_revision':CLIP_REV}
    if (folder/'complete.json').exists():
        saved=json.loads((folder/'complete.json').read_text());assert saved['config']==config;return saved
    seed_all(seed);v=vocab(train);model=make_model(spec,v).to(device)
    clip=CLIPModel.from_pretrained(CLIP_ID,revision=CLIP_REV).to(device).requires_grad_(False)
    for block in list(clip.vision_model.encoder.layers)[-layers:]+list(clip.text_model.encoder.layers)[-layers:]:block.requires_grad_(True)
    processor=CLIPProcessor.from_pretrained(CLIP_ID,revision=CLIP_REV,use_fast=False)
    optimizer=torch.optim.AdamW([{'params':[x for x in model.parameters() if x.requires_grad],'lr':.001},
        {'params':[x for x in clip.parameters() if x.requires_grad],'lr':1e-5}],weight_decay=.01)
    amap={a:i for i,a in enumerate(v['answers'])};cmap={a:i for i,a in enumerate(v['categories'])}
    def encode(rows):
        ims=[]
        for name in rows.img_name:
            with Image.open(paths[name]) as im:ims.append(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
        px=processor(images=ims,do_resize=False,do_center_crop=False,return_tensors='pt')['pixel_values'].to(device)
        inp=processor.tokenizer(rows.question.tolist(),padding='max_length',truncation=True,max_length=77,return_tensors='pt').to(device)
        p=clip.vision_model(pixel_values=px).last_hidden_state[:,1:];t=clip.text_model(**inp).last_hidden_state
        return model(p,t,inp.attention_mask.bool())
    @torch.inference_mode()
    def evaluate():
        model.eval();clip.eval();pred=[]
        for start in range(0,len(val),8):
            logp,*_=encode(val.iloc[start:start+8]);pred.extend(v['answers'][i] for i in logp.argmax(-1).cpu().tolist())
        return score(val,pred),pred
    generator=torch.Generator().manual_seed(seed);best=-1;history=[];started=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();clip.train();order=torch.randperm(len(train),generator=generator).tolist();total=0
        for start in range(0,len(order),32):
            ids=order[start:start+32];eligible_total=sum(train.iloc[i].row_id in targets for i in ids);optimizer.zero_grad(set_to_none=True)
            for micro in range(0,len(ids),4):
                rows=train.iloc[ids[micro:micro+4]];logp,a,loga,typ,cat=encode(rows)
                labels=torch.tensor([amap[x] for x in rows.answer_normalized],device=device)
                types=torch.tensor([0 if x=='CLOSED' else 1 for x in rows.answer_type],device=device)
                categories=torch.tensor([cmap[x] for x in rows.content_type],device=device)
                loss=(F.nll_loss(logp,labels)+.3*F.cross_entropy(typ,types)+.3*F.cross_entropy(cat,categories))*len(rows)/len(ids)
                chosen=[i for i,r in enumerate(rows.row_id) if r in targets]
                if chosen and spec.get('lambda',0):
                    target=torch.stack([targets[rows.iloc[i].row_id] for i in chosen]).to(device)
                    loss=loss+spec['lambda']*F.kl_div(loga[chosen],target,reduction='sum')/eligible_total
                assert torch.isfinite(loss);loss.backward();total+=float(loss)*len(ids)
            torch.nn.utils.clip_grad_norm_([p for p in list(model.parameters())+list(clip.parameters()) if p.requires_grad],1);optimizer.step()
        result,pred=evaluate();history.append({'epoch':epoch,'train_loss':total/len(train),**result})
        if result['accuracy']>best:
            best=result['accuracy'];best_epoch=epoch
            torch.save({'head':{k:x.detach().cpu().clone() for k,x in model.state_dict().items()},
                        'encoder_updates':{k:x.detach().cpu().clone() for k,x in clip.named_parameters() if x.requires_grad}},folder/'best_online.pt')
            frame=val.copy();frame['prediction']=pred;frame.to_csv(folder/'validation_predictions.csv',index=False)
        import pandas as pd
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        print('ONLINE',layers,'layers',seed,epoch,round(result['accuracy'],4),flush=True)
    result={'config':config,'best_epoch':best_epoch,'validation_accuracy':best,'training_seconds':time.perf_counter()-started,
        'encoder_trainable_parameters':sum(x.numel() for x in clip.parameters() if x.requires_grad)}
    (folder/'vocab.json').write_text(json.dumps(v,indent=2));(folder/'complete.json').write_text(json.dumps(result,indent=2))
    del model,clip,optimizer
    if device.type=='cuda':torch.cuda.empty_cache()
    return result
