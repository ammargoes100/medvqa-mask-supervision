"""Post-hoc diagnostics; temperature is fitted on validation ONLY."""
import json,math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix


def ece(prob,correct,bins=10):
    edges=np.linspace(0,1,bins+1);rows=[];value=0
    for i in range(bins):
        keep=(prob>=edges[i])&(prob<edges[i+1] if i<bins-1 else prob<=edges[i+1])
        n=int(keep.sum());conf=float(prob[keep].mean()) if n else None;acc=float(correct[keep].mean()) if n else None
        if n:value+=n/len(prob)*abs(conf-acc)
        rows.append({'low':edges[i],'high':edges[i+1],'n':n,'confidence':conf,'accuracy':acc})
    return value,rows


def calibration(folder,v,validation_frame,test_frame,temperature=None):
    folder=Path(folder);val=torch.load(folder/'validation_log_probs.pt',map_location='cpu',weights_only=True)
    test=torch.load(folder/'test_log_probs.pt',map_location='cpu',weights_only=True)
    lookup={x:i for i,x in enumerate(v['answers'])};labels=torch.tensor([lookup.get(x,-1) for x in validation_frame.answer_normalized]);known=labels>=0
    if temperature is None:
        if not known.any():raise ValueError('No validation labels in training vocabulary')
        # Fixed validation-only scalar search; no test fitting or optimising bin count.
        grid=torch.linspace(.5,5,91)
        losses=[F.cross_entropy(val[known]/t,labels[known]).item() for t in grid]
        temperature=float(grid[int(np.argmin(losses))])
    true=test_frame.answer_normalized.to_numpy();pred=np.array([v['answers'][i] for i in test.argmax(-1).tolist()]);correct=pred==true
    reports={};fig,ax=plt.subplots(figsize=(5,4));ax.plot([0,1],[0,1],'k--')
    for name,t in [('raw',1.),('validation_temperature',temperature)]:
        confidence=(test/t).softmax(-1).max(-1).values.numpy();value,rows=ece(confidence,correct)
        reports[name]={'ece':value,'temperature':t,'bins':rows};pd.DataFrame(rows).to_csv(folder/f'calibration_{name}.csv',index=False)
        keep=[r for r in rows if r['n']];ax.plot([r['confidence'] for r in keep],[r['accuracy'] for r in keep],'o-',label=name)
    ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(folder/'calibration.png',dpi=150);plt.close(fig)
    (folder/'calibration.json').write_text(json.dumps({'validation_known_n':int(known.sum()),'results':reports},indent=2));return temperature


def confusion(folder):
    folder=Path(folder);frame=pd.read_csv(folder/'test_predictions.csv',keep_default_na=False);part=frame[frame.answer_type.eq('CLOSED')]
    labels=sorted(set(part.answer_normalized)|set(part.prediction));mat=confusion_matrix(part.answer_normalized,part.prediction,labels=labels)
    pd.DataFrame(mat,index=labels,columns=labels).to_csv(folder/'closed_confusion.csv')
    # Full counts saved; visualise only leading true classes if label space is large.
    shown=part.answer_normalized.value_counts().head(12).index.tolist();ix=[labels.index(x) for x in shown]
    if not shown:return
    fig,ax=plt.subplots(figsize=(7,6));ax.imshow(mat[np.ix_(ix,ix)],cmap='Blues');ax.set_xticks(range(len(shown)),shown,rotation=90);ax.set_yticks(range(len(shown)),shown);ax.set(xlabel='Prediction',ylabel='True answer',title='Closed-answer confusion (leading true classes)');fig.tight_layout();fig.savefig(folder/'closed_confusion.png',dpi=150);plt.close(fig)


def paired_cluster(base,other,folder):
    assert base.row_id.tolist()==other.row_id.tolist()
    difference=other.correct.astype(int).to_numpy()-base.correct.astype(int).to_numpy()
    grouped=pd.DataFrame({'image':base.img_name,'d':difference}).groupby('image').d.agg(['sum','count']);d=grouped['sum'].to_numpy();sizes=grouped['count'].to_numpy();rng=np.random.default_rng(1042)
    boot=[]
    for _ in range(5000):
        ix=rng.integers(0,len(d),len(d));boot.append(d[ix].sum()/sizes[ix].sum())
    observed=d.sum()/sizes.sum();extreme=sum(abs((d*rng.choice([-1,1],len(d))).sum()/sizes.sum())>=abs(observed)-1e-12 for _ in range(10000))
    b=int(((base.correct==True)&(other.correct==False)).sum());c=int(((base.correct==False)&(other.correct==True)).sum());n=b+c
    # Exact McNemar conditional binomial; QA independence is not satisfied for shared images.
    from scipy.stats import binomtest
    mcnemar=float(binomtest(min(b,c),n,p=.5).pvalue) if n else 1.
    result={'difference':float(observed),'image_cluster_ci95':np.quantile(boot,[.025,.975]).tolist(),'image_cluster_randomisation_p':(extreme+1)/10001,
       'mcnemar_exact_p_descriptive':mcnemar,'discordant':[b,c],'caution':'McNemar treats questions as independent; image-cluster analysis is primary. Multiple comparisons exploratory.'}
    Path(folder).mkdir(parents=True,exist_ok=True);(Path(folder)/'paired_statistics.json').write_text(json.dumps(result,indent=2));return result


def localisation(folder,frame,regions,image_paths=None):
    folder=Path(folder);maps=torch.load(folder/'test_attention.pt',map_location='cpu',weights_only=True);pred=pd.read_csv(folder/'test_predictions.csv',keep_default_na=False);rows=[]
    for i,r in frame.reset_index(drop=True).iterrows():
        if r.row_id not in regions:continue
        region=regions[r.row_id].bool()
        if maps.shape[1]!=len(region):continue
        a=maps[i];chosen=torch.zeros_like(region);chosen[torch.argsort(a,descending=True,stable=True)[:40]]=True
        iou=float((chosen&region).sum()/(chosen|region).sum());rows.append({'row_id':r.row_id,'img_name':r.img_name,'iou':iou,'correct':pred.iloc[i].prediction==r.answer_normalized})
    out=pd.DataFrame(rows);out.to_csv(folder/'localisation_correctness.csv',index=False)
    result={'n':len(rows),'interpretation':'Small automatic mask subset; association is descriptive, not causal or independent across seeds.'}
    if len(rows)>2 and out.correct.nunique()>1 and out.iou.nunique()>1:
        correlation=spearmanr(out.iou,out.correct.astype(int));result.update(spearman_rho=float(correlation.statistic),nominal_p=float(correlation.pvalue))
    else:result.update(spearman_rho=None,nominal_p=None)
    (folder/'localisation_correctness.json').write_text(json.dumps(result,indent=2))
    if image_paths and len(out):
        from PIL import Image
        for correctness in [True,False]:
            candidates=out[out.correct.eq(correctness)].head(2)
            for _,example in candidates.iterrows():
                i=frame.reset_index(drop=True).index[frame.row_id.eq(example.row_id)].tolist()[0]
                with Image.open(image_paths[example.img_name]) as im:image=im.convert('RGB').resize((224,224))
                fig,axes=plt.subplots(1,3,figsize=(10,3))
                axes[0].imshow(image);axes[1].imshow(image);axes[1].imshow(regions[example.row_id].reshape(14,14),extent=(-.5,223.5,223.5,-.5),alpha=.5)
                axes[2].imshow(image);axes[2].imshow(maps[i].reshape(14,14),extent=(-.5,223.5,223.5,-.5),alpha=.5,cmap='magma')
                for ax in axes:ax.axis('off')
                axes[0].set_title('Image');axes[1].set_title('Automatic target');axes[2].set_title('Attention')
                fig.suptitle(str(frame.iloc[i].question)+' | prediction: '+str(pred.iloc[i].prediction));fig.tight_layout()
                fig.savefig(folder/f'example_correct{int(correctness)}_row{i}.png',dpi=150);plt.close(fig)
    return result
