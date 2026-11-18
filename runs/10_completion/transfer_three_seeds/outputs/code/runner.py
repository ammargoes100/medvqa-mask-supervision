"""Resumable experiment stages. Imported by notebook10 after asset hash checks."""
import json,zipfile,shutil,hashlib,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from engine import *
from data import load_data,extract_features
from diagnostics import calibration,confusion,paired_cluster,localisation
from robustness_stats import signed_rank_exact

class Suite:
    def __init__(self,root,assets,settings):
        self.root=Path(root);self.assets=Path(assets);self.settings=settings
        self.out=self.root/'runs';self.out.mkdir(parents=True,exist_ok=True);self.device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.frames={};self.paths={};self.features={};self.targets={};self.regions={}
        (self.out/'settings.json').write_text(json.dumps(settings,indent=2))
    def audit(self):
        self.frames,self.paths,manifest,audit=load_data(self.root/'data')
        (self.out/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2));(self.out/'dataset_audit.json').write_text(json.dumps(audit,indent=2))
        for k,f in self.frames.items():f.to_csv(self.out/(k+'_annotations.csv'),index=False)
        # Verified source training masks, indexed by exact pinned English row order.
        payload=torch.load(self.assets/'slake_alignment_targets.pt',weights_only=True,map_location='cpu')
        source=self.frames['slake_train'];allow=json.loads((self.assets/'pilot_alignment_allowlist.json').read_text())
        for entry in allow:
            i=entry['train_row'];r=source.iloc[i];assert r.img_name==entry['img_name'] and r.question==entry['question']
        self.targets={source.iloc[i].row_id:payload['train_targets'][i] for i in torch.where(payload['train_eligible'])[0].tolist()}
        assert len(self.targets)==71
        test_payload=torch.load(self.assets/'slake_test_targets.pt',weights_only=True,map_location='cpu')
        self.regions={self.frames['slake_test'].iloc[i].row_id:test_payload['test_regions'][i] for i in torch.where(test_payload['test_eligible'])[0].tolist()}
        print(json.dumps(audit,indent=2));return audit
    def encode(self):
        if not self.frames:self.audit()
        for dataset in ['slake','rad']:
            self.features[dataset]=extract_features(dataset,[f for k,f in self.frames.items() if k.startswith(dataset+'_')],self.paths[dataset],self.root/'cache'/(dataset+'_features.pt'),self.device,self.settings['bert_revision'])
        print('Frozen CLIP patch/token/global and BERT CLS caches ready.')
    def ensure(self):
        if not self.features:self.encode()
    def transfer(self):
        self.ensure();full=self.frames['rad_train'];test=self.frames['rad_test'];inner,hold=grouped_holdout(full)
        pd.concat([inner.assign(role='inner_train'),hold.assign(role='inner_validation')]).to_csv(self.out/'rad_selection_split.csv',index=False)
        rows=[]
        for seed in self.settings['seeds']:
            for routing in [False,True]:
                for source_label in ['target_only','source_lambda0','source_lambda0.1']:
                    name=f'routing{int(routing)}_{source_label}';spec={'method':'token','routing':routing,'lambda':0,'grid':14,'source_label':source_label}
                    source=None
                    if source_label!='target_only':
                        path=self.assets/'source09'/f'seed{seed}'/f'routing{int(routing)}_lambda{source_label.split("lambda")[1]}'/'best_head.pt'
                        source=torch.load(path,weights_only=True,map_location='cpu')
                    folder=self.out/'transfer'/f'seed{seed}'/name
                    model,v,selected=fit(inner,hold,self.features['rad'],spec,seed,folder/'selection',self.device,source=source,epochs=self.settings['epochs'])
                    save_predictions(model,hold,self.features['rad'],v,spec,folder/'selection',self.device,'validation');del model
                    # Target full-train refit uses selected epoch count; test never selects epochs.
                    model,v,done=fit(full,None,self.features['rad'],spec,seed,folder/'final',self.device,source=source,epochs=selected['best_epoch'])
                    metric=save_predictions(model,test,self.features['rad'],v,spec,folder/'final',self.device,'test')
                    rows.append({'seed':seed,'routing':routing,'source':source_label,'epochs':selected['best_epoch'],**metric});del model
                    pd.DataFrame(rows).to_csv(self.out/'transfer_results.csv',index=False)
                    self.release()
        return pd.DataFrame(rows)
    def benchmarks(self):
        self.ensure();records=[]
        for ds in ['slake','rad']:
            tr=self.frames[ds+'_train'];te=self.frames[ds+'_test'];inner,hold=(tr,self.frames['slake_validation']) if ds=='slake' else grouped_holdout(tr)
            for seed in self.settings['seeds']:
                for method in ['bert','clip_question','image_only','concat']:
                    spec={'method':method};folder=self.out/'benchmarks'/ds/f'seed{seed}'/method
                    model,v,selected=fit(inner,hold,self.features[ds],spec,seed,folder/'selection',self.device,epochs=self.settings['epochs'])
                    save_predictions(model,hold,self.features[ds],v,spec,folder/'selection',self.device,'validation');del model
                    if ds=='rad':
                        model,v,_=fit(tr,None,self.features[ds],spec,seed,folder/'final',self.device,epochs=selected['best_epoch'])
                    else:
                        model,v,_=fit(inner,hold,self.features[ds],spec,seed,folder/'selection',self.device,epochs=self.settings['epochs'])
                    metric=save_predictions(model,te,self.features[ds],v,spec,folder/('final' if ds=='rad' else 'selection'),self.device,'test')
                    records.append({'dataset':ds,'seed':seed,'method':method,**metric});del model;self.release()
                    pd.DataFrame(records).to_csv(self.out/'benchmark_results.csv',index=False)
        return pd.DataFrame(records)
    def cv(self,dataset):
        self.ensure();frame=self.frames[dataset+'_train'];folds=grouped_folds(frame);assign=frame[['row_id','img_name','answer_type']].copy();assign['fold']=-1
        for fold,(_,ix) in enumerate(folds):assign.iloc[ix,assign.columns.get_loc('fold')]=fold
        assign.to_csv(self.out/(dataset+'_cv_folds.csv'),index=False)
        methods=[{'method':m} for m in ['bert','clip_question','image_only','concat']]+[{'method':'token','routing':True,'lambda':w,'grid':14} for w in [0,.1]]
        records=[]
        for fold,(ti,vi) in enumerate(folds):
            tr,va=frame.iloc[ti].copy(),frame.iloc[vi].copy()
            for seed in self.settings['seeds']:
                for spec in methods:
                    name=spec['method']+(f"_lambda{spec['lambda']:g}" if spec['method']=='token' else '')
                    folder=self.out/'cv'/dataset/f'fold{fold}'/f'seed{seed}'/name
                    # Fixed epoch budget: outer held-out rows NEVER select a checkpoint.
                    target=self.targets if dataset=='slake' else None
                    source=None
                    if dataset=='rad' and spec['method']=='token':
                        source=torch.load(self.assets/'source09'/f'seed{seed}'/f"routing1_lambda{spec['lambda']:g}"/'best_head.pt',weights_only=True,map_location='cpu')
                    # RAD lambda labels identify SOURCE supervision, never unavailable RAD masks.
                    model,v,_=fit(tr,None,self.features[dataset],spec,seed,folder,self.device,targets=target,source=source,epochs=self.settings['epochs'])
                    metric=save_predictions(model,va,self.features[dataset],v,spec,folder,self.device,'outer_validation')
                    records.append({'dataset':dataset,'fold':fold,'seed':seed,'method':name,**metric});del model;self.release()
                    pd.DataFrame(records).to_csv(self.out/(dataset+'_cv_results.csv'),index=False)
        frame=pd.DataFrame(records);means=frame.groupby(['fold','method']).correct.mean().unstack();pvalues={}
        for method in means:
            if method=='token_lambda0.1':continue
            # Sum the 3 seed counts per fold for integer tied-rank handling; fold test sizes match per pair.
            counts=frame.groupby(['fold','method']).correct.sum().unstack();diff=(counts['token_lambda0.1']-counts[method]).astype(int).tolist()
            pvalues[method]={**signed_rank_exact(diff),'caution':'Exploratory five-fold comparison averaged over seeds; overlapping training sets and multiple comparisons. No 15-independent-pair claim.'}
        (self.out/(dataset+'_cv_wilcoxon.json')).write_text(json.dumps(pvalues,indent=2));return frame
    def grid(self):
        self.ensure();records=[]
        for seed in self.settings['seeds']:
            for grid in [7,14]:
                for weight in [0,.1,.5,1.]:
                    spec={'method':'token','routing':True,'lambda':weight,'grid':grid};name=f'grid{grid}_lambda{weight:g}';folder=self.out/'grid'/f'seed{seed}'/name
                    model,v,done=fit(self.frames['slake_train'],self.frames['slake_validation'],self.features['slake'],spec,seed,folder,self.device,targets=self.targets,epochs=self.settings['epochs'])
                    metric=save_predictions(model,self.frames['slake_validation'],self.features['slake'],v,spec,folder,self.device,'validation')
                    records.append({'seed':seed,'grid':grid,'lambda':weight,'epoch':done['best_epoch'],**metric});del model;self.release()
                    pd.DataFrame(records).to_csv(self.out/'grid_results.csv',index=False)
        # Selection uses mean validation accuracy, with simple deterministic ties; no test scoring here.
        summary=pd.DataFrame(records).groupby(['grid','lambda']).accuracy.mean().reset_index().sort_values(['accuracy','lambda','grid'],ascending=[False,True,False])
        summary.to_csv(self.out/'grid_validation_summary.csv',index=False);return summary
    def online(self):
        if not self.frames:self.audit()
        from finetune import run_online
        records=[]
        for seed in self.settings['seeds']:
            for n in [2,4]:
                spec={'method':'token','routing':True,'lambda':.1,'grid':14}
                records.append(run_online(self.frames['slake_train'],self.frames['slake_validation'],self.paths['slake'],spec,seed,n,self.out/'online'/f'seed{seed}'/f'layers{n}',self.device,self.targets,epochs=self.settings['epochs']))
                (self.out/'online_results.json').write_text(json.dumps(records,indent=2))
        return records
    def diagnostics(self):
        self.ensure();records=[]
        # Calibration applies only when validation and test used the SAME model/vocabulary.
        # RAD final refits differ from inner models, so fitting a temperature across them is not done.
        for folder in sorted((self.out/'benchmarks'/'slake').glob('seed*/*/selection')):
            if not (folder/'test_log_probs.pt').exists():continue
            v=json.loads((folder/'vocab.json').read_text());calibration(folder,v,self.frames['slake_validation'],self.frames['slake_test']);confusion(folder)
        for folder in sorted((self.out/'transfer').glob('seed*/*/final')):
            if (folder/'test_predictions.csv').exists():confusion(folder)
        for seed in self.settings['seeds']:
            for routing in [0,1]:
                base=self.out/'transfer'/f'seed{seed}'/f'routing{routing}_source_lambda0'/'final'/'test_predictions.csv'
                other=self.out/'transfer'/f'seed{seed}'/f'routing{routing}_source_lambda0.1'/'final'/'test_predictions.csv'
                if base.exists() and other.exists():records.append(paired_cluster(pd.read_csv(base,keep_default_na=False),pd.read_csv(other,keep_default_na=False),self.out/'transfer'/f'seed{seed}'/f'routing{routing}_paired'))
        # Original token-routing SLAKE checkpoints: score without updating parameters.
        for seed in self.settings['seeds']:
            for routing in [False,True]:
                for weight in [0,.1]:
                    spec={'method':'token','routing':routing,'lambda':weight,'grid':14};v=vocab(self.frames['slake_train']);model=make_model(spec,v).to(self.device)
                    source=self.assets/'source09'/f'seed{seed}'/f'routing{int(routing)}_lambda{weight:g}'/'best_head.pt'
                    model.load_state_dict(torch.load(source,weights_only=True,map_location=self.device));folder=self.out/'token09_evaluation'/f'seed{seed}'/f'routing{int(routing)}_lambda{weight:g}'
                    save_predictions(model,self.frames['slake_validation'],self.features['slake'],v,spec,folder,self.device,'validation')
                    save_predictions(model,self.frames['slake_test'],self.features['slake'],v,spec,folder,self.device,'test');calibration(folder,v,self.frames['slake_validation'],self.frames['slake_test']);confusion(folder)
                    records.append(localisation(folder,self.frames['slake_test'],self.regions,self.paths['slake']));(folder/'vocab.json').write_text(json.dumps(v,indent=2));del model;self.release()
        return records
    def release(self):
        if self.device.type=='cuda':torch.cuda.empty_cache()
    def export(self):
        path=self.root.parent/'10_completion_outputs.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for f in self.out.rglob('*'):
                if f.is_file():z.write(f,'runs/'+str(f.relative_to(self.out)))
            for f in self.assets.glob('*.py'):z.write(f,'code/'+f.name)
        print('Exported',path);return path
    def run(self,stage):
        dispatch={'audit':self.audit,'features':self.encode,'transfer':self.transfer,'benchmarks':self.benchmarks,
            'domain':self.domain,'slake_cv':lambda:self.cv('slake'),'rad_cv':lambda:self.cv('rad'),'grid':self.grid,'online':self.online,'diagnostics':self.diagnostics}
        if stage not in dispatch:raise ValueError(stage)
        status=self.out/'stage_status.json';state=json.loads(status.read_text()) if status.exists() else {};state[stage]='running';status.write_text(json.dumps(state,indent=2))
        try:
            result=dispatch[stage]();state[stage]='complete';status.write_text(json.dumps(state,indent=2));return result
        except Exception as error:
            state[stage]='failed: '+str(error);status.write_text(json.dumps(state,indent=2));raise
    def ask(self,image_path,question,seed=42,routing=True,source='source_lambda0.1'):
        """Interactive new-image/question demo; no answer or metadata input required."""
        from PIL import Image
        from transformers import CLIPModel,CLIPProcessor
        import matplotlib.pyplot as plt
        from data import CLIP_ID,CLIP_REV
        folder=self.out/'transfer'/f'seed{seed}'/f'routing{int(routing)}_{source}'/'final'
        if not (folder/'complete.json').exists():raise FileNotFoundError('Complete the transfer stage first')
        v=json.loads((folder/'vocab.json').read_text());spec={'method':'token','routing':routing,'grid':14};model=make_model(spec,v).to(self.device)
        model.load_state_dict(torch.load(folder/'best_head.pt',weights_only=True,map_location=self.device));model.eval()
        processor=CLIPProcessor.from_pretrained(CLIP_ID,revision=CLIP_REV,use_fast=False)
        clip=CLIPModel.from_pretrained(CLIP_ID,revision=CLIP_REV).to(self.device).eval().requires_grad_(False)
        with Image.open(image_path) as im:image=im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
        with torch.inference_mode():
            px=processor(images=[image],do_resize=False,do_center_crop=False,return_tensors='pt')['pixel_values'].to(self.device)
            inp=processor.tokenizer([question],padding='max_length',truncation=True,max_length=77,return_tensors='pt').to(self.device)
            p=clip.vision_model(pixel_values=px).last_hidden_state[:,1:];t=clip.text_model(**inp).last_hidden_state
            logp,a,_,typ,_=model(p,t,inp.attention_mask.bool());answer=v['answers'][int(logp.argmax(-1))];confidence=float(logp.exp().max())
        fig,ax=plt.subplots(figsize=(5,5));ax.imshow(image);ax.imshow(a[0].reshape(14,14).cpu(),extent=(-.5,223.5,223.5,-.5),alpha=.5,cmap='magma');ax.axis('off');ax.set_title(f'{answer} | raw probability {confidence:.3f}');plt.show()
        del clip,model;self.release()
        return {'answer':answer,'raw_uncalibrated_probability':confidence,'note':'Fixed training vocabulary; attention is not a clinical explanation.'}

    def domain(self):
        self.ensure()
        from data import download,sha
        from domain import PUBMED_REV
        checkpoint=download(f'https://huggingface.co/sarahESL/PubMedCLIP/resolve/{PUBMED_REV}/PubMedCLIP_ViT32.pth',self.root/'data'/'PubMedCLIP_ViT32.pth')
        (self.out/'domain_provenance.json').write_text(json.dumps({'checkpoint_revision':PUBMED_REV,'sha256':sha(checkpoint),'interpretation':'Actual domain-pretrained encoder with OUR token head; not a reproduction of published PubMedCLIP MEVF/QCR pipeline.'},indent=2))
        records=[]
        for variant in ['openai_b32','pubmed_b32']:
            features=extract_features('slake',[f for k,f in self.frames.items() if k.startswith('slake_')],self.paths['slake'],self.root/'cache'/(variant+'_features.pt'),self.device,self.settings['bert_revision'],variant,checkpoint)
            for seed in self.settings['seeds']:
                for weight in [0,.1]:
                    spec={'method':'token','routing':True,'lambda':weight,'grid':7,'encoder_variant':variant};folder=self.out/'domain'/variant/f'seed{seed}'/f'lambda{weight:g}'
                    model,v,_=fit(self.frames['slake_train'],self.frames['slake_validation'],features,spec,seed,folder,self.device,targets=self.targets,epochs=self.settings['epochs'])
                    metric=save_predictions(model,self.frames['slake_validation'],features,v,spec,folder,self.device,'validation')
                    records.append({'encoder_variant':variant,'seed':seed,'lambda':weight,**metric});del model;self.release()
                    pd.DataFrame(records).to_csv(self.out/'domain_validation_results.csv',index=False)
        return pd.DataFrame(records)
