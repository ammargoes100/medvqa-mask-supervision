"""Pinned public data and frozen feature extraction; no downloaded code execution."""
import json,hashlib,urllib.request,shutil,zipfile,io
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SL_REV='a9083ce6c34ac3ffb17671a605962924d8a8f9e9'
RAD_REV='7b3bd1b1ef8965eb35ff61a1f6fada25377765ea'
CLIP_ID='openai/clip-vit-base-patch16'
CLIP_REV='57c216476eefef5ab752ec549e440a49ae4ae5f3'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def download(url,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        print('Downloading',path.name,flush=True)
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'medvqa-course-project'}),timeout=180) as response,open(str(path)+'.part','wb') as f:shutil.copyfileobj(response,f)
        Path(str(path)+'.part').replace(path)
    return path

def extract(archive,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'.complete').exists():return
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            assert (folder/m.filename).resolve().is_relative_to(folder.resolve())
            assert (m.external_attr>>16)&0o170000!=0o120000
        z.extractall(folder)
    (folder/'.complete').write_text(sha(archive))

def normalize(x):return ' '.join(str(x).lower().split())

def frame(raw,dataset,split):
    r=pd.DataFrame(raw)
    if dataset=='slake':r=r[r.q_lang.eq('en')].copy().reset_index(drop=True)
    else:r=r.rename(columns={'image_name':'img_name','question_type':'content_type'}).copy().reset_index(drop=True)
    assert not r[['img_name','question','answer','answer_type','content_type']].isna().any().any(),'Null annotations require an explicit documented rule'
    r['answer_normalized']=r.answer.map(normalize);r['answer_type']=r.answer_type.astype(str).str.strip().str.upper()
    r['content_type']=r.content_type.astype(str).str.strip().str.lower();r['question']=r.question.astype(str)
    r['row_id']=[f'{dataset}:{split}:{i}' for i in range(len(r))]
    assert set(r.answer_type)<= {'OPEN','CLOSED'}
    return r

def load_data(root):
    root=Path(root);frames={};paths={};manifest={}
    sd=root/'slake';sd.mkdir(parents=True,exist_ok=True)
    for name in ['train.json','validation.json','test.json','imgs.zip','mask.txt']:
        p=download(f'https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/{SL_REV}/{name}',sd/name);manifest['slake/'+name]=sha(p)
    extract(sd/'imgs.zip',sd/'extracted')
    for split in ['train','validation','test']:frames['slake_'+split]=frame(json.loads((sd/(split+'.json')).read_text()),'slake',split)
    rd=root/'rad';rd.mkdir(parents=True,exist_ok=True)
    archive=download(f'https://huggingface.co/datasets/aiozai/MEVF/resolve/{RAD_REV}/data_RAD.zip',rd/'data_RAD.zip');manifest['rad/archive']=sha(archive)
    extract(archive,rd/'extracted')
    expected={'train':'3b0567673ae224b6489ca1bc4ce05cda642223d5cf4f17db8fbf7010c872e00f','test':'3d32a047592cb680e18054030b38b1a44d6b17105fc62d3088c8655d56a00ced'}
    for split,count in [('train',3064),('test',451)]:
        files=list((rd/'extracted').rglob(split+'set.json'));assert len(files)==1
        assert sha(files[0])==expected[split],'Official RAD annotation identity changed'
        frames['rad_'+split]=frame(json.loads(files[0].read_text()),'rad',split);assert len(frames['rad_'+split])==count
    for dataset,folder in [('slake',sd/'extracted'),('rad',rd/'extracted')]:
        images=[p for p in folder.rglob('*') if p.suffix.lower() in ['.png','.jpg','.jpeg'] and '__MACOSX' not in p.parts and not p.name.startswith('._')]
        names=set(x for key,f in frames.items() if key.startswith(dataset+'_') for x in f.img_name)
        mapping={}
        for name in names:
            matches=[p for p in images if str(p).replace('\\','/').endswith('/'+name)]
            assert len(matches)==1,(name,len(matches));mapping[name]=str(matches[0])
        paths[dataset]=mapping
    audit={}
    for dataset in ['slake','rad']:
        tr=frames[dataset+'_train'];te=frames[dataset+'_test']
        audit[dataset]={'train_questions':len(tr),'test_questions':len(te),'train_images':tr.img_name.nunique(),'test_images':te.img_name.nunique(),
            'shared_image_paths':len(set(tr.img_name)&set(te.img_name)),
            'exact_question_answer_overlaps':len(set(zip(tr.img_name,tr.question.map(normalize),tr.answer_normalized))&set(zip(te.img_name,te.question.map(normalize),te.answer_normalized)))}
        if dataset=='slake':assert audit[dataset]['shared_image_paths']==0
    assert audit['rad']['shared_image_paths']==203
    assert not set(frames['rad_train'].qid)&set(frames['rad_test'].qid)
    # Exact RGB pixel identities supplement filename checks, without proving patient independence.
    identities={}
    for ds,mapping in paths.items():
        identities[ds]={}
        for name,path in mapping.items():
            with Image.open(path) as image:
                rgb=image.convert('RGB');digest=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            identities[ds][name]=digest
    source_hashes={identities['slake'][n] for n in frames['slake_train'].img_name}
    rad_test_hashes={identities['rad'][n] for n in frames['rad_test'].img_name}
    audit['exact_rgb_source_train_rad_test_overlap']=len(source_hashes&rad_test_hashes)
    if audit['exact_rgb_source_train_rad_test_overlap']:raise ValueError('Exact SLAKE source/RAD test image overlap found; inspect before transfer')
    audit['interpretation']='RAD official split shares images; held-out questions, NOT unseen-image generalisation. Pixel hash checks do not establish patient independence. Do not silently change the official split.'
    return frames,paths,manifest,audit


def extract_features(dataset,frames,paths,cache,device,bert_revision,encoder_variant="openai_b16",domain_checkpoint=None):
    from transformers import CLIPModel,CLIPProcessor,AutoTokenizer,AutoModel
    names=sorted(set(x for f in frames for x in f.img_name));questions=sorted(set(x for f in frames for x in f.question))
    spec={'encoder_variant':encoder_variant,'dataset':dataset,'images':names,'questions':questions,'clip_revision':CLIP_REV,'bert_revision':bert_revision,'geometry':'fullframe224bilinear','version':1}
    if encoder_variant!='openai_b16':
        from domain import B32_REV,PUBMED_REV
        spec['clip_revision']=B32_REV
        if encoder_variant=='pubmed_b32':spec['pubmed_revision']=PUBMED_REV;spec['checkpoint_sha256']=sha(domain_checkpoint)
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest();cache=Path(cache)
    if cache.exists():
        obj=torch.load(cache,weights_only=True,map_location='cpu');assert obj['key']==key;return obj
    if encoder_variant=='openai_b16':
        model_id,model_rev=CLIP_ID,CLIP_REV
    else:
        from domain import B32_REV
        model_id,model_rev='openai/clip-vit-base-patch32',B32_REV
    processor=CLIPProcessor.from_pretrained(model_id,revision=model_rev,use_fast=False)
    if encoder_variant=='pubmed_b32':
        from transformers import CLIPConfig
        from domain import convert_openai_state
        payload=torch.load(domain_checkpoint,weights_only=True,map_location='cpu')
        if 'state_dict' not in payload:raise ValueError('Expected official PubMedCLIP checkpoint state_dict')
        clip=CLIPModel(CLIPConfig.from_pretrained(model_id,revision=model_rev))
        clip.load_state_dict(convert_openai_state(payload['state_dict'],clip.state_dict()),strict=True);del payload
    else:clip=CLIPModel.from_pretrained(model_id,revision=model_rev)
    clip=clip.to(device).eval().requires_grad_(False)
    patches=[];global_image=[];tokens=[];valid=[];global_question=[]
    with torch.inference_mode():
        for i in range(0,len(names),8):
            ims=[]
            for n in names[i:i+8]:
                with Image.open(paths[n]) as im:ims.append(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
            pixels=processor(images=ims,do_resize=False,do_center_crop=False,return_tensors='pt')['pixel_values'].to(device)
            out=clip.vision_model(pixel_values=pixels);patches.append(out.last_hidden_state[:,1:].half().cpu());global_image.append(F.normalize(clip.visual_projection(out.pooler_output).float(),dim=-1).cpu())
        for i in range(0,len(questions),32):
            inp=processor.tokenizer(questions[i:i+32],padding='max_length',truncation=True,max_length=77,return_tensors='pt').to(device);out=clip.text_model(**inp)
            tokens.append(out.last_hidden_state.half().cpu());valid.append(inp.attention_mask.bool().cpu());global_question.append(F.normalize(clip.text_projection(out.pooler_output).float(),dim=-1).cpu())
    del clip
    if device.type=='cuda':torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained('google-bert/bert-base-uncased',revision=bert_revision);bert=AutoModel.from_pretrained('google-bert/bert-base-uncased',revision=bert_revision).to(device).eval().requires_grad_(False);bv=[]
    with torch.inference_mode():
        for i in range(0,len(questions),32):
            inp=tok(questions[i:i+32],padding=True,truncation=True,max_length=128,return_tensors='pt').to(device);bv.append(bert(**inp).last_hidden_state[:,0].float().cpu())
    del bert
    if device.type=='cuda':torch.cuda.empty_cache()
    obj={'key':key,'spec':spec,'image_index':{x:i for i,x in enumerate(names)},'question_index':{x:i for i,x in enumerate(questions)},
        'patches':torch.cat(patches),'global_image':torch.cat(global_image),'tokens':torch.cat(tokens),'valid':torch.cat(valid),'global_question':torch.cat(global_question),'bert':torch.cat(bv)}
    assert all(torch.isfinite(x).all() for x in obj.values() if torch.is_tensor(x))
    cache.parent.mkdir(parents=True,exist_ok=True);temporary=cache.with_suffix('.part');torch.save(obj,temporary);temporary.replace(cache);return obj
