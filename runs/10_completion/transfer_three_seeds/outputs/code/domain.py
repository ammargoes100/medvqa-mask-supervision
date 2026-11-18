"""Strict OpenAI-format PubMedCLIP -> Hugging Face CLIP parameter mapping.
This evaluates encoder initialisation with our head, NOT the published MEVF/QCR pipeline.
"""
import torch

B32_REV='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
PUBMED_REV='c5885a5c0ba8ac8d86341e57c8466e49783874c1'

def convert_openai_state(state,expected):
    state={k.removeprefix('module.'):v for k,v in state.items()}
    direct={'logit_scale':'logit_scale','text_projection.weight':'text_projection','visual_projection.weight':'visual.proj',
        'text_model.embeddings.token_embedding.weight':'token_embedding.weight','text_model.embeddings.position_embedding.weight':'positional_embedding',
        'text_model.final_layer_norm.weight':'ln_final.weight','text_model.final_layer_norm.bias':'ln_final.bias',
        'vision_model.embeddings.class_embedding':'visual.class_embedding','vision_model.embeddings.patch_embedding.weight':'visual.conv1.weight',
        'vision_model.embeddings.position_embedding.weight':'visual.positional_embedding',
        'vision_model.pre_layrnorm.weight':'visual.ln_pre.weight','vision_model.pre_layrnorm.bias':'visual.ln_pre.bias',
        'vision_model.post_layernorm.weight':'visual.ln_post.weight','vision_model.post_layernorm.bias':'visual.ln_post.bias'}
    converted={};used=set()
    for key,reference in expected.items():
        if key.endswith('position_ids'):converted[key]=reference;continue
        if key in direct:
            source=direct[key];value=state[source]
            if key in ['text_projection.weight','visual_projection.weight']:value=value.T
        else:
            parts=key.split('.');assert parts[1:3]==['encoder','layers'],key
            prefix=('visual.' if parts[0]=='vision_model' else '')+'transformer.resblocks.'+parts[3]+'.'
            rest='.'.join(parts[4:]);source=None
            for i,name in enumerate(['q','k','v']):
                if rest.startswith('self_attn.'+name+'_proj.'):
                    suffix=rest.rsplit('.',1)[1];source=prefix+'attn.in_proj_'+suffix;value=state[source].chunk(3,dim=0)[i];break
            if source is None:
                rest=rest.replace('self_attn.out_proj','attn.out_proj').replace('layer_norm1','ln_1').replace('layer_norm2','ln_2').replace('mlp.fc1','mlp.c_fc').replace('mlp.fc2','mlp.c_proj')
                source=prefix+rest;value=state[source]
        assert tuple(value.shape)==tuple(reference.shape),(key,value.shape,reference.shape)
        converted[key]=value;used.add(source)
    extra=set(state)-used-{'input_resolution','context_length','vocab_size'}
    if extra:raise ValueError('Unexpected checkpoint parameters: '+str(sorted(extra)[:10]))
    return converted
