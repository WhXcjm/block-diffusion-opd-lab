"""Small, valid safetensors source files; no Torch or accelerator required."""
import json
import math
import struct


def write_model(root, *, missing=None, shape_change=None, tied=True, head=False, head_value=1., shards=2):
    config = {'model_type':'qwen3','attention_bias':False,'vocab_size':16,'hidden_size':8,
        'intermediate_size':12,'num_hidden_layers':1,'num_attention_heads':2,
        'num_key_value_heads':1,'head_dim':4,'tie_word_embeddings':tied}
    shapes = {'model.embed_tokens.weight':[16,8],'model.norm.weight':[8],
        'model.layers.0.self_attn.q_proj.weight':[8,8],
        'model.layers.0.self_attn.k_proj.weight':[4,8],
        'model.layers.0.self_attn.v_proj.weight':[4,8],
        'model.layers.0.self_attn.o_proj.weight':[8,8],
        'model.layers.0.self_attn.q_norm.weight':[4],
        'model.layers.0.self_attn.k_norm.weight':[4],
        'model.layers.0.mlp.gate_proj.weight':[12,8],
        'model.layers.0.mlp.up_proj.weight':[12,8],
        'model.layers.0.mlp.down_proj.weight':[8,12],
        'model.layers.0.input_layernorm.weight':[8],
        'model.layers.0.post_attention_layernorm.weight':[8]}
    if head:shapes['lm_head.weight']=[16,8]
    if missing:shapes.pop(missing)
    if shape_change:shapes[shape_change]=[1,8]
    mapping={};total=0
    for i in range(shards):
        name=f'model-{i+1:05d}-of-{shards:05d}.safetensors' if shards>1 else 'model.safetensors'
        header={};data=b''
        for key in list(shapes)[i::shards]:
            payload=struct.pack('<f',head_value if key=='lm_head.weight' else 1.)*math.prod(shapes[key])
            header[key]={'dtype':'F32','shape':shapes[key],'data_offsets':[len(data),len(data)+len(payload)]}
            mapping[key]=name;data+=payload
        raw=json.dumps(header).encode();raw+=b' '*((-len(raw))%8)
        (root/name).write_bytes(struct.pack('<Q',len(raw))+raw+data);total+=len(data)
    (root/'config.json').write_text(json.dumps(config))
    if shards>1:
        (root/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total},'weight_map':mapping}))
    return config
