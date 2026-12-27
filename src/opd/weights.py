"""Validate every HF source tensor before the native loader can fuse it.

The safetensors header is read without importing Torch, so host submission,
worker startup and weight replacement enforce the same load contract.
"""
import hashlib
import json
import math
from pathlib import Path
import struct

from .config import fingerprint
from .data import file_sha256

INDEX = 'model.safetensors.index.json'
DTYPE_BYTES = {'F32': 4, 'BF16': 2}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key in weight metadata: '+key)
        result[key] = value
    return result


def _json(data):
    return json.loads(data, object_pairs_hook=_pairs)


def qwen3_shapes(config):
    if (config.get('model_type') != 'qwen3' or config.get('attention_bias', False)
            or config.get('quantization_config') is not None or config.get('compression_config') is not None):
        raise ValueError('Only the frozen unquantized, bias-free Qwen3 structure is supported')
    fields = ['vocab_size', 'hidden_size', 'intermediate_size', 'num_hidden_layers',
              'num_attention_heads', 'num_key_value_heads', 'head_dim']
    if any(type(config.get(key)) is not int or config[key] <= 0 for key in fields):
        raise ValueError('Missing or invalid Qwen3 structural dimensions')
    vocab, hidden, intermediate, layers, heads, kv_heads, head = [config[key] for key in fields]
    if heads % kv_heads or type(config.get('tie_word_embeddings')) is not bool:
        raise ValueError('Invalid Qwen3 attention layout or tied-embedding declaration')
    shapes = {'model.embed_tokens.weight': [vocab, hidden], 'model.norm.weight': [hidden]}
    for layer in range(layers):
        prefix = f'model.layers.{layer}.'
        shapes.update({prefix+key+'.weight': shape for key, shape in {
            'self_attn.q_proj': [heads*head, hidden],
            'self_attn.k_proj': [kv_heads*head, hidden],
            'self_attn.v_proj': [kv_heads*head, hidden],
            'self_attn.o_proj': [hidden, heads*head],
            'self_attn.q_norm': [head], 'self_attn.k_norm': [head],
            'mlp.gate_proj': [intermediate, hidden], 'mlp.up_proj': [intermediate, hidden],
            'mlp.down_proj': [hidden, intermediate],
            'input_layernorm': [hidden], 'post_attention_layernorm': [hidden],
        }.items()})
    if not config['tie_word_embeddings']:
        shapes['lm_head.weight'] = [vocab, hidden]
    return shapes


def validate_shared_layout(descriptor,config):
    """Check individual HF tensors before the fused native memory loader."""
    import re
    expected=qwen3_shapes(config);seen=set();offset=0
    if (descriptor['dtype']!='bfloat16' or descriptor.get('sealed') is not True
            or not re.fullmatch(r'/proc/[1-9][0-9]*/fd/[0-9]+',descriptor['path'])):
        raise ValueError('Expected a sealed BF16 memory descriptor')
    for row in descriptor['tensors']:
        name=row['name']
        if (name in seen or name not in expected or row['shape']!=expected[name]
                or row['offset']!=offset or row['bytes']!=math.prod(expected[name])*2):
            raise ValueError('Incomplete or overlapping shared HF tensor: '+name)
        seen.add(name);offset+=row['bytes']
    if seen!=set(expected) or descriptor['bytes']!=offset:
        raise ValueError('Shared HF tensor coverage or payload size changed')
    return expected


def _header(path):
    with path.open('rb') as stream:
        length = stream.read(8)
        if len(length) != 8:
            raise ValueError('Truncated safetensors length: '+path.name)
        size = struct.unpack('<Q', length)[0]
        if not 2 <= size <= 16*1024**2 or size+8 > path.stat().st_size:
            raise ValueError('Invalid safetensors header size: '+path.name)
        raw = stream.read(size)
    if not raw.startswith(b'{'):
        raise ValueError('Invalid safetensors header prefix')
    header = _json(raw)
    metadata = header.pop('__metadata__', {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError('Invalid safetensors metadata')
    entries = {}
    for key, value in header.items():
        if not isinstance(value, dict) or set(value) != {'dtype', 'shape', 'data_offsets'}:
            raise ValueError('Invalid tensor header: '+key)
        dtype, shape, offsets = value['dtype'], value['shape'], value['data_offsets']
        if dtype not in DTYPE_BYTES:
            raise ValueError('Tensor storage is not frozen unquantized FP32/BF16: '+key)
        if not isinstance(shape, list) or not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError('Invalid tensor shape: '+key)
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int or n < 0 for n in offsets)
                or offsets[1]-offsets[0] != math.prod(shape)*DTYPE_BYTES[dtype]):
            raise ValueError('Invalid tensor byte range: '+key)
        entries[key] = dict(value, file=path.name, payload_start=8+size)
    end = 0
    for value in sorted(entries.values(), key=lambda row: row['data_offsets'][0]):
        if value['data_offsets'][0] != end:
            raise ValueError('Overlapping or unindexed safetensors bytes: '+path.name)
        end = value['data_offsets'][1]
    if end+8+size != path.stat().st_size:
        raise ValueError('Truncated or unindexed safetensors payload: '+path.name)
    return entries, end


def _tensor_hash(root, tensor):
    digest = hashlib.sha256(); start, end = tensor['data_offsets']
    with (root/tensor['file']).open('rb') as stream:
        stream.seek(tensor['payload_start']+start); remaining = end-start
        while remaining:
            block = stream.read(min(8*1024**2, remaining))
            if not block:
                raise ValueError('Tensor changed during tied-weight verification')
            digest.update(block); remaining -= len(block)
    return digest.hexdigest()


def _stamp(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def weight_identity(model_path):
    root = Path(model_path).resolve(strict=True)
    shards = sorted(root.glob('*.safetensors'))
    if not shards:
        raise ValueError('Expected immutable, unquantized safetensors weights')
    files = [root/'config.json', *shards]
    if (root/INDEX).exists():
        files.append(root/INDEX)
    before = {path.name: _stamp(path) for path in files}
    config = _json((root/'config.json').read_bytes()); expected = qwen3_shapes(config)
    tensors = {}; payload_bytes = 0
    for path in shards:
        entries, size = _header(path)
        if set(entries) & set(tensors):
            raise ValueError('Duplicate source tensor across safetensors shards')
        tensors.update(entries); payload_bytes += size
    # A tied head may be omitted, or saved as a byte-identical redundant copy.
    if config['tie_word_embeddings'] and 'lm_head.weight' in tensors:
        expected['lm_head.weight'] = expected['model.embed_tokens.weight']
    if set(tensors) != set(expected):
        raise ValueError('HF source tensor coverage mismatch: '+json.dumps({
            'missing': sorted(set(expected)-set(tensors)), 'unexpected': sorted(set(tensors)-set(expected))}))
    for key, shape in expected.items():
        if tensors[key]['shape'] != shape:
            raise ValueError('HF source tensor shape mismatch: '+key)
    mapping = {key: value['file'] for key, value in tensors.items()}
    if set(mapping.values())!={p.name for p in shards}:
        raise ValueError('A weight shard contains no declared model tensors')
    if (root/INDEX).exists():
        index = _json((root/INDEX).read_bytes())
        if index.get('weight_map') != mapping:
            raise ValueError('Safetensors index differs from the actual tensor-to-shard mapping')
        total = index.get('metadata', {}).get('total_size')
        if total is not None and (type(total) is not int or total != payload_bytes):
            raise ValueError('Safetensors index total_size differs from payload bytes')
    elif len(shards) != 1:
        raise ValueError('Multiple weight shards require a verified safetensors index')
    if config['tie_word_embeddings'] and 'lm_head.weight' in tensors:
        head, embedding = tensors['lm_head.weight'], tensors['model.embed_tokens.weight']
        if head['dtype'] != embedding['dtype'] or _tensor_hash(root, head) != _tensor_hash(root, embedding):
            raise ValueError('Tied lm_head differs from model.embed_tokens')
    hashes = {path.name: file_sha256(path) for path in files}
    after = {path.name: _stamp(path) for path in files}
    if before != after or {p.name for p in root.glob('*.safetensors')} != {p.name for p in shards}:
        raise ValueError('Weight files changed during identity validation')
    if (root/INDEX).exists() != (INDEX in hashes):
        raise ValueError('Weight index appeared or disappeared during validation')
    body = {'schema_version': 2, 'files': hashes, 'load_manifest': {
        'architecture': 'Qwen3ForCausalLM', 'tensor_count': len(tensors),
        'tensor_inventory_sha256': fingerprint(tensors), 'weight_map_sha256': fingerprint(mapping),
        'storage_dtypes': sorted({v['dtype'] for v in tensors.values()}),
        'payload_bytes': payload_bytes, 'tied_head_present': 'lm_head.weight' in tensors and config['tie_word_embeddings']}}
    return dict(body, root=str(root), sha256=fingerprint(body))
