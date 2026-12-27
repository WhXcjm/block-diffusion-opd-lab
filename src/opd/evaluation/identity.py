"""Construct the same complete identity at preparation and scoring boundaries."""


def evaluation_identity(request, protocol, tokenizer_files, generation_config):
    return {'weights': request['weight_identity']['sha256'], 'data': protocol['data'],
        'tokenizer': tokenizer_files, 'prompt': protocol['protocol'],
        'decoding': dict(request['decoding'], actual_generation_config=generation_config),
        'code': request['code_identity'], 'backend': request['backend_identity'],
        'scorer': dict(protocol['scorer'], harness_commit=protocol['harness_commit'],
            harness_api_sha256=protocol['harness_api_sha256'],
            reference_protocol_sha256=protocol['reference_protocol_sha256'],
            adapter_sha256=protocol['adapter_sha256'])}


MODES = ('static_greedy', 'dynamic_greedy', 'ar_greedy')


def decoding_options(mode):
    mode = {'diffusion':'dynamic_greedy','ar':'ar_greedy'}.get(mode, mode)
    if mode not in MODES: raise ValueError('Unknown evaluation decoding mode')
    return {'mode':mode, 'decoding_mode':mode,
            'remasking_strategy':None if mode=='ar_greedy' else 'low_confidence_'+mode.split('_')[0],
            'dynamic_threshold':0.9 if mode=='dynamic_greedy' else None,
            'block_size':None if mode=='ar_greedy' else 4,
            'denoising_steps_per_block':None if mode=='ar_greedy' else 4,
            'mask_token_id':None if mode=='ar_greedy' else 151669,'eos_token_id':151645,
            'max_new_tokens':4096, 'do_sample':False, 'temperature':0.0, 'top_p':1.0, 'n':1,
            'ignore_eos':False, 'stop':[]}


def result_directory(root, task, checkpoint_id, mode):
    from pathlib import Path
    from .tasks import PROMPT_VERSION
    return Path(root)/'eval'/f'{task}-{decoding_options(mode)["mode"]}-{checkpoint_id[:12]}-{PROMPT_VERSION}'


def preparation_request(experiment, manifest, run, selection, task, mode, *, doc_ids=None, reuse_source=None):
    import json
    from pathlib import Path
    root=Path(experiment['project_root'])
    versions=json.loads((root/'env/versions.lock.json').read_text())
    ids=list(range(experiment['task_configs'][task]['doc_count'])) if doc_ids is None else doc_ids
    return {'task':task,'tokenizer_path':str(root/experiment['training']['initialization']),
            'doc_ids':ids,'result_root':str(result_directory(run,task,selection['checkpoint_id'],mode)),
            'diagnostic':len(ids)!=experiment['task_configs'][task]['doc_count'],
            'weight_identity':selection['weights'],'resume':True,'decoding':decoding_options(mode),
            'reuse_source':str(reuse_source) if reuse_source else None,
            'code_identity':{'source_files':manifest['source_files']},
            'backend_identity':{'image':manifest['image'],'repositories':versions['repositories'],
                                'runtime_processes':versions['runtime_processes']}}


def scoring_compatible(old, new):
    ignored={'adapter_sha256','harness_api_sha256','reference_protocol_sha256'}
    return {k:v for k,v in old.items() if k not in ignored}=={k:v for k,v in new.items() if k not in ignored}


def generation_compatible(old, new):
    # Prompt IDs are compared per question; scoring and unrelated code edits
    # cannot invalidate a saved model answer.
    if any(old.get(k)!=new.get(k) for k in ['weights','data','tokenizer','backend']): return False
    def policy(identity):
        d=identity['decoding']; mode=d.get('decoding_mode',d.get('mode'))
        value=decoding_options(mode)
        for k in value:
            if k in d: value[k]=d[k]
        legacy=d.get('diffusion')
        if legacy:
            for old_key,key in [('block_size','block_size'),('denoising_steps','denoising_steps_per_block'),
                                ('mask_token_id','mask_token_id'),('eos_token_id','eos_token_id'),
                                ('reveal_confidence_threshold','dynamic_threshold')]:
                value[key]=legacy[old_key]
        value['mode']=value['decoding_mode']=decoding_options(mode)['mode']
        value['max_new_tokens']=identity['prompt']['max_new_tokens']
        actual=dict(d.get('actual_generation_config',{}))
        # vLLM normalizes disabled top-k to 0; None/[] both mean no text stop.
        if actual.get('top_k') in [-1,0]:actual['top_k']=0
        if actual.get('until') in [None,[]]:actual['until']=[]
        value['actual_generation_config']=actual
        return value
    return policy(old)==policy(new)
