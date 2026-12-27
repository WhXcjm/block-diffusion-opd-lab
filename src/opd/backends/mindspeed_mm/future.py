"""Verified-only d-OPD suffix correction; cache branches never modify the clean cache."""


def cache_pairs(cache):
    """Read the Qwen key/value pairs across Transformers cache layouts."""
    if hasattr(cache, "to_legacy_cache"):
        return cache.to_legacy_cache()
    return tuple((layer.keys, layer.values) for layer in cache.layers)


def future_geometry(reconstruction,verified):
    if not isinstance(verified,bool):raise ValueError('A real boolean verifier result is required')
    response=reconstruction.response;noisy=reconstruction.noisy
    if len(response)!=len(noisy):raise ValueError('Future-aware trajectory geometry changed')
    if not verified:return []
    valid_end=response.index(151645)+1 if 151645 in response else len(response)
    geometry=[]
    for row,position in enumerate(reconstruction.supervised):
        if not 0<=position<valid_end:raise ValueError('Invalid future-aware supervision position')
        end=min((position//4+1)*4,valid_end)
        if any(token!=151669 for token in noisy[position+1:end]):geometry.append((row,position,end))
    return geometry


def suffix_scores(model,clean_cache,clean_ids,*,position,future_end,candidates,max_cache_bytes):
    import torch
    from transformers import DynamicCache
    if position<1 or not position+1<future_end<=clean_ids.numel():
        raise ValueError('Candidate branches need a nonempty causal prefix and suffix')
    with torch.no_grad():
        prefix=[(key[:,:,:position],value[:,:,:position]) for key,value in cache_pairs(clean_cache)]
        per_branch=sum(t.numel()*t.element_size() for layer in prefix for t in layer)
        if not per_branch or per_branch>max_cache_bytes:raise ValueError('Candidate cache budget cannot hold one prefix')
        chunk=max(1,max_cache_bytes//per_branch);suffix=clean_ids[position+1:future_end];outputs=[]
        for start in range(0,len(candidates),chunk):
            ids=torch.as_tensor(candidates[start:start+chunk],device=clean_ids.device,dtype=torch.long);batch=ids.numel()
            copies = tuple(tuple(t.expand(batch, -1, -1, -1).contiguous().clone() for t in layer)
                           for layer in prefix)
            if hasattr(DynamicCache, 'from_legacy_cache'):
                cloned = DynamicCache.from_legacy_cache(copies)
            else:
                cloned = DynamicCache()
                for index, (key, value) in enumerate(copies):
                    cloned.update(key, value, index)
            inputs=torch.cat((ids[:,None],suffix[:-1].expand(batch,-1)),dim=-1)
            offsets=torch.arange(position,position+suffix.numel(),device=clean_ids.device)
            logits=model(input_ids=inputs,position_ids=offsets[None],cache_position=offsets,
                past_key_values=cloned,use_cache=True).logits.float()
            scores=logits.log_softmax(-1).gather(-1,suffix.expand(batch,-1)[...,None]).squeeze(-1).sum(-1)
            outputs.append(scores)
        return torch.cat(outputs) if outputs else torch.empty(0,device=clean_ids.device)


def correct_targets(model,mesh,clean_ids,prompt_length,reconstruction,teacher_logits,student_logits,*,verified,cache_budget):
    import torch
    import torch.distributed as dist
    from opd.methods.dopd_top16 import candidate_ids,future_target
    geometry=future_geometry(reconstruction,verified)
    audit={'verified_correct':verified,'eligible_positions':len(geometry),'candidate_evaluations':0,
           'cache_dtypes':[],'rows':[]}
    if not geometry:return teacher_logits,audit
    group=mesh['tensor'].get_group() if mesh is not None else None
    lane=dist.get_rank(group) if mesh is not None else 0
    lanes=mesh['tensor'].size() if mesh is not None else 1
    with torch.no_grad():
        cache=model.model(input_ids=clean_ids[None],use_cache=True).past_key_values
        audit['cache_dtypes']=sorted({str(t.dtype) for layer in cache_pairs(cache) for t in layer})
        targets=teacher_logits.detach().float().log_softmax(-1);student=student_logits.detach().float().log_softmax(-1)
        for row,position,end in geometry:
            ids,actual=candidate_ids(targets[row],student[row],reconstruction.response[position])
            with_reference=torch.cat((ids,ids.new_tensor([actual])))
            scores=torch.zeros(with_reference.shape,device=clean_ids.device,dtype=torch.float32)
            scores[lane::lanes]=suffix_scores(model,cache,clean_ids,position=prompt_length+position,
                future_end=prompt_length+end,candidates=with_reference[lane::lanes].tolist(),max_cache_bytes=cache_budget)
            if lanes>1:dist.all_reduce(scores,group=group)
            before=targets[row,ids].clone()
            targets[row]=future_target(targets[row],ids,scores[:-1],scores[-1])
            audit['candidate_evaluations']+=with_reference.numel()
            audit['rows'].append({'supervised_row':row,'response_position':position,'block_end':end,
                'candidate_ids':ids.tolist(),'reference_token':actual,
                'suffix_log_likelihoods':scores[:-1].tolist(),'reference_log_likelihood':float(scores[-1]),
                'base_candidate_log_probs':before.tolist(),'corrected_candidate_log_probs':targets[row,ids].tolist()})
        return targets,audit
