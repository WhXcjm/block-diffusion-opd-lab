"""Online AR labels for four-site diffusion blocks. Only the student receives gradients."""
import math
import random
import time
import torch

from opd.config import fingerprint
from opd.training_data import teacher_predictor_offsets

MASK, EOS = 151669, 151645


def probability(logits):
    z = logits.float().clone() if logits.dtype == torch.float32 else logits.float()
    z[..., MASK] = -torch.inf
    return z.softmax(-1)


def split_plan(response, positions, actual, arm, paths, rng):
    """Use the realized rollout as the fixed reference path, never as a revealed suffix.

    Each plan entry holds (offset, last right evidence, free sites, W, branch ids).
    Under the proposal, visible sites are fixed. A split after site 2 has no effect.
    """
    free = set(positions)
    blocks, starts = [], []
    for start in range(0, len(response) - 3, 4):
        opened = [i for i in range(start,start+4) if i in free]
        if not opened:
            continue
        last = max(i for i in range(start-1,start+4) if i not in opened)
        hole = last > opened[0]
        if hole and arm=='suffix':
            continue
        remain = 1.
        weights = []
        for i in opened:
            if i==start+3:
                break
            p = min(1.,max(0.,actual[i]))
            weights.append((i,remain*(1-p)))
            remain *= p
        w = sum(v for _,v in weights)
        if not w:
            continue
        first = len(starts)
        for _ in range(paths if hole else 1):
            u = rng.random()*w
            for i,v in weights:
                if u<v:
                    starts.append(i)
                    break
                u -= v
            else:
                starts.append(max(i for i,v in weights if v>0))
        blocks.append((start,last,opened,w,range(first,len(starts))))
    return blocks,starts


def draw(probs, uniforms):
    """Vectorized inverse CDF. Uniforms are shared across TP replicas by sample seed."""
    cdf = probs.cumsum(-1)
    u = probs.new_tensor(uniforms).unsqueeze(1)
    # Use the final CDF value rather than assuming floating-point addition ends at 1.
    cutoff = u.clamp_max(1-2**-23)*cdf[:,-1:]
    return (cdf>cutoff).to(torch.int32).argmax(-1)


def branch_mask(prefix, size, depth, dtype):
    """Each lane sees a real prefix, then just its own sampled tokens incl. this one."""
    n = len(prefix)
    prefix_allowed = torch.arange(size, device=prefix.device)[None,:]<prefix[:,None]
    lanes = torch.arange(n, device=prefix.device)
    allowed = torch.cat([prefix_allowed,(lanes[:,None]==lanes[None,:]).repeat(1,depth+1)],1)
    return torch.zeros(allowed.shape,device=prefix.device,dtype=dtype).masked_fill_(
        ~allowed,torch.finfo(dtype).min)[None,None]


def branch_scores(net, cache, clean, prompt, response, main_logits, starts, positions, rng, *, suffix_only=False):
    """Pack alternatives at each depth into one causal-teacher call, appending to a private KV."""
    n = len(starts)
    where = lambda x: torch.as_tensor(x,device=clean.device,dtype=torch.long)
    prefix = where(starts)+prompt
    anchors = where([response[i] for i in starts])
    scores = main_logits.index_select(0,where(starts)).float()
    scores[:,MASK] = -torch.inf
    scores.scatter_(1,anchors[:,None],-torch.inf)
    token = draw(scores.softmax(-1),[rng.random() for _ in starts])
    active = token.ne(EOS)
    free = set(positions)
    steps = []
    depth_count = max(3-i%4 for i in starts)
    for depth in range(depth_count):
        # Position IDs reflect the original block, not the length of the packed cache.
        out = net(input_ids=token[None], position_ids=(prefix+depth)[None],
                  attention_mask=branch_mask(prefix,len(clean),depth,main_logits.dtype),
                  past_key_values=cache,use_cache=True)
        cache = out.past_key_values
        p = probability(out.logits[0])
        sites = [i+depth+1 for i in starts]
        fixed = where([response[i] if i<len(response) else 0 for i in sites])
        visible = where([int(i not in free) for i in sites]).bool()
        # The last suffix step uses p directly. Preserve the random stream.
        uniforms = [rng.random() for _ in starts]
        sampled = fixed if suffix_only and depth+1 == depth_count else draw(p, uniforms)
        new_token = torch.where(visible,fixed,sampled)
        evidence = p.gather(1,fixed[:,None])[:,0]
        steps.append((p,active,new_token,evidence,token))
        active = active & new_token.ne(EOS)
        token = new_token
    return steps


def assemble(response,positions,main,blocks,starts,steps,actual):
    """Rao-Blackwellize after the final observation; use importance weights before it."""
    dev = main.device
    idx = lambda x: torch.as_tensor(x,dtype=torch.long,device=dev)
    target = main.index_select(0,idx(positions))
    if not starts:
        return target,0,0
    by_position = {v:i for i,v in enumerate(positions)}
    flags = torch.stack([torch.stack((alive.float(),tok.float(),mass,prior.float()),1)
                         for _,alive,tok,mass,prior in steps]).cpu().tolist()
    # Sparse linear combination: token point masses and rows of teacher conditionals.
    coeff = [1.]*len(positions)
    points = []
    additions = [[] for _ in steps]
    holes = invalid = 0
    for start,last,opened,w,branches in blocks:
        hole = last>opened[0]
        if hole:
            holes += 1
        evidence = [i for i in range(opened[0]+1,last+1) if i not in opened]
        # When W rounds to one the path may still carry most of the posterior
        # after conditioning. Compute its mass as a product, not by subtraction.
        anchor = math.prod(actual[i] for i in opened if i<start+3)
        anchor *= math.prod(actual[i] for i in evidence)
        weights = []
        for j in branches:
            d = starts[j]
            mass = w/len(branches)
            for i in evidence:
                if i<d:
                    mass *= actual[i]
                else:
                    alive,_,q,_ = flags[i-d-1][j]
                    mass *= alive*q
            weights.append(mass)
        z = anchor+sum(weights)
        if not z:
            # Do not provide a guessed posterior when every path missed the evidence.
            invalid += 1
            for i in opened:
                coeff[by_position[i]]=0.
            continue
        for i in opened:
            row = by_position[i]
            coeff[row] = anchor/z if i>last else 0.
            if i<last and anchor:
                points.append((row,response[i],anchor/z))
            for j,mass in zip(branches,weights):
                if not mass:
                    continue
                d = starts[j]
                a = mass/z
                if i<last:
                    if i<d:
                        token=response[i]
                    elif i==d:
                        token=flags[0][j][3]
                    else:
                        token=flags[i-d-1][j][1]
                    points.append((row,int(token),a))
                elif i<=d:
                    coeff[row]+=a
                elif flags[i-d-1][j][0]:
                    additions[i-d-1].append((row,j,a))
    target.mul_(main.new_tensor(coeff)[:,None])
    for (probs,*_),items in zip(steps,additions):
        if items:
            rows,src,scale=zip(*items)
            target.index_add_(0,idx(rows),probs.index_select(0,idx(src))*main.new_tensor(scale)[:,None])
    if points:
        rows,tokens,values=zip(*points)
        target.view(-1).index_add_(0,idx(rows)*main.size(1)+idx(tokens),main.new_tensor(values))
    return target,holes,invalid


@torch.no_grad()
def teacher_targets(scorer, sample, student, method_config):
    if sample['teacher_weight_version'] != scorer.identity['sha256']:
        raise ValueError('Teacher version mismatch')
    arm=method_config['arm']
    if arm not in ('dense','suffix','visible'):
        raise ValueError('Unexpected visopd arm')
    rec=sample['reconstruction']
    response=rec.response
    end=response.index(EOS) if EOS in response else len(response)
    response=response[:end]
    positions=rec.supervised
    prompt=sample['prompt_ids']
    clean=torch.tensor([*prompt,*response],device=student.device,dtype=torch.long)
    offset=teacher_predictor_offsets(len(prompt),end,positions)
    start=time.monotonic()
    need_cache=arm!='dense'
    keep=torch.arange(len(prompt)-1,len(clean)-1,device=student.device)
    out=scorer.model(input_ids=clean[None],use_cache=need_cache,logits_to_keep=keep)
    logits=out.logits[0]
    main=probability(logits)
    actual=main.gather(1,clean[len(prompt):,None]).flatten().cpu().tolist()
    rng=random.Random(sample['loss_seed'])
    blocks,starts=(split_plan(response,positions,actual,arm,method_config['right_paths'],rng)
                   if need_cache else ([],[]))
    steps=branch_scores(scorer.model,out.past_key_values,clean,len(prompt),response,
                        logits,starts,positions,rng,suffix_only=(arm=='suffix')) if starts else []
    target,holes,invalid=assemble(response,positions,main,blocks,starts,steps,actual)
    if target.shape!=student.shape or not torch.isfinite(target).all():
        raise FloatingPointError('Bad teacher labels')
    scorer.seconds+=time.monotonic()-start
    scorer.attest()
    req=dict(weight_version=scorer.identity['sha256'],clean_ids_sha256=fingerprint([*prompt,*rec.response]),
             predictor_positions=offset,logits_shape=list(student.shape),logits_dtype=str(logits.dtype),
             visopd_arm=arm)
    stats={k:{'sum':v,'count':len(positions)} for k,v in {
        'visopd_branches':len(starts),'visopd_holes':holes,'visopd_invalid':invalid,
        'visopd_target_mass':float(target.sum())}.items()}
    return target,dict(teacher_request=req,components=stats)


def loss(scorer, sample, student, method_config):
    target,stats=teacher_targets(scorer,sample,student,method_config)
    return -(student.float().log_softmax(-1)*target).sum()/len(target), stats
