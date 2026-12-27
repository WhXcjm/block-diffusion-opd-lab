"""Shared trajectory reconstruction and training schedules."""
from dataclasses import dataclass
import math
from random import Random


@dataclass(frozen=True)
class Reconstruction:
    response: tuple[int, ...]
    noisy: tuple[int, ...]
    supervised: tuple[int, ...]
    state_steps: tuple[int, ...]


def sample_seed(round_number, sample_index, purpose, *, seed=10086):
    return seed+512*round_number+4*sample_index+purpose


def blocks(length, size=4):
    return tuple((start,min(start+size,length)) for start in range(0,length,size))


def reconstruct(response, reveal_steps, *, seed, mask_id=151669, eos_id=151645):
    response = tuple(response)
    if len(response) != len(reveal_steps) or any(not 1 <= step <= 4 for step in reveal_steps):
        raise ValueError('Every token must have a valid one-based reveal step')
    valid_end = response.index(eos_id) if eos_id in response else len(response)
    rng = Random(seed)
    noisy, supervised, states = list(response), [], []
    for start,end in blocks(len(response)):
        step = rng.choice(sorted(set(reveal_steps[start:end])))
        states.append(step)
        for position in range(start,end):
            if reveal_steps[position] >= step:
                noisy[position] = mask_id
                if position < valid_end:supervised.append(position)
    return Reconstruction(response,tuple(noisy),tuple(supervised),tuple(states))


def response_cap(round_number, config):
    if round_number < 1:raise ValueError('Rounds start at one')
    schedule = config['training']['response_length']
    progress = min(round_number/schedule['warmup_rounds'],1.0)
    return 4*round((schedule['min_tokens']+(schedule['max_tokens']-schedule['min_tokens'])*
                    (1-math.cos(math.pi*progress/2)))/4)


def learning_rate_multiplier(completed_updates, config):
    optim = config['training']['optimizer'];warmup = optim['warmup_updates']
    if completed_updates < 0:raise ValueError('Negative optimizer progress')
    if completed_updates < warmup:return completed_updates/warmup
    progress = min(1.,(completed_updates-warmup)/(config['training']['total_updates']-warmup))
    floor = optim['min_learning_rate']/optim['learning_rate']
    return floor+(1-floor)*0.5*(1+math.cos(math.pi*progress))


def training_layout(prompt_length, response_length, *, dtype, device):
    import torch
    clean_length = prompt_length+response_length
    length = clean_length+response_length
    allowed = torch.zeros((length,length),dtype=torch.bool,device=device)
    for start,end in blocks(prompt_length):allowed[start:end,:end] = True
    for start,end in blocks(response_length):
        allowed[prompt_length+start:prompt_length+end,:prompt_length+end] = True
        rows = slice(clean_length+start,clean_length+end)
        allowed[rows,:prompt_length+start] = True
        allowed[rows,rows] = True
    mask = torch.full((length,length),torch.finfo(dtype).min,dtype=dtype,device=device)
    mask.masked_fill_(allowed,0)
    positions = torch.cat((torch.arange(clean_length,device=device),
                           torch.arange(prompt_length,clean_length,device=device)))
    return mask[None,None],positions[None]


def kl_terms(target, prediction):
    import torch
    finite = target.isfinite()
    return target.exp()*(torch.where(finite,target,0)-torch.where(finite,prediction,0))
