"""Frozen label masking and cross entropy, excluding EOS supervision."""
from random import Random
from .common import Reconstruction, blocks


def reconstruct(labels, *, max_tokens, seed, eos_id=151645, mask_id=151669):
    response = tuple(labels[:max_tokens])
    if eos_id in response:response=response[:response.index(eos_id)]
    noisy,supervised,rng = list(response),[],Random(seed)
    for start,end in blocks(len(response)):
        positions = rng.sample(range(start,end),rng.randint(1,end-start))
        supervised.extend(positions)
        for position in positions:noisy[position] = mask_id
    return Reconstruction(response,tuple(noisy),tuple(sorted(supervised)),())


def loss(student_logits, labels):
    import torch.nn.functional as F
    return F.cross_entropy(student_logits.float(),labels,reduction='none')
