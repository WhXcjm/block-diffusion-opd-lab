"""Top-k forward KL plus prefix-aligned, low-entropy skewed reverse KL."""
import math

import torch

from .common import kl_terms


def loss(student_logits, teacher_logits, *, left_complete, entropy_threshold=0.8,
         reverse_skew_alpha=0.05, reverse_weight=1.0, forward_weight=1.0, top_k=16,
         chunk_size=256):
    n_tokens = student_logits.shape[0]
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("Teacher/student supervision geometry mismatch")
    if left_complete.shape != (n_tokens,):
        raise ValueError("Prefix alignment must have one value per supervised token")
    if not n_tokens:
        return student_logits.new_empty((0,), dtype=torch.float32), {}

    student = student_logits.float().log_softmax(-1)
    k = min(top_k, student.shape[-1])
    entropies, teacher_top, teacher_indices = [], [], []
    with torch.no_grad():
        for start in range(0, n_tokens, chunk_size):
            t_logp = teacher_logits[start:start + chunk_size].detach().float().log_softmax(-1)
            finite = t_logp.isfinite()
            entropies.append(-(t_logp.exp() * torch.where(finite, t_logp, 0.0)).sum(-1))
            top_c, idx_c = t_logp.topk(k, dim=-1)
            teacher_top.append(top_c)
            teacher_indices.append(idx_c)
        entropy = torch.cat(entropies)
        top = torch.cat(teacher_top)
        indices = torch.cat(teacher_indices)

    forward = kl_terms(top, student.gather(-1, indices)).sum(-1)
    lc = left_complete.to(device=student.device, dtype=torch.bool)
    low_entropy = entropy <= entropy_threshold
    rkl_gate = lc & low_entropy
    reverse = student.new_zeros(n_tokens)
    if rkl_gate.any():
        sel_idx = rkl_gate.nonzero(as_tuple=False).squeeze(-1)
        log_teacher_weight = math.log(1.0 - reverse_skew_alpha)
        log_student_weight = math.log(reverse_skew_alpha)
        reverse_chunks = []
        for cs in range(0, sel_idx.numel(), chunk_size):
            idx_c = sel_idx[cs:cs + chunk_size]
            s_c = student.index_select(0, idx_c)
            with torch.no_grad():
                t_c = teacher_logits.index_select(0, idx_c).detach().float().log_softmax(-1)
                a = t_c + log_teacher_weight
                b = s_c.detach() + log_student_weight
                m = torch.maximum(a, b)
                log_q = m + torch.log1p(torch.exp(torch.minimum(a, b) - m))
            reverse_chunks.append(kl_terms(s_c, log_q).sum(-1))
        reverse = reverse.scatter(0, sel_idx, torch.cat(reverse_chunks))

    total = forward_weight * forward + reverse_weight * reverse
    return total, {
        'teacher_entropy_nats': entropy,
        'teacher_topk_mass': top.exp().sum(-1),
        'left_complete': lc.float(),
        'entropy_gate': low_entropy.float(),
        'reverse_gate': rkl_gate.float(),
        'reverse_loss': (reverse_weight * reverse).detach(),
        'forward_loss': (forward_weight * forward).detach(),
    }
