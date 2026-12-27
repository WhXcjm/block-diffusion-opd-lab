"""Future-aware candidate correction with a full-vocabulary normalizer."""
import torch
from .opdlm_top16 import loss


def candidate_ids(teacher_log_probs, student_log_probs, actual_token):
    k = min(16,teacher_log_probs.shape[-1])
    return torch.cat((teacher_log_probs.topk(k).indices,student_log_probs.topk(k).indices)).unique(),actual_token


def future_target(teacher_log_probs, ids, suffix_log_likelihoods, reference_log_likelihood):
    correction = 0.5*(suffix_log_likelihoods.float()-reference_log_likelihood.float())
    supported = torch.isfinite(correction) & torch.isfinite(teacher_log_probs[ids])
    adjusted = teacher_log_probs.detach().float().clone()
    adjusted[ids[supported]] += correction[supported]
    return adjusted.log_softmax(-1)
