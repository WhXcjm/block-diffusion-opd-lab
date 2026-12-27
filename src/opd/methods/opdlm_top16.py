"""Top-16 forward KL retaining full-vocabulary teacher probability mass."""
from .common import kl_terms


def loss(student_logits, teacher_logits):
    student = student_logits.float().log_softmax(-1)
    teacher = teacher_logits.detach().float().log_softmax(-1)
    top,indices = teacher.topk(min(16,teacher.shape[-1]),dim=-1)
    return kl_terms(top,student.gather(-1,indices)).sum(-1)
