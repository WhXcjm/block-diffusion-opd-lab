import importlib.util
from pathlib import Path
import unittest
from opd.config import load
from opd.methods.common import learning_rate_multiplier,reconstruct,response_cap,training_layout
from opd.methods.sft import reconstruct as sft_reconstruct


class ScheduleTests(unittest.TestCase):
    def test_optimizer_progress_and_response_schedule(self):
        config=load(Path(__file__).parents[1]/'configs/experiment.yaml')
        self.assertEqual(learning_rate_multiplier(0,config),0)
        self.assertEqual(learning_rate_multiplier(1,config),1/80)
        self.assertEqual(learning_rate_multiplier(80,config),1)
        self.assertAlmostEqual(learning_rate_multiplier(7728,config),0.1)
        self.assertEqual(response_cap(1,config),100)
        self.assertEqual(response_cap(100,config),4000)
        self.assertEqual(response_cap(483,config),4000)

    def test_reconstruction_excludes_eos_and_uses_one_state_per_block(self):
        result=reconstruct([10,11,12,13,14,151645,15,16],[1,2,2,4,1,2,3,4],seed=10086)
        self.assertEqual(len(result.state_steps),2)
        self.assertTrue(all(p<5 and result.noisy[p]==151669 for p in result.supervised))
        for p in result.supervised:self.assertGreaterEqual([1,2,2,4,1,2,3,4][p],result.state_steps[p//4])
        labels=sft_reconstruct([10,11,151645,12],max_tokens=16,seed=10086)
        self.assertEqual(labels.response,(10,11))
        self.assertTrue(labels.supervised)


@unittest.skipUnless(importlib.util.find_spec('torch'),'Loss checks require the pinned Torch runtime')
class ObjectiveTests(unittest.TestCase):
    def test_top16_keeps_full_vocabulary_mass_in_gradient(self):
        import torch
        from opd.methods.opdlm_top16 import loss
        logits=torch.zeros((1,32),requires_grad=True)
        value=loss(logits,torch.zeros_like(logits)).mean();value.backward()
        self.assertAlmostEqual(value.item(),0)
        self.assertTrue(torch.allclose(logits.grad.abs(),torch.full_like(logits,1/64),atol=1e-8))
        self.assertAlmostEqual(logits.grad.sum().item(),0)

    def test_eopd_reverse_gate_requires_complete_left_prefix_and_low_entropy(self):
        import torch
        from opd.methods.eopdlm import loss
        from opd.methods.opdlm_top16 import loss as forward_loss

        student = torch.tensor([[0., 1., -1., 0.]] * 4)
        teacher = torch.tensor([[2., 0., -1., -2.], [0., 0., 0., 0.]] * 2)
        left_complete = torch.tensor([True, True, False, False])
        values, metrics = loss(student, teacher, left_complete=left_complete)
        self.assertEqual(metrics['left_complete'].tolist(), [1., 1., 0., 0.])
        self.assertEqual(metrics['entropy_gate'].tolist(), [1., 0., 1., 0.])
        self.assertEqual(metrics['reverse_gate'].tolist(), [1., 0., 0., 0.])
        expected_forward = forward_loss(student, teacher)
        torch.testing.assert_close(metrics['forward_loss'], expected_forward)
        torch.testing.assert_close(values[1:], expected_forward[1:])
        self.assertGreater(values[0].item(), expected_forward[0].item())
        _, boundary = loss(student[:1], teacher[:1], left_complete=left_complete[:1],
                           entropy_threshold=metrics['teacher_entropy_nats'][0].item())
        self.assertEqual(boundary['reverse_gate'].item(), 1.)

    def test_eopd_analytic_reverse_gradient_matches_skew_jsd(self):
        import torch
        from opd.methods.eopdlm import loss

        student = torch.tensor([[0.2, -0.4, 1.3, 0.3]], requires_grad=True)
        teacher = torch.tensor([[3., 0., -1., -2.]], requires_grad=True)
        alpha = 0.05
        values, metrics = loss(student, teacher, left_complete=torch.tensor([True]),
                               reverse_skew_alpha=alpha, forward_weight=0.0)
        values.sum().backward()
        p_teacher = teacher.detach().double().softmax(-1)
        logits = student.detach().double()
        p_student = logits.softmax(-1)
        log_ratio = p_student.log() - ((1 - alpha) * p_teacher + alpha * p_student).log()
        expected_reverse = (p_student * log_ratio).sum(-1, keepdim=True)
        expected_grad = p_student * (log_ratio - expected_reverse)
        torch.testing.assert_close(metrics['reverse_loss'], expected_reverse.flatten().float())
        torch.testing.assert_close(student.grad, expected_grad.float(), atol=1e-6, rtol=1e-5)
        self.assertIsNone(teacher.grad)

        def skew_jsd_over_alpha(z):
            p = z.softmax(-1)
            log_q = ((1 - alpha) * p_teacher + alpha * p).log()
            return ((1 - alpha) / alpha * (p_teacher * (p_teacher.log() - log_q)).sum()
                    + (p * (p.log() - log_q)).sum())

        step = 1e-4
        finite_diff = torch.stack([
            (skew_jsd_over_alpha(logits + step * direction)
             - skew_jsd_over_alpha(logits - step * direction)) / (2 * step)
            for direction in torch.eye(logits.shape[-1], dtype=logits.dtype)
        ])
        torch.testing.assert_close(student.grad.flatten(), finite_diff.float(), atol=1e-6, rtol=1e-5)

    def test_eopd_loss_and_gradient_vanish_at_teacher_match(self):
        import torch
        from opd.methods.eopdlm import loss

        teacher = torch.tensor([[3., 0., -1., -2.]])
        student = teacher.clone().requires_grad_()
        values, metrics = loss(student, teacher, left_complete=torch.tensor([True]))
        values.sum().backward()
        self.assertEqual(metrics['reverse_gate'].item(), 1.)
        self.assertGreaterEqual(metrics['reverse_loss'].item(), -1e-7)
        torch.testing.assert_close(values, torch.zeros_like(values), atol=1e-7, rtol=0.)
        torch.testing.assert_close(student.grad, torch.zeros_like(student), atol=1e-7, rtol=0.)

    def test_eopd_teacher_chunking_preserves_values_metrics_and_gradients(self):
        import torch
        from opd.methods.eopdlm import loss

        student = torch.zeros((3, 20), requires_grad=True)
        teacher = torch.full((3, 20), -6.)
        teacher[:, 0] = 2.
        lc = torch.tensor([True, False, True])
        values, metrics = loss(student, teacher, left_complete=lc)
        chunked, chunked_metrics = loss(student, teacher, left_complete=lc, chunk_size=1)
        self.assertTrue((metrics['teacher_topk_mass'] < 1).all())
        torch.testing.assert_close(chunked, values)
        self.assertEqual(chunked_metrics.keys(), metrics.keys())
        for key in metrics:
            torch.testing.assert_close(chunked_metrics[key], metrics[key])
        torch.testing.assert_close(torch.autograd.grad(chunked.sum(), student)[0],
                                   torch.autograd.grad(values.sum(), student)[0])

    def test_eopd_extreme_teacher_tail_has_bounded_reverse_loss_and_gradient(self):
        import math
        import torch
        from opd.methods.eopdlm import loss

        student = torch.tensor([[0., 3., 1., 1.]], requires_grad=True)
        teacher = torch.tensor([[0., -100., -100., -100.]])
        values, metrics = loss(student, teacher, left_complete=torch.tensor([True]))
        values.sum().backward()
        self.assertGreaterEqual(values.item(), 0.)
        self.assertGreater(metrics['reverse_loss'].item(), 0.)
        self.assertLessEqual(metrics['reverse_loss'].item(), math.log(1 / 0.05))
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertLess(student.grad.norm().item(), 2.)

    def test_eopd_loss_checks_geometry_and_handles_empty_supervision(self):
        import torch
        from opd.methods.eopdlm import loss

        empty = torch.empty((0, 4))
        lc = torch.empty(0, dtype=torch.bool)
        values, metrics = loss(empty, empty, left_complete=lc)
        self.assertEqual(values.shape, (0,))
        self.assertEqual(metrics, {})
        with self.assertRaisesRegex(ValueError, 'geometry'):
            loss(empty, torch.empty((1, 4)), left_complete=lc)
        with self.assertRaisesRegex(ValueError, 'Prefix alignment'):
            loss(empty, empty, left_complete=torch.empty((0, 1)))

    def test_future_candidate_correction_keeps_untouched_mass(self):
        import torch
        from opd.methods.dopd_top16 import future_target
        result=future_target(torch.zeros(4).log_softmax(-1),torch.tensor([1]),torch.tensor([4.]).log(),torch.tensor(0.))
        self.assertTrue(torch.allclose(result.exp(),torch.tensor([.2,.4,.2,.2]),atol=1e-7))

    def test_training_attention_and_positions_follow_response_blocks(self):
        import torch
        mask,positions=training_layout(5,5,dtype=torch.bfloat16,device='cpu')
        allowed=mask[0,0]==0
        self.assertEqual(allowed[0].nonzero().flatten().tolist(),[0,1,2,3])
        self.assertEqual(allowed[10].nonzero().flatten().tolist(),[0,1,2,3,4,10,11,12,13])
        self.assertEqual(allowed[14].nonzero().flatten().tolist(),list(range(9))+[14])
        self.assertEqual(positions[0].tolist(),list(range(10))+list(range(5,10)))


if __name__=='__main__':unittest.main()
