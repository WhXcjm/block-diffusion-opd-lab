import unittest
from opd.training_metrics import aggregate_training_samples, teacher_counter_metrics


class TrainingMetricTests(unittest.TestCase):
    def test_disjoint_teacher_candidates_are_not_halved_as_tp_duplicates(self):
        rows=[]
        for branch in [2,3]:
            rows.append({key:4+branch for key in ['forward_calls','input_token_positions','projected_rows','cache_forward_calls']}
                        | {'branch_'+key:branch for key in ['forward_calls','input_token_positions','projected_rows','cache_forward_calls']})
        metrics=teacher_counter_metrics(rows,tensor_parallel=2)
        self.assertEqual(metrics['teacher/forward_calls_all_ranks'],13)
        self.assertEqual(metrics['teacher/forward_calls_unique_inputs'],9)
        self.assertEqual(metrics['teacher/branch_forward_calls_all_ranks'],5)
        rows[1]['forward_calls']+=1
        with self.assertRaises(ValueError):teacher_counter_metrics(rows,tensor_parallel=2)

    def test_component_means_keep_token_and_sample_denominators_separate(self):
        rows=[{'sample_index':1,'supervised_tokens':3,'sample_loss':0.0,
               'components':{'entropy_gate':{'sum':0,'count':3},'forward_loss':{'sum':0.,'count':3}}},
              {'sample_index':0,'supervised_tokens':1,'sample_loss':10.0,
               'components':{'entropy_gate':{'sum':1,'count':1},'forward_loss':{'sum':10.,'count':1}}}]
        total,ordered=aggregate_training_samples(rows,2)
        self.assertEqual([r['sample_index'] for r in ordered],[0,1])
        self.assertEqual(total['sample_mean_loss'],5.)
        self.assertEqual(total['forward_loss_sum'],10.)
        self.assertEqual(total['forward_loss_token_mean'],2.5)
        self.assertEqual(total['forward_loss_sample_mean'],5.)
        self.assertEqual(total['entropy_gate_sum'],1)
        self.assertEqual(total['entropy_gate_count'],4)
        self.assertEqual(total['entropy_gate_token_mean'],.25)
        rows[1]['components']['forward_loss']['count']=3
        with self.assertRaises(ValueError):aggregate_training_samples(rows,2)

    def test_visopd_tp_replicas_count_as_one_teacher_input(self):
        row = {k: 7 for k in ('forward_calls', 'cache_forward_calls', 'input_token_positions', 'projected_rows')}
        row.update({'branch_' + key: 3 for key in row})
        metrics = teacher_counter_metrics([row, row], tensor_parallel=2, replicated_branches=True)
        self.assertEqual(metrics['teacher/forward_calls_all_ranks'], 14)
        self.assertEqual(metrics['teacher/forward_calls_unique_inputs'], 7)
        self.assertEqual(metrics['teacher/branch_forward_calls_all_ranks'], 6)


if __name__=='__main__':unittest.main()
