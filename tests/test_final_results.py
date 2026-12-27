import copy
import json
from pathlib import Path
import tempfile
import unittest

from opd.config import TASK_COUNTS
from opd.evaluation.records import EvaluationRecords, IDENTITY_KEYS
from opd.evaluation.results import verified_result, publish_suite


class FinalResultTests(unittest.TestCase):
    def fixture(self, directory):
        names = list(TASK_COUNTS)
        experiment = {'evaluation': {'tasks': names},
                      'task_configs': {name: {'doc_count': 2, 'max_new_tokens': 4096} for name in names}}
        results = {}
        for name in names:
            identity = {key: key+'_fixture' for key in IDENTITY_KEYS}; identity['data'] = name
            requests = [{'doc_id': i, 'prompt_ids': [i+10], 'generation': {'max_gen_toks': 4096}} for i in range(2)]
            root = Path(directory)/name
            store = EvaluationRecords(root, identity, requests, task=name, expected_count=2)
            for i in range(2):
                store.save({'doc_id': i, 'identity': identity, 'prompt_ids': [i+10], 'token_ids': [3, 151645],
                    'raw_token_ids': [3, 151645], 'output_text': 'synthetic fixture', 'extracted_answer': '3',
                    'correct': bool(i), 'valid_final_answer': True, 'generated_tokens': 2,
                    'weight_version': identity['weights'], 'finish_reason': 'eos', 'elapsed_seconds': .1,
                    'actual_request': {'max_tokens': 4096, 'do_sample': False, 'temperature': 0.0,
                        'top_p': 1.0, 'top_k': 0, 'n': 1, 'ignore_eos': False, 'stop': None}})
            store.summarize(generation_seconds=1, allocated_npu_seconds=16); results[name] = root
        return experiment, results

    def test_all_six_same_weight_and_recomputable_equal_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment, results = self.fixture(directory)
            suite = publish_suite(Path(directory)/'final.json', results, experiment,
                                  method='fixture', round_number=483, weight_version='weights_fixture')
            self.assertEqual(suite['equal_weight_accuracy'], .5); self.assertEqual(len(suite['tasks']), 6)
            with self.assertRaises(ValueError):
                publish_suite(Path(directory)/'missing.json', {k:v for k,v in results.items() if k!='gpqa_diamond'},
                              experiment, method='fixture', round_number=483, weight_version='weights_fixture')
            with self.assertRaisesRegex(ValueError, 'weight'):
                verified_result(results['gsm8k'], experiment, expected_weight='different')

    def test_prompt_change_and_summary_change_reject_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment, results = self.fixture(directory); root = results['gsm8k']
            summary = json.loads((root/'summary.json').read_text()); summary['accuracy'] = 1.0
            (root/'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'summary'): verified_result(root, experiment)
            path = root/'doc-00000.json'; row = json.loads(path.read_text()); row['prompt_ids'] = [999]
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'identity'): verified_result(root, experiment)


if __name__ == '__main__': unittest.main()
