import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from opd.evaluation.benchmarks import load_manifest, normalize_rows, prepare_manifest
from opd.evaluation.tasks import question_text


class BenchmarkTests(unittest.TestCase):
    def test_choice_gold_order_and_no_rationale_in_prompt(self):
        rows = [{'question_id': 17, 'question': 'Q', 'options': ['one', 'two', 'three'],
                 'answer_index': 2, 'answer': 'C', 'category': 'logic', 'cot_content': 'SECRET GOLD REASON'}]
        doc = normalize_rows('mmlu_pro', rows)[0]
        self.assertEqual((doc['doc_id'], doc['source_id'], doc['gold']), (0, 17, 'C'))
        self.assertEqual(doc['choices'], rows[0]['options'])
        self.assertNotIn('SECRET', question_text('mmlu_pro', doc))
        rows[0]['answer'] = 'B'
        with self.assertRaisesRegex(ValueError, 'disagree'): normalize_rows('mmlu_pro', rows)

    def test_gpqa_permutation_stable_and_correct_even_with_equal_text(self):
        row = {'Question': 'Q', 'Incorrect Answer 1': 'same', 'Incorrect Answer 2': 'B',
               'Incorrect Answer 3': 'C', 'Correct Answer': 'same'}
        docs = normalize_rows('gpqa_diamond', [row, row], choice_seed=0)
        self.assertEqual(docs, normalize_rows('gpqa_diamond', [row, row], choice_seed=0))
        for doc in docs:
            self.assertEqual(doc['choice_source_indices'][ord(doc['gold'])-65], 3)
        with self.assertRaises(ValueError): normalize_rows('gpqa_diamond', [row], choice_seed=1)

    def test_identity_content_and_full_count_fail_closed(self):
        rows = [{'problem': 'Problem\u2028with\u2029separators ' + str(i), 'answer': i, 'id': 'item-' + str(i)} for i in range(30)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = ''.join(json.dumps(r)+'\n' for r in rows).encode()
            (root/'source.jsonl').write_bytes(raw)
            config = {'name': 'aime25', 'split': 'test', 'doc_count': 30, 'dataset': {
                'repository': 'fixture', 'revision': 'fixed', 'source_file': 'test.jsonl',
                'local_file': 'source.jsonl', 'sha256': hashlib.sha256(raw).hexdigest()}}
            manifest = prepare_manifest(root, config)
            self.assertEqual(prepare_manifest(root, config), manifest)
            docs, loaded = load_manifest(root, config)
            self.assertEqual(loaded, manifest); self.assertEqual([d['doc_id'] for d in docs], list(range(30)))
            self.assertEqual(docs[0]['question'], rows[0]['problem'])
            altered = copy.deepcopy(config); altered['dataset']['revision'] = 'different'
            with self.assertRaisesRegex(ValueError, 'definition'): load_manifest(root, altered)
            (root/'questions.jsonl').write_text('{}\n')
            with self.assertRaisesRegex(ValueError, 'contents changed'): load_manifest(root, config)
            with self.assertRaisesRegex(ValueError, 'Refusing'): prepare_manifest(root, config)
            (root/'source.jsonl').write_bytes(raw+b'\n')
            with self.assertRaisesRegex(ValueError, 'SHA256'): load_manifest(root, config)

    def test_duplicate_source_and_invalid_labels_are_rejected(self):
        math = [{'problem': 'Q', 'answer': '1', 'id': 'same'}] * 2
        with self.assertRaisesRegex(ValueError, 'unique'): normalize_rows('aime25', math)
        row = {'question': 'Q', 'choices': ['a', 'b', 'c', 'd'], 'answer': 4, 'subject': 'logic'}
        with self.assertRaisesRegex(ValueError, 'outside'): normalize_rows('mmlu', [row])


if __name__ == '__main__': unittest.main()
