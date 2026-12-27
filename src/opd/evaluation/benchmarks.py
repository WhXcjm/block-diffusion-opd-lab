"""Immutable full benchmark manifests; no model or network access is needed."""
import csv
import hashlib
import io
import json
from pathlib import Path
import random

from opd.checkpoint import atomic_text
from opd.config import TASK_COUNTS, fingerprint
from opd.data import file_sha256

CHOICE_TASKS = {'mmlu', 'mmlu_pro', 'gpqa_diamond'}
SUPPORTED = CHOICE_TASKS | {'math500', 'aime25'}


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Benchmark text must be a nonempty string')
    return value


def normalize_rows(task, rows, *, choice_seed=None):
    """Keep source order; omit solutions/rationales from generation documents."""
    if task not in SUPPORTED:
        raise ValueError('Unsupported benchmark: ' + task)
    if task == 'gpqa_diamond' and choice_seed != 0:
        raise ValueError('GPQA option permutation requires the frozen seed 0')
    rng = random.Random(choice_seed)
    docs = []
    for index, row in enumerate(rows):
        source_id = row.get('question_id', row.get('unique_id', row.get('id', index)))
        doc = {'doc_id': index, 'source_id': source_id, 'source_row_sha256': fingerprint(row)}
        if task == 'mmlu':
            question, choices, answer = row['question'], row['choices'], row['answer']
            doc['category'] = row['subject']
        elif task == 'mmlu_pro':
            question, choices, answer = row['question'], row['options'], row['answer_index']
            doc['category'] = row['category']
            if type(answer) is not int or not 0 <= answer < 10 or row['answer'] != chr(65 + answer):
                raise ValueError('MMLU-Pro answer letter and index disagree')
        elif task == 'gpqa_diamond':
            def clean(value):
                return _text(value).strip().replace(' [title]', '. ').replace('  ', ' ')
            question = clean(row['Question'])
            choices = [clean(row[f'Incorrect Answer {i}']) for i in [1, 2, 3]] + [clean(row['Correct Answer'])]
            # Shuffle indices rather than recover the answer with list.index;
            # duplicated answer text must never silently change the gold label.
            order = list(range(4)); rng.shuffle(order)
            choices = [choices[i] for i in order]; answer = order.index(3)
            doc['choice_source_indices'] = order
            doc['category'] = row.get('Subdomain', row.get('High-level domain', ''))
        else:
            doc['question'] = _text(row['problem'])
            value = row['answer']
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ValueError('Unsupported benchmark gold answer type')
            doc['gold'] = _text(str(value))
            doc['category'] = row.get('subject', '')
            docs.append(doc)
            continue
        if not isinstance(choices, list) or not 2 <= len(choices) <= (10 if task == 'mmlu_pro' else 4):
            raise ValueError('Invalid choice count')
        if task != 'mmlu_pro' and len(choices) != 4:
            raise ValueError('MMLU/GPQA must have four options')
        if type(answer) is not int or not 0 <= answer < len(choices):
            raise ValueError('Gold answer is outside the choices')
        doc.update(question=_text(question), choices=[_text(v) for v in choices], gold=chr(65 + answer))
        docs.append(doc)
    if len({fingerprint(d['source_id']) for d in docs}) != len(docs):
        raise ValueError('Source question IDs are not unique')
    return docs


def _raw_rows(path):
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    text = path.read_text(encoding='utf-8-sig')
    if path.suffix == '.csv':
        return list(csv.DictReader(io.StringIO(text)))
    # JSONL uses LF separators. str.splitlines() also splits U+2028/U+2029
    # inside valid JSON string values in the original benchmark questions.
    return [json.loads(line) for line in text.split('\n') if line.strip()]


def verified_source(root, task_config):
    spec = task_config['dataset']
    filename = spec['local_file']
    if Path(filename).name != filename:
        raise ValueError('Raw benchmark file must be local to its dataset directory')
    path = Path(root) / filename
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if spec.get('sha256') and digest != spec['sha256']:
        raise ValueError('Benchmark source SHA256 differs from the frozen revision')
    if spec.get('git_blob'):
        blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
        if blob != spec['git_blob']:
            raise ValueError('Benchmark Git blob differs from the frozen revision')
    if not spec.get('sha256') and not spec.get('git_blob'):
        raise ValueError('An upstream content digest is required')
    return path, {'repository': spec['repository'], 'revision': spec['revision'],
                  'source_file': spec['source_file'], 'split': task_config['split'],
                  'sha256': digest, 'bytes': len(raw)}


def prepare_manifest(root, task_config):
    root = Path(root); task = task_config['name']
    path, source = verified_source(root, task_config)
    docs = normalize_rows(task, _raw_rows(path), choice_seed=task_config.get('choice_seed'))
    if len(docs) != TASK_COUNTS[task] or len(docs) != task_config['doc_count']:
        raise ValueError('Full benchmark question count differs from the contract')
    payload = ''.join(json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n' for d in docs)
    manifest = {'schema_version': 1, 'task': task, 'source': source, 'doc_count': len(docs),
                'doc_ids': list(range(len(docs))), 'documents_file': 'questions.jsonl',
                'documents_sha256': hashlib.sha256(payload.encode()).hexdigest(),
                'normalizer_sha256': file_sha256(__file__), 'choice_seed': task_config.get('choice_seed')}
    manifest['manifest_sha256'] = fingerprint(manifest)
    values = [('questions.jsonl', payload), ('manifest.json', json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + '\n')]
    # A crash between documents and manifest is safely repeatable. Existing
    # published content is never replaced with a different question order.
    for name, text in values:
        target = root / name
        if target.exists():
            if target.read_text(encoding='utf8') != text:
                raise ValueError('Refusing to replace a frozen benchmark artifact: ' + name)
        else:
            atomic_text(target, text)
    return manifest


def load_manifest(root, task_config):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    if fingerprint({k: v for k, v in manifest.items() if k != 'manifest_sha256'}) != manifest['manifest_sha256']:
        raise ValueError('Benchmark manifest content seal changed')
    _, source = verified_source(root, task_config)
    task = task_config['name']; count = TASK_COUNTS[task]
    if (manifest['schema_version'] != 1 or manifest['task'] != task or manifest['source'] != source
            or manifest['doc_count'] != count or task_config['doc_count'] != count
            or manifest['doc_ids'] != list(range(count)) or manifest['documents_file'] != 'questions.jsonl'
            or manifest['choice_seed'] != task_config.get('choice_seed')
            or manifest['normalizer_sha256'] != file_sha256(__file__)):
        raise ValueError('Benchmark manifest does not match the fixed task definition')
    path = root / 'questions.jsonl'
    if file_sha256(path) != manifest['documents_sha256']:
        raise ValueError('Normalized question contents changed')
    docs = [json.loads(line) for line in path.read_text(encoding='utf8').split('\n') if line]
    if [d['doc_id'] for d in docs] != manifest['doc_ids']:
        raise ValueError('Question IDs are not the complete ordered manifest')
    return docs, manifest
