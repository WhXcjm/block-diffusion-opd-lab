"""Six generated-answer tasks through the pinned harness Task/Instance APIs."""
from functools import lru_cache
import importlib.util
from importlib.metadata import version
from pathlib import Path
import re
import subprocess
import sys

from opd.config import context_request, fingerprint
from opd.data import file_sha256
from opd.evaluation.benchmarks import CHOICE_TASKS, load_manifest
from opd.evaluation.harness import HARNESS_COMMIT


@lru_cache(maxsize=1)
def _reference(root):
    root = Path(root).resolve()
    actual = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != HARNESS_COMMIT:
        raise ValueError('Harness revision differs from the fixed protocol')
    sys.path.insert(0, str(root))
    import lm_eval
    if not Path(lm_eval.__file__).resolve().is_relative_to(root):
        raise RuntimeError('Imported a different harness checkout')
    script = root / 'scripts/dopd_eval.py'
    spec = importlib.util.spec_from_file_location('_opd_pinned_benchmark_protocol', script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


PROMPT_VERSION = 'opdlm_v2'
SCORER_VERSION = 'opdlm_official_v1'
CHOICE_SUFFIX = 'Please show your choice in the answer field with only the choice letter, e.g., "answer": "C".'
MATH_SUFFIX = r'Please reason step by step, and put your final answer within \boxed{}.'


def question_text(task, doc):
    if task not in CHOICE_TASKS:
        return doc['question'] + '\n' + MATH_SUFFIX
    choices = '\n'.join(f'{chr(65+i)}. {choice}' for i, choice in enumerate(doc['choices']))
    body = (f"Question: {doc['question']}\n\nChoices:\n{choices}" if task == 'gpqa_diamond'
            else f"{doc['question']}\n{choices}")
    return body + '\n' + CHOICE_SUFFIX


def render_prompt(task, doc, tokenizer):
    text = tokenizer.apply_chat_template([{'role':'user','content':question_text(task, doc)}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return text, tokenizer.encode(text, add_special_tokens=False)


def choice_result(text, doc, reference=None, extractor=None):
    letters = ''.join(chr(65+i) for i in range(len(doc['choices']))).upper()
    L = f'[{letters}{letters.lower()}]'
    patterns = [
        ('boxed', rf'\\boxed\{{\s*(?:\\text(?:bf|rm|sf|tt|it)?\s*\{{)?\s*({L})'),
        ('answer_kv', rf"(?i)\banswer\b[\s\*\"'\)\]]*[:=][\s\*\"'\$\(]*({L})"),
        ('answer_is', rf"(?i)\banswer\b[\s\*\"']*\bis\b[\s\*\"'\$\(\:\.]*"
                      rf"(?:option|choice|letter)?[\s\*\"'\$\(\:\.]*({L})\b"),
        ('bare_letter', rf'\b([{letters}])\b'),
    ]
    answer, branch = '[invalid]', 'invalid'
    for name, pattern in patterns:
        matches = re.findall(pattern, (text or '').strip())
        if matches:
            answer, branch = matches[-1].upper(), name
            break
    valid = answer != '[invalid]'
    correct = valid and str(answer).strip().strip('()').upper() == str(doc['gold']).strip().strip('()').upper()
    return dict(extracted_answer=answer, valid_final_answer=valid, correct=correct,
                extraction_branch=branch, last_box=None)


def math_result(text, gold):
    from math_verify import parse as mv_parse, verify as mv_verify, LatexExtractionConfig, ExprExtractionConfig
    answer = 'Can not extract the answer!'
    try:
        result = mv_parse(text, extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])
        if result: answer = str(result[1] if len(result)>1 else result[0])
    except Exception:
        pass
    correct = False
    try:
        target = mv_parse('\\boxed{' + str(gold) + '}', extraction_config=[LatexExtractionConfig()])
        pred = mv_parse('\\boxed{' + str(answer) + '}', extraction_config=[LatexExtractionConfig()])
        correct = bool(mv_verify(target, pred))
    except Exception:
        pass
    valid = answer != 'Can not extract the answer!'
    return dict(extracted_answer=answer, valid_final_answer=valid, correct=correct,
                extraction_branch='math_verify' if valid else 'invalid', last_box=None)


def benchmark_task(task_name, harness_root, data_root, tokenizer, experiment, *, doc_ids=None):
    """Return actual harness requests and full immutable protocol identity."""
    task_config = experiment['task_configs'][task_name]
    reference = _reference(harness_root)
    if task_name == 'gsm8k':
        data_file = Path(data_root)/'gsm8k/test.raw.jsonl'
        docs, manifest = reference.read_full_test(data_file, None)
        data_identity = {'sha256':file_sha256(data_file), 'revision':manifest['source_revision'], 'split':'test'}
    else:
        docs, manifest = load_manifest(Path(data_root)/task_name, task_config)
        data_identity = dict(manifest['source'], manifest_sha256=manifest['manifest_sha256'],
                             documents_sha256=manifest['documents_sha256'])
    if len(docs) != task_config['doc_count']: raise ValueError('Frozen document count changed')
    from lm_eval.api.task import Task
    from lm_eval.config.task import TaskConfig
    from lm_eval.api.instance import Instance
    from lm_eval.api.metrics import mean
    if doc_ids is None:
        doc_ids = list(range(len(docs)))
    if (not doc_ids or len(set(doc_ids)) != len(doc_ids)
            or any(type(i) is not int or not 0 <= i < len(docs) for i in doc_ids)):
        raise ValueError('Invalid benchmark question subset')
    doc_ids = sorted(doc_ids)
    budget = task_config['max_new_tokens']
    contexts = {}; prompt_ids = {}

    class OPDBenchmarkTask(Task):
        VERSION = 2
        OUTPUT_TYPE = 'generate_until'

        def __init__(self):
            super().__init__()
            self._config = TaskConfig(task='opd_' + task_name, output_type='generate_until', num_fewshot=0, repeats=1,
                generation_kwargs={'max_gen_toks': budget, 'do_sample': False, 'temperature': 0.0,
                                   'top_p': 1.0, 'top_k': -1, 'until': [], 'ignore_eos': False})
            self.details = {}

        def download(self, *args, **kwargs): self.dataset = {'test': docs}
        def has_training_docs(self): return False
        def has_validation_docs(self): return False
        def has_test_docs(self): return True
        def test_docs(self): return docs
        def doc_to_text(self, doc): return question_text(task_name, doc)
        def doc_to_target(self, doc): return doc['gold']

        def fewshot_context(self, doc, num_fewshot, **kwargs):
            if num_fewshot != 0:
                raise ValueError('Only the fixed zero-shot protocol is allowed')
            text, ids = render_prompt(task_name, doc, tokenizer)
            context_request(experiment, task_name, ids, 8192)
            contexts[doc['doc_id']] = text; prompt_ids[doc['doc_id']] = ids
            return text

        def construct_requests(self, doc, ctx, **kwargs):
            return Instance(request_type='generate_until', doc=doc, arguments=(ctx, dict(self.config.generation_kwargs)),
                            idx=0, metadata=(self.config.task, doc['doc_id'], 1))

        def process_results(self, doc, results):
            if len(results) != 1:
                raise ValueError('Exactly one generation is required per question')
            result = choice_result(results[0], doc) if task_name in CHOICE_TASKS else math_result(results[0], doc['gold'])
            self.details[doc['doc_id']] = result
            return {'acc': float(result['correct'])}

        def aggregation(self): return {'acc': mean}
        def higher_is_better(self): return {'acc': True}

    task = OPDBenchmarkTask()
    task.build_all_requests(samples=doc_ids, cache_requests=False, apply_chat_template=True)
    if [i.doc_id for i in task.instances] != doc_ids:
        raise RuntimeError('Harness requests differ from the frozen ordered question manifest')
    requests = [{'doc_id': i.doc_id, 'prompt_ids': prompt_ids[i.doc_id], 'prompt_text': contexts[i.doc_id],
                 'generation': dict(i.args[1]), 'doc': i.doc} for i in task.instances]
    root = Path(harness_root)
    identity = {'harness_commit': HARNESS_COMMIT, 'harness_api_sha256': file_sha256(root / 'lm_eval/api/task.py'),
        'reference_protocol_sha256': file_sha256(root / 'scripts/dopd_eval.py'), 'adapter_sha256': file_sha256(__file__),
        'data': data_identity,
        'protocol': {'task':task_name, 'prompt_version':PROMPT_VERSION, 'num_fewshot':0,
                     'enable_thinking':False, 'max_new_tokens':budget, 'natural_eos':True,
                     'stop_on_boxed_answer':False, 'generations_per_doc':1, 'max_model_len':8192},
        'scorer': {'scorer_version':SCORER_VERSION, 'implementation':'opdlm_official_mc' if task_name in CHOICE_TASKS else 'opdlm_official_math',
                   'versions': {name:version(name) for name in ['math-verify','antlr4-python3-runtime','latex2sympy2-extended','sympy']}},
        'doc_ids': doc_ids}
    identity['sha256'] = fingerprint(identity)
    return task, requests, identity
