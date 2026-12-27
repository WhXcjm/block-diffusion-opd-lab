"""Score immutable saved tokens into a new result directory without loading weights."""
import copy
import json
from pathlib import Path
import time

from opd.checkpoint import atomic_text
from opd.data import file_sha256
from opd.evaluation.records import EvaluationRecords
from opd.evaluation.results import verified_result
from opd.evaluation.tasks import benchmark_task
from opd.evaluation.identity import decoding_options


def rescore(source, destination, experiment, tokenizer_path, *, resume=False):
    from transformers import AutoTokenizer
    source = Path(source).resolve(strict=True); destination = Path(destination).resolve()
    if destination == source or (destination.exists() and not resume):
        raise FileExistsError('Rescoring always requires a new result directory')
    original = verified_result(source, experiment, allow_diagnostic=True)
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf8'))
    task_name = manifest['task']; root = Path(experiment['project_root'])
    tokenizer_path = Path(tokenizer_path).resolve(strict=True)
    tokenizer_files = {p.name: file_sha256(p) for p in tokenizer_path.iterdir()
        if p.is_file() and ('token' in p.name or p.name in ['vocab.json', 'merges.txt', 'chat_template.jinja'])}
    if manifest['identity']['tokenizer'] != tokenizer_files:
        raise ValueError('Rescoring tokenizer differs from the original generation')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    task, requests, protocol = benchmark_task(task_name, root/'code/lm-eval-harness', root/'assets/data',
        tokenizer, experiment, doc_ids=manifest['doc_ids'])
    if manifest['identity']['data'] != protocol['data']:
        raise ValueError('Rescoring data differs from the original question set')
    # This checks every expected prompt ID against the original manifest before
    # any new output is written; prompt code may change only if the IDs agree.
    old = EvaluationRecords(source, manifest['identity'], requests, task=task_name,
        expected_count=experiment['task_configs'][task_name]['doc_count'], diagnostic=manifest['diagnostic'], resume=True)
    identity = copy.deepcopy(manifest['identity'])
    identity['prompt']=protocol['protocol']
    identity['decoding']=dict(decoding_options(identity['decoding'].get('decoding_mode',identity['decoding']['mode'])),
                              actual_generation_config=task.config.generation_kwargs)
    identity['scorer'] = dict(protocol['scorer'], harness_commit=protocol['harness_commit'],
        harness_api_sha256=protocol['harness_api_sha256'], reference_protocol_sha256=protocol['reference_protocol_sha256'],
        adapter_sha256=protocol['adapter_sha256'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    new = EvaluationRecords(destination, identity, requests, task=task_name,
        expected_count=experiment['task_configs'][task_name]['doc_count'], diagnostic=manifest['diagnostic'],
        resume=destination.exists())
    intent={'schema_version':1,'operation':'rescore','source':str(source),'source_summary_sha256':original['sha256'],
            'source_identity':manifest['identity'],'new_identity':identity,'generation_executed':False,'new_npu_seconds':0.0,
            'generation_accounting':'copied from original generation; no new generation cost'}
    intent_path=destination/'rescore.json'
    if intent_path.exists():
        previous=json.loads(intent_path.read_text())
        if any(previous.get(key)!=value for key,value in intent.items()):raise ValueError('Rescoring resume provenance changed')
        if previous.get('state')=='completed':return verified_result(destination,experiment,allow_diagnostic=True)
    atomic_text(intent_path,json.dumps(dict(intent,state='running'),ensure_ascii=False,indent=2)+'\n')
    new.import_source(source)
    started = time.monotonic(); scores = []
    for request in requests:
        saved=new.load(request['doc_id'])
        if saved is not None:
            scores.append(float(saved['correct']));continue
        raw=new.load_raw(request['doc_id'])
        if raw is None:raise ValueError('Source generation is incompatible with the requested protocol')
        text = tokenizer.decode(raw['token_ids'], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        score = task.process_results(request['doc'], [text]); details = task.details[request['doc_id']]
        new.save(dict(raw, output_text=text, engine_output_text=raw['output_text'],
            extracted_answer=details.get('extracted_answer', details.get('last_box')), correct=details['correct'],
            valid_final_answer=details['valid_final_answer'], score_details=details, extraction_branch=details['extraction_branch']))
        scores.append(score['acc'])
    new.progress()
    summary = new.summarize(generation_seconds=original['value']['generation_seconds'],
                            allocated_npu_seconds=original['value']['allocated_npu_seconds'])
    if abs(task.aggregation()['acc'](scores)-summary['accuracy']) > 1e-12:
        raise ValueError('Rescoring aggregation differs from saved per-question outputs')
    provenance = dict(intent,state='completed',scoring_seconds=time.monotonic()-started)
    atomic_text(destination/'rescore.json', json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
    return verified_result(destination, experiment, allow_diagnostic=True)
