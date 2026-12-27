"""CPU-only protocol preparation and scoring, shared by every evaluation caller."""
import json
from pathlib import Path
import sys
import time

from transformers import AutoTokenizer
from opd.config import load,fingerprint
from opd.data import file_sha256
from opd.checkpoint import atomic_text
from opd.evaluation.tasks import benchmark_task
from opd.evaluation.records import EvaluationRecords
from opd.evaluation.identity import evaluation_identity


def main():
    request=json.loads(Path(sys.argv[1]).read_text());experiment=load('/workspace/resolved-config.json')
    root=Path(experiment['project_root']);output=Path(request['response_file'])
    tokenizer_path=Path(request['tokenizer_path'])
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    task_name=request.get('task','gsm8k')
    expected_count=experiment['task_configs'][task_name]['doc_count']
    task,requests,protocol=benchmark_task(task_name,root/'code/lm-eval-harness',root/'assets/data',
        tokenizer,experiment,doc_ids=request['doc_ids'])
    tokenizer_files={p.name:file_sha256(p) for p in tokenizer_path.iterdir()
        if p.is_file() and ('token' in p.name or p.name in ['vocab.json','merges.txt','chat_template.jinja'])}
    identity=evaluation_identity(request,protocol,tokenizer_files,task.config.generation_kwargs)
    if request['operation']=='prepare':
        store=EvaluationRecords(request['result_root'],identity,requests,task=task_name,expected_count=expected_count,
            diagnostic=request['diagnostic'],resume=request.get('resume',False))
        if request.get('reuse_source'): store.import_source(request['reuse_source'])
        progress=store.progress()
        result={'progress':progress,'identity':identity,'requests':requests,'protocol':protocol,'manifest':store.manifest,
                'identity_sha256':fingerprint(identity)}
    elif request['operation']=='score':
        prepared=json.loads(Path(request['prepared_file']).read_text())
        if prepared['identity']!=identity or prepared['identity_sha256']!=fingerprint(identity):
            raise ValueError('Score request identity differs from the prepared evaluation task')
        if prepared['protocol']!=protocol or prepared['identity']['tokenizer']!=tokenizer_files:
            raise ValueError('Scoring protocol or tokenizer differs from the generation task')
        if prepared['requests']!=requests:raise ValueError('Harness request list changed before scoring')
        store=EvaluationRecords(request['result_root'],prepared['identity'],requests,task=task_name,expected_count=expected_count,
            diagnostic=request['diagnostic'],resume=True)
        started=time.monotonic();scores=[]
        for entry in requests:
            saved=store.load(entry['doc_id'])
            if saved is not None:
                scores.append(float(saved['correct']));continue
            raw=store.load_raw(entry['doc_id'])
            if raw is None:raise ValueError('Cannot score missing raw generation: '+str(entry['doc_id']))
            text=tokenizer.decode(raw['token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            metrics=task.process_results(entry['doc'],[text]);details=task.details[entry['doc_id']]
            row=dict(raw,output_text=text,engine_output_text=raw['output_text'],extracted_answer=details.get('extracted_answer',details.get('last_box')),
                     correct=details['correct'],valid_final_answer=details['valid_final_answer'],score_details=details,
                     extraction_branch=details['extraction_branch'])
            store.save(row);scores.append(metrics['acc'])
        store.progress()
        summary=store.summarize(generation_seconds=request['generation_seconds'],
                                allocated_npu_seconds=request['allocated_npu_seconds'])
        aggregate=task.aggregation()['acc'](scores)
        if abs(aggregate-summary['accuracy'])>1e-12:raise ValueError('Harness aggregation and per-question summary disagree')
        result={'summary':summary,'scoring_seconds':time.monotonic()-started,'harness_accuracy':aggregate}
    else:raise ValueError('Unsupported harness operation')
    atomic_text(output,json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':main()
