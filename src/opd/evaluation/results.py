"""Recompute saved evaluations and publish only complete, same-weight suites."""
import json
from pathlib import Path

from opd.checkpoint import atomic_text
from opd.data import file_sha256
from opd.evaluation.records import EvaluationRecords


def verified_result(root, experiment, *, expected_weight=None, allow_diagnostic=False):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf8'))
    task = manifest['task']; config = experiment['task_configs'][task]
    if expected_weight is not None and manifest['identity']['weights'] != expected_weight:
        raise ValueError('Evaluation refers to a different weight version')
    ids = manifest['doc_ids']
    if not allow_diagnostic and (manifest['diagnostic'] or ids != list(range(config['doc_count']))):
        raise ValueError('Only the complete frozen question set can satisfy an evaluation dependency')
    requests = []
    for doc_id in ids:
        row = json.loads((root/f'doc-{doc_id:05d}.json').read_text(encoding='utf8'))
        requests.append({'doc_id': doc_id, 'prompt_ids': row['prompt_ids'],
                         'generation': {'max_gen_toks': config['max_new_tokens']}})
    # The constructor checks the aggregate prompt hash; load/verify_summary
    # subsequently checks every record seal, identity, budget, stop and score.
    store = EvaluationRecords(root, manifest['identity'], requests, task=task,
        expected_count=config['doc_count'], diagnostic=manifest['diagnostic'], resume=True)
    summary = store.verify_summary()
    return {'path': str(root/'summary.json'), 'sha256': file_sha256(root/'summary.json'), 'value': summary}


def publish_suite(output, results, experiment, *, method, round_number, weight_version):
    names = experiment['evaluation']['tasks']
    if set(results) != set(names):
        raise ValueError('A final suite requires all six tasks')
    verified = {name: verified_result(results[name], experiment, expected_weight=weight_version) for name in names}
    common = None
    for name, row in verified.items():
        summary = row['value']
        if summary['task'] != name:
            raise ValueError('Final suite task/result mapping changed')
        identity = summary['identity']
        shared = {key: identity[key] for key in ['weights', 'tokenizer', 'code', 'backend']}
        if common is not None and common != shared:
            raise ValueError('Final suite mixes model/tokenizer/code/backend versions')
        common = shared
    value = {'schema_version': 1, 'method': method, 'round': round_number, 'weight_version': weight_version,
             'tasks': {name: {'accuracy': row['value']['accuracy'], 'correct': row['value']['correct'],
                             'doc_count': row['value']['doc_count'], 'summary': row['path'],
                             'summary_sha256': row['sha256']} for name, row in verified.items()},
             'equal_weight_accuracy': sum(row['value']['accuracy'] for row in verified.values())/len(names)}
    path = Path(output)
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != value:
        raise ValueError('Refusing to replace a different final suite')
    atomic_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    return value



def publish_comparison(output, modes, experiment, *, method, round_number):
    names=experiment['evaluation']['tasks'];summaries={}
    for mode, paths in modes.items():
        if set(paths)!=set(names):raise ValueError('Comparison requires all six tasks per mode')
        summaries[mode]={name:verified_result(paths[name],experiment)['value'] for name in names}
        weights={row['identity']['weights'] for row in summaries[mode].values()}
        if len(weights)!=1 or any(row.get('decoding_mode')!=mode for row in summaries[mode].values()):
            raise ValueError('Comparison mode or weight changed within a suite')
    if set(modes)!= {'ar_greedy'} and not {'static_greedy','dynamic_greedy'}<=set(modes):
        raise ValueError('Final diffusion comparison requires both modes')
    if 'static_greedy' in modes:
        if round_number!=483:raise ValueError('Final comparison uses round483 only')
        for name in names:
            a=summaries['static_greedy'][name];b=summaries['dynamic_greedy'][name]
            if any(a['identity'][k]!=b['identity'][k] for k in ['weights','data','tokenizer','prompt','scorer']):
                raise ValueError('Static/dynamic comparison differs beyond decoding mode')
    def ratio(a,b):return a/b if a is not None and b else None
    tasks={}
    for name in names:
        s=summaries.get('static_greedy',{}).get(name,{})
        d=summaries.get('dynamic_greedy',{}).get(name,{})
        a=summaries.get('ar_greedy',{}).get(name,{})
        if a and d and any(a['identity'][k]!=d['identity'][k] for k in ['data','tokenizer','prompt','scorer']):
            raise ValueError('AR and diffusion comparison protocols differ')
        tasks[name]={'acc_static':s.get('accuracy'),'acc_dynamic':d.get('accuracy'),'acc_ar':a.get('accuracy'),
            'delta_acc_dyn_vs_stat':d['accuracy']-s['accuracy'] if s and d else None,
            'tokens_per_step_dynamic':d.get('avg_tokens_per_step_micro'),
            'nfe_ratio_stat_over_dyn':ratio(s.get('total_denoise_steps'),d.get('total_denoise_steps')),
            'wall_speedup_dyn_vs_stat':ratio(s.get('generation_seconds'),d.get('generation_seconds')),
            'tps_speedup_dyn_vs_stat':ratio(d.get('system_tokens_per_second'),s.get('system_tokens_per_second')),
            'tps_ratio_dyn_vs_ar':ratio(d.get('system_tokens_per_second'),a.get('system_tokens_per_second'))}
    totals={}
    for mode, results in summaries.items():
        rows=list(results.values());seconds=(sum(r['allocated_npu_seconds'] for r in rows)
            if all(r['allocated_npu_seconds'] is not None for r in rows) else None)
        steps=sum(r['total_denoise_steps'] for r in rows) if mode!='ar_greedy' else None
        totals[mode]={'equal_weight_accuracy':sum(r['accuracy'] for r in rows)/6,
            'total_forward_calls':sum(r['total_forward_calls']['total'] for r in rows),
            'total_denoise_steps':steps,
            'tokens_per_step':sum(r['total_raw_generated_tokens'] for r in rows)/steps if steps else None,
            'card_hours':seconds/3600 if seconds is not None else None,'per_npu_tokens_per_second':sum(r['total_generated_tokens'] for r in rows)/seconds if seconds else None}
    value={'schema_version':2,'method':method,'round':round_number,'tasks':tasks,'modes':totals,
           'results':{mode:{name:str(Path(path)/'summary.json') for name,path in paths.items()} for mode,paths in modes.items()}}
    atomic_text(output,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');return value
