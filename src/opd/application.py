"""Real task implementation called by the single host scheduler entry."""
import json
from pathlib import Path

from .backends.vllm_ascend.engine import weight_identity
from .checkpoint import atomic_text
from .config import fingerprint, load
from .controller import checked_checkpoint
from .data import file_sha256
from .evaluation.results import verified_result, publish_suite, publish_comparison
from .evaluation.identity import result_directory, decoding_options


def resolve_weight(selection, experiment):
    root = Path(experiment['project_root'])
    if selection == 'original-ar':
        weight = weight_identity(root/experiment['training']['teacher'])
        return {'weights': weight, 'checkpoint_id': weight['sha256'], 'method': 'original-ar', 'round': 0,
                'optimizer_step':0,'publication': None, 'decoding': 'ar'}
    path = Path(selection).resolve(strict=True)
    if not path.is_relative_to((root/'runs').resolve()) or path.parent.name!='checkpoints':
        raise ValueError('Independent evaluation requires a retained publication under runs/*/checkpoints')
    publication = checked_checkpoint(path)
    if publication['kind'] == 'model':
        model = path
    elif publication['kind'] == 'full' and publication['permanent']:
        model = path/'model'
    else:
        raise ValueError('Select a published model archive or a final complete checkpoint with its inference model')
    if not (model/'config.json').is_file():
        raise ValueError('Checkpoint has no published inference model; export it through the MM backend first')
    return {'weights': weight_identity(model), 'checkpoint_id': publication['checkpoint_id'],
            'method': publication['identity']['method'], 'round': publication['round'],
            'optimizer_step':publication['progress']['optimizer_step'],
            'publication': str(path), 'decoding': 'diffusion'}


def runtime_identity(experiment, manifest, versions):
    root = Path(experiment['project_root'])
    data = {'training': file_sha256(root/experiment['training']['sample_order_manifest']),
            'gsm8k': file_sha256(root/'assets/data/gsm8k/test.raw.jsonl')}
    for name in experiment['evaluation']['tasks']:
        if name != 'gsm8k': data[name] = file_sha256(root/experiment['task_configs'][name]['dataset_manifest'])
    weights = {name: weight_identity(root/experiment['training'][name])['sha256'] for name in ['initialization', 'teacher']}
    return {'configuration_sha256': fingerprint(experiment), 'code_sha256': fingerprint(manifest['source_files']),
        'dependencies_sha256': fingerprint({'image': manifest['image'], 'repositories': versions['repositories'],
                                           'runtime_processes': versions['runtime_processes'],
                                           'frozen_source_snapshots': manifest['dependency_snapshots']}),
        'weights_sha256': fingerprint(weights), 'data_sha256': fingerprint(data),
        'protocol_sha256': fingerprint({'evaluation': experiment['evaluation'],
            'tasks': experiment['task_configs'], 'diffusion': experiment['diffusion']})}


def initialize_run(path, manifest, *, run_id):
    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    target = path/'manifest.json'; value = dict(manifest, run_id=run_id)
    if target.exists():
        if json.loads(target.read_text()) != value:
            raise ValueError('Run manifest differs from the immutable release/task identity')
    else:
        atomic_text(target, json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def reevaluation_results(directory, experiment):
    binding=Path(directory)/'reevaluation.json'
    if not binding.exists():return None
    batch=Path(json.loads(binding.read_text())['result_root']).resolve(strict=True)
    if batch.parent!=(Path(experiment['project_root'])/'runs').resolve():raise ValueError('Invalid reevaluation batch root')
    queue=json.loads((batch/'submission.json').read_text())
    if queue['state']!='completed':raise ValueError('Bound reevaluation batch is incomplete')
    results={}
    for row in queue['tasks']:
        if row['state']!='completed':raise ValueError('Bound reevaluation task is incomplete')
        task=row['spec'];result=row['result']['value']
        if (result['task_id']!=task['task_id'] or not result['passed']
                or result['weight_selection']!=task['weight_selection']
                or result['decoding_mode']!=task['decoding_mode']):raise ValueError('Bound evaluation task differs')
        if task['decoding_mode'] in results:raise ValueError('Duplicate reevaluation mode')
        results[task['decoding_mode']]=result
    if set(results)!={'ar_greedy','static_greedy','dynamic_greedy'}:raise ValueError('Incomplete reevaluation modes')
    static = results['static_greedy']['weight_selection']
    dynamic = results['dynamic_greedy']['weight_selection']
    if static != dynamic or static['method'] not in experiment['methods'] or static['round'] != experiment['training']['final_round']:
        raise ValueError('Bound diffusion modes must use the same final checkpoint')
    return results


def execute_task(request):
    experiment = load('/workspace/resolved-config.json')
    if fingerprint(experiment) != request['configuration_sha256']:
        raise ValueError('Host and runtime configurations differ')
    root = Path(experiment['project_root']); task = request['task']; run = Path(request['run_root'])
    if not run.resolve().is_relative_to((root/'runs').resolve()):
        raise ValueError('Task result root must stay within project runs')
    if task['kind']=='baseline_evaluation':
        existing=reevaluation_results(run.parent,experiment)
        if existing:
            ar=existing['ar_greedy'];name=task['task']
            if ar['weight_selection']['weights']!=task['weight_selection']['weights']:
                raise ValueError('Reevaluation AR model differs from queued baseline')
            if verified_result(Path(ar['summaries'][name]['path']).parent,experiment,
                               expected_weight=task['weight_selection']['weights']['sha256'])!=ar['summaries'][name]:
                raise ValueError('Reevaluation AR result changed')
            return dict(ar,task_id=task['task_id'],kind=task['kind'],summaries={name:ar['summaries'][name]})
    initialize_run(run, request['runtime_manifest'], run_id=request['run_id'])
    if request.get('prepare_only'):
        import subprocess
        from .evaluation.identity import preparation_request
        selection=task['weight_selection'];progress={}
        (run/'logs').mkdir(exist_ok=True)
        for name in task['tasks']:
            value=preparation_request(experiment,request['runtime_manifest'],run,selection,name,
                task['decoding_mode'],reuse_source=task.get('reuse_sources',{}).get(name))
            response=run/'logs'/('prepare-'+name+'-response.json')
            input_file=run/'logs'/('prepare-'+name+'-request.json')
            atomic_text(input_file,json.dumps(dict(value,operation='prepare',response_file=str(response)))+'\n')
            with (run/'logs'/('prepare-'+name+'.log')).open('w') as log:
                subprocess.run([str(root/'env/harness/bin/python'),'/workspace/scripts/harness_service.py',str(input_file)],
                    stdout=log,stderr=subprocess.STDOUT,check=True,timeout=experiment['resources']['worker_timeout_seconds'])
            progress[name]=json.loads(response.read_text())['progress']
        return {'task_id':task['task_id'],'passed':True,'kind':'evaluation_preparation','progress':progress}
    if task['kind'] == 'rescore':
        from .evaluation.rescore import rescore
        result = rescore(task['source'], run/'eval'/task['task'], experiment,
                         root/experiment['training']['initialization'],resume=request.get('resume',False))
        return {'task_id': task['task_id'], 'passed': True, 'kind': 'rescore', 'summary': result,
                'generation_executed': False}
    formal = request['purpose'] == 'formal'
    from .runtime_imports import isolate_controller_imports
    isolate_controller_imports()
    import ray
    ray.init(address='local', num_cpus=48, resources={'NPU': 16}, include_dashboard=False,
        object_store_memory=512*1024**2, _temp_dir='/tmp/ray', _node_ip_address='127.0.0.1',
        runtime_env={'worker_process_setup_hook':isolate_controller_imports})
    trainer = None
    try:
        if task['kind'] == 'training_segment':
            from .persistent_trainer import PersistentOPDTrainer
            trainer = PersistentOPDTrainer(experiment, run, handoff_root=request['handoff_root'],
                method=task['method'], resume=(run/'controller.json').exists(), diagnostic=not formal)
            state = trainer.fit_rounds(stop_round=task['through_round'])
            if state['completed_round'] != task['through_round'] or state['pending'] is not None:
                raise RuntimeError('Training segment did not commit its requested round')
            rows = [row for row in state['evaluations'] if row['spec']['round'] == task['through_round']]
            summaries = {}
            for row in rows:
                if row['state'] != 'completed': raise ValueError('Training segment has unfinished evaluation dependencies')
                spec=row['spec'];mode=spec.get('decoding_mode','dynamic_greedy')
                path=result_directory(run,spec['task'],spec['weight_checkpoint_id'],mode)
                verified = verified_result(path, experiment, expected_weight=state['weights']['sha256'])
                if verified['sha256'] != row['summary']['sha256']:
                    raise ValueError('Journal summary content differs from its published artifact')
                summaries[mode+':'+spec['task']] = verified
            expected_modes=['static_greedy','dynamic_greedy'] if task['through_round']==experiment['training']['final_round'] else ['dynamic_greedy']
            if set(summaries) != {mode+':'+name for mode in expected_modes for name in task['evaluation_tasks']}:
                raise ValueError('Training segment has a different evaluation task set')
            if task['through_round'] == experiment['training']['final_round']:
                modes={mode:{name:Path(summaries[mode+':'+name]['path']).parent for name in task['evaluation_tasks']} for mode in expected_modes}
                existing=reevaluation_results(run.parent,experiment)
                if existing:modes['ar_greedy']={name:Path(value['path']).parent
                    for name,value in existing['ar_greedy']['summaries'].items()}
                publish_comparison(run/'eval/final_summary.json',modes,experiment,
                    method=task['method'],round_number=state['completed_round'])
            return {'task_id': task['task_id'], 'passed': True, 'kind': task['kind'], 'run_root': str(run),
                    'run_identity': state['identity'], 'completed_round': state['completed_round'],
                    'weight_version': state['weights']['sha256'], 'summaries': summaries}
        if task['kind'] not in ['baseline_evaluation', 'evaluation']:
            raise ValueError('Unknown executable task kind')
        from .evaluation.trainer import EvaluationTrainer
        selection = resolve_weight(task.get('selection', 'original-ar'), experiment)
        if task.get('weight_selection') is not None and task['weight_selection'] != selection:
            raise ValueError('Queued evaluation weights/publication changed while waiting')
        trainer = EvaluationTrainer(experiment, run, tokenizer_path=root/experiment['training']['initialization'],
            method=selection['method'], round_number=selection['round'],
            optimizer_step=selection['optimizer_step'],
            diagnostic=request['purpose']=='acceptance' or task.get('doc_ids') is not None,
            resume=(run/'identity.json').exists(), reuse_source=task.get('reuse_source'))
        mode=decoding_options(task.get('decoding_mode',selection['decoding']))['mode']
        if (mode=='ar_greedy') != (selection['decoding']=='ar'):raise ValueError('Decoding mode does not match selected model')
        names = task.get('tasks', [task.get('task')]); summaries = {}
        for name in names:
            if task['kind']=='baseline_evaluation' and task['max_new_tokens']!=experiment['task_configs'][name]['max_new_tokens']:
                raise ValueError('Queued baseline generation budget differs from the frozen task')
            ids = task.get('doc_ids')
            if ids is None: ids = list(range(experiment['task_configs'][name]['doc_count']))
            result = trainer.evaluate_published(selection['weights'], checkpoint_id=selection['checkpoint_id'],
                doc_ids=ids, decoding=mode, resume=True, max_retries=0, task_name=name,
                reuse_source=task.get('reuse_sources',{}).get(name))
            result_path = Path(result['result_root'])
            summaries[name] = verified_result(result_path, experiment, expected_weight=selection['weights']['sha256'],
                                              allow_diagnostic=task.get('doc_ids') is not None)
        return {'task_id': task['task_id'], 'passed': True, 'kind': task['kind'], 'run_root': str(run),
                'decoding_mode':mode,'weight_selection': selection, 'summaries': summaries}
    finally:
        if trainer is not None and (trainer.phase_group is not None or trainer.phase_pool is not None):
            trainer._pause(getattr(trainer, 'current_phase', 'evaluation'), RuntimeError('Task exit with outstanding resources'))
        ray.shutdown()


def verify_task_result(task, result, experiment):
    if result['task_id'] != task['task_id'] or result['passed'] is not True:
        raise ValueError('Queue result refers to a different or incomplete task')
    if task['kind']=='rescore':
        checked=verified_result(Path(result['summary']['path']).parent,experiment,allow_diagnostic=True)
        if checked!=result['summary']:raise ValueError('Rescoring result changed')
        return
    if task['kind'] == 'training_segment':
        state = json.loads((Path(result['run_root'])/'controller.json').read_text())
        identity=result['run_identity'];last_round=-1
        for row in state.get('continuations',[]):
            if row['source_identity']!=identity:continue
            target=row['target_identity']
            if (task['through_round']>row['round'] or row['round']<last_round
                    or {k:v for k,v in identity.items() if k!='code_sha256'}
                       !={k:v for k,v in target.items() if k!='code_sha256'}):
                raise ValueError('Completed segment no longer matches its training journal')
            identity=target;last_round=row['round']
        if identity!=state['identity'] or state['completed_round'] < task['through_round']:
            raise ValueError('Completed segment no longer matches its training journal')
        weight = result['weight_version']
    else:
        weight = result['weight_selection']['weights']['sha256']
    for name, row in result['summaries'].items():
        checked = verified_result(Path(row['path']).parent, experiment, expected_weight=weight,
                                  allow_diagnostic=task['kind']=='evaluation' and task.get('doc_ids') is not None)
        if checked != row:
            raise ValueError('Completed evaluation cannot be reused after an artifact change')


def publish_experiment_summary(directory, queue, experiment):
    directory = Path(directory); models = {}
    replacements=reevaluation_results(directory,experiment)
    ar = [row['result']['value'] for row in queue.state['tasks'] if row['spec']['kind']=='baseline_evaluation']
    if len(ar) != 6: raise ValueError('Original AR suite is incomplete')
    weight = ar[0]['weight_selection']['weights']['sha256']
    ar_paths = {name:Path(value['path']).parent for row in ar for name,value in row['summaries'].items()}
    if replacements:
        ar_paths={name:Path(value['path']).parent for name,value in replacements['ar_greedy']['summaries'].items()}
        weight=replacements['ar_greedy']['weight_selection']['weights']['sha256']
    publish_suite(directory/'original-ar/eval/final_summary-v2.json', ar_paths, experiment,
                  method='original-ar', round_number=0, weight_version=weight)
    for method in [*experiment['methods'], 'original-ar']:
        path = directory/method/'eval'/('final_summary-v2.json' if method=='original-ar' else 'final_summary.json')
        if replacements and method == replacements['dynamic_greedy']['weight_selection']['method']:
            modes={mode:{name:Path(value['path']).parent for name,value in replacements[mode]['summaries'].items()}
                   for mode in ['static_greedy','dynamic_greedy']}
            modes['ar_greedy']=ar_paths
            models[method]=publish_comparison(directory/method/'eval/final_summary-v2.json',modes,experiment,method=method,round_number=483)
            continue
        value = json.loads(path.read_text())
        if method!='original-ar':
            modes={mode:{name:Path(summary).parent for name,summary in paths.items()} for mode,paths in value['results'].items()}
            modes['ar_greedy']=ar_paths
            value=publish_comparison(path,modes,experiment,method=method,round_number=483)
        models[method]=value
    output = {'schema_version': 1, 'configuration_sha256': fingerprint(experiment), 'models': models}
    atomic_text(directory/'summary.json', json.dumps(output, ensure_ascii=False, indent=2)+'\n')
    return output
