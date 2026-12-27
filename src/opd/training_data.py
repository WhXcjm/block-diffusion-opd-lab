"""Approved cyclic source positions and real teacher-label supervision."""
import json
from pathlib import Path

from opd.config import METHODS, fingerprint
from opd.data import file_sha256,sample_position
from opd.methods.common import response_cap,sample_seed,reconstruct as reconstruct_rollout
from opd.methods.sft import reconstruct


class OrderedPromptDataset:
    def __init__(self, experiment):
        self.training=experiment['training'];root=Path(experiment['project_root'])
        path=root/self.training['prepared_prompts']
        self.identity=json.loads((root/self.training['sample_order_manifest']).read_text())
        if file_sha256(path)!=self.identity['prepared_prompts_sha256']:
            raise ValueError('Prepared prompt content differs from the frozen identity')
        if file_sha256((root/self.training['sample_order_manifest']).parent/'sample-order.jsonl')!=self.identity['sample_order_sha256']:
            raise ValueError('Frozen sample order changed')
        self.rows=[json.loads(line) for line in path.read_text().splitlines()]
        if len(self.rows)!=self.training['prompt_count']:raise ValueError('Frozen prompt count changed')

    def __len__(self):return self.training['sample_positions']

    def __getitem__(self, position):
        if not 0<=position<len(self):raise IndexError(position)
        coordinate=sample_position(position,prompt_count=len(self.rows),
            samples_per_round=self.training['samples_per_round'],effective_batch=self.training['effective_batch'])
        source=self.rows[coordinate['source_index']]
        return dict(source,**coordinate,prompt_ids_sha256=fingerprint(source['prompt_ids']))


def collate_records(records):return {'records':records}


def sft_sample(record, experiment, teacher_version):
    actual_request=dict(record['teacher_request']['actual_request'])
    if 'stop' not in actual_request:raise ValueError('Teacher request is missing its actual stop setting')
    if actual_request['stop'] is None:actual_request['stop']=[]
    if (record['teacher_weight_version']!=teacher_version
            or record['prompt_ids_sha256']!=fingerprint(record['prompt_ids'])
            or record['teacher_request']['prompt_ids']!=record['prompt_ids']
            or record['teacher_request']['weight_version']!=teacher_version
            or actual_request!=dict(
                experiment['method_configs']['sft']['label_generation'],n=1,stop=[],do_sample=True)
            or record['teacher_token_ids']!=record['teacher_request']['token_ids']):
        raise ValueError('Teacher label identity or request disagrees with the training sample')
    reconstruction=reconstruct(record['teacher_token_ids'],max_tokens=response_cap(record['round'],experiment),
        seed=sample_seed(record['round'],record['sample_index'],1,seed=experiment['training']['seed']))
    return {'method':'sft','prompt_ids':record['prompt_ids'],'reconstruction':reconstruction,
            'sample_index':record['position'],'source_id':record['source_id'],
            'loss_seed':sample_seed(record['round'],record['sample_index'],2,seed=experiment['training']['seed'])}


def select_update(records, *, completed_updates, effective_batch, data_rank, data_parallel):
    expected=list(range(completed_updates*effective_batch,(completed_updates+1)*effective_batch))
    if ([r['position'] for r in records]!=expected or effective_batch%data_parallel
            or not 0<=data_rank<data_parallel):
        raise ValueError('Update would repeat, omit or reorder an approved sample position')
    return records[data_rank::data_parallel]


def opd_sample(record, experiment, *, method, rollout_version, teacher_version, verifier_identity=None):
    if method not in METHODS or method == 'sft': raise ValueError('Expected a student rollout method')
    row=record['student_rollout'];request=row['actual_request'];prompt=record['prompt_ids']
    seed=sample_seed(record['round'],record['sample_index'],0,seed=experiment['training']['seed'])
    budget=response_cap(record['round'],experiment)
    if (record['prompt_ids_sha256']!=fingerprint(prompt) or row['prompt_ids']!=prompt
            or row['weight_version']!=rollout_version or row['position']!=record['position']
            or row['source_id']!=record['source_id'] or row['seed']!=seed):
        raise ValueError('Student trajectory identity changed')
    expected={'max_tokens':budget,'temperature':1.0,'top_p':1.0,'top_k':-1,'n':1,
              'seed':seed,'do_sample':True,'ignore_eos':False,'stop':[]}
    actual=dict(request)
    if actual.get('stop') is None:actual['stop']=[]
    # Audit metadata can grow without changing the training computation.
    changed=[key for key,value in expected.items() if actual.get(key)!=value]
    policy={'remasking_strategy':'low_confidence_dynamic','dynamic_threshold':0.9,
            'block_size':4,'denoising_steps_per_block':4,'mask_token_id':151669,'eos_token_id':151645}
    changed.extend(key for key,value in policy.items() if key in actual and actual[key]!=value)
    if changed:raise ValueError('Training rollout parameters differ: '+', '.join(changed))
    raw=row['raw_tokens'];returned=row['token_ids'];reveals=row['first_reveal']
    expected_tokens=raw[:raw.index(151645)+1] if 151645 in raw else raw
    if (not raw or len(raw)>budget or len(raw)!=len(reveals) or returned!=expected_tokens
            or any(not isinstance(token,int) or token<0 or token==151669 for token in raw)):
        raise ValueError('Student raw block, EOS truncation or reveal geometry changed')
    if 151645 not in raw and len(raw)!=budget:raise ValueError('Rollout stopped before its budget without EOS')
    reconstruction=reconstruct_rollout(raw,reveals,
        seed=sample_seed(record['round'],record['sample_index'],1,seed=experiment['training']['seed']))
    sample={'method':method,'prompt_ids':prompt,'reconstruction':reconstruction,
        'sample_index':record['position'],'source_id':record['source_id'],
        'teacher_weight_version':teacher_version,'rollout_weight_version':rollout_version,
        'loss_seed':sample_seed(record['round'],record['sample_index'],2,seed=experiment['training']['seed'])}
    if method=='dopd-top16':
        from opd.verification import validate_verification
        sample['verification']=validate_verification(record,expected_identity_sha256=verifier_identity,
            source_data_sha256=experiment['training']['source_data_sha256'])
    return sample


def teacher_predictor_offsets(prompt_length, response_length, supervised):
    if (prompt_length<1 or not supervised or list(supervised)!=sorted(set(supervised))
            or any(p<0 or p>=response_length for p in supervised)):
        raise ValueError('Teacher prediction needs ordered response positions and a nonempty prompt')
    return [prompt_length+position-1 for position in supervised]
