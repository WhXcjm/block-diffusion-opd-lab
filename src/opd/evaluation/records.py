"""Atomic per-question outputs; only a complete manifest can publish a summary."""
import json
import math
from pathlib import Path

from opd.checkpoint import atomic_text
from opd.config import fingerprint

IDENTITY_KEYS={'weights','data','tokenizer','prompt','decoding','code','backend','scorer'}


def performance_fields(row, mode):
    from .identity import decoding_options
    mode=decoding_options(mode)['mode']; audit=row.get('generation_audit',{})
    phases=['prefill','decode','mixed','other'] if mode=='ar_greedy' else ['prefill','denoise','commit','other']
    calls={p:0 for p in phases}; positions=0
    for scope, value in row.get('forward_counts',{}).items():
        phase=scope.split('/')[-1];phase=phase if phase in phases else 'other'
        calls[phase]+=value.get('model_forward_calls',0);positions+=value.get('input_token_positions',0)
    if not row.get('forward_counts'): raise ValueError('Missing actual model forward counters')
    calls.update(total=sum(calls.values()),input_token_positions=positions)
    steps=None
    if mode!='ar_greedy':
        reveals=audit.get('first_reveal',[])
        if len(reveals)!=len(row['raw_token_ids']) or any(type(x) is not int or not 1<=x<=4 for x in reveals):
            raise ValueError('Incomplete diffusion reveal audit')
        steps=sum(max(reveals[i:i+4]) for i in range(0,len(reveals),4))
    return {'prompt_tokens':len(row['prompt_ids']),'raw_generated_tokens':len(row['raw_token_ids']),
            'denoise_steps_total':steps,'tokens_per_step':len(row['raw_token_ids'])/steps if steps else None,
            'forward_calls':calls,'allocated_prefill_seconds':audit.get('allocated_prefill_seconds'),
            'allocated_generation_seconds':audit.get('allocated_generation_seconds')}


def _percentile(values, q):
    values=sorted(values);index=(len(values)-1)*q;lower=int(index)
    return values[lower]+(values[min(lower+1,len(values)-1)]-values[lower])*(index-lower)


class EvaluationRecords:
    def __init__(self,root,identity,requests,*,task,expected_count,diagnostic=False,resume=False):
        self.root=Path(root);self.identity=identity;self.task=task;self.diagnostic=diagnostic
        if set(identity)!=IDENTITY_KEYS or not all(identity.values()):raise ValueError('Complete evaluation identity is required')
        self.requests={r['doc_id']:r for r in requests}
        if len(self.requests)!=len(requests) or not requests:raise ValueError('Question IDs must be nonempty and unique')
        if not diagnostic and len(requests)!=expected_count:raise ValueError('Formal evaluation requires the full question manifest')
        self.v2=identity['prompt'].get('prompt_version')=='opdlm_v2' if isinstance(identity['prompt'],dict) else False
        manifest={'schema_version':2 if self.v2 else 1,'task':task,'diagnostic':diagnostic,'identity':identity,
            'doc_ids':sorted(self.requests),'prompt_ids_sha256':fingerprint({str(k):v['prompt_ids'] for k,v in self.requests.items()})}
        if self.root.exists():
            if not resume:raise FileExistsError('Evaluation output exists; explicit identity-checked resume is required')
            if json.loads((self.root/'manifest.json').read_text())!=manifest:raise ValueError('Evaluation identity or question manifest changed')
        else:
            self.root.mkdir(parents=True);atomic_text(self.root/'manifest.json',json.dumps(manifest,sort_keys=True)+'\n')
        self.manifest=manifest

    def _path(self,doc_id):
        if doc_id not in self.requests:raise ValueError('Question is absent from the frozen manifest')
        return self.root/f'doc-{doc_id:05d}.json'

    def validate(self,row):
        required={'doc_id','identity','prompt_ids','token_ids','raw_token_ids','output_text','extracted_answer',
                  'correct','valid_final_answer','generated_tokens','actual_request','finish_reason','elapsed_seconds','weight_version'}
        if not required<=set(row):raise ValueError('Per-question artifact is missing required raw output or scoring fields')
        request=self.requests[row['doc_id']]
        if (row['identity']!=self.identity or row['prompt_ids']!=request['prompt_ids']
                or row['weight_version']!=self.identity['weights']):
            raise ValueError('Per-question identity or prompt changed')
        if (not isinstance(row['correct'],bool) or not isinstance(row['valid_final_answer'],bool)
                or row['generated_tokens']!=len(row['token_ids'])):
            raise ValueError('Invalid per-question score or generation length')
        if row['actual_request']['max_tokens']!=request['generation']['max_gen_toks']:
            raise ValueError('Actual generation budget differs from the frozen request')
        if (row['actual_request']['do_sample'] is not False or row['actual_request']['ignore_eos'] is not False
                or row['actual_request']['temperature']!=0.0 or row['actual_request']['stop'] not in [None,[]]):
            raise ValueError('Formal greedy/natural-EOS protocol changed')
        # Pinned vLLM SamplingParams.__post_init__ canonicalizes greedy top_k
        # from -1 to 0. Both disable truncation; temperature=0 is checked above.
        if (any(row['actual_request'].get(key)!=value for key,value in [('top_p',1.0),('n',1)])
                or row['actual_request'].get('top_k') not in [-1,0]):
            raise ValueError('Actual greedy request sampling parameters changed')
        if row['finish_reason'] not in ['eos','length'] or not 0<=row['generated_tokens']<=row['actual_request']['max_tokens']:
            raise ValueError('Invalid termination or generation budget')
        if row['finish_reason']=='length' and row['generated_tokens']!=row['actual_request']['max_tokens']:
            raise ValueError('Length termination occurred before the actual budget')
        if not math.isfinite(row['elapsed_seconds']) or row['elapsed_seconds']<0:
            raise ValueError('Invalid question timing')
        tokens=row['token_ids'];raw=row['raw_token_ids']
        if raw[:len(tokens)]!=tokens or not tokens:raise ValueError('Raw block output and returned tokens disagree')
        if row['finish_reason']=='eos' and (tokens[-1]!=151645 or 151645 in tokens[:-1]):
            raise ValueError('Natural EOS termination disagrees with actual tokens')
        if row['finish_reason']=='length' and 151645 in tokens:raise ValueError('EOS was ignored before the budget')
        if self.v2:
            from .identity import decoding_options
            policy=decoding_options(self.identity['decoding']['mode'])
            for key in ['decoding_mode','remasking_strategy','dynamic_threshold']:
                if row['actual_request'].get(key)!=policy[key]: raise ValueError('Actual remasking protocol changed')
            expected=performance_fields(row,policy['mode'])
            if any(row.get(k)!=v for k,v in expected.items()): raise ValueError('Missing or inconsistent generation performance fields')
        return row

    def load(self,doc_id):
        path=self._path(doc_id)
        if not path.exists():return None
        row=json.loads(path.read_text());digest=row.pop('record_sha256',None)
        if digest is not None and fingerprint(row)!=digest:raise ValueError('Per-question artifact content seal changed')
        return self.validate(row)

    def save(self,row):
        row=self.validate(row);old=self.load(row['doc_id'])
        if old is not None:
            if old!=row:raise ValueError('Refusing to overwrite a completed question with different content')
            return
        sealed=row if self.v2 else dict(row,record_sha256=fingerprint(row))
        atomic_text(self._path(row['doc_id']),json.dumps(sealed,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')

    def load_raw(self,doc_id):
        path=self._path(doc_id).with_name(f'raw-doc-{doc_id:05d}.json')
        if not path.exists():return None
        row=json.loads(path.read_text());digest=row.pop('record_sha256',None)
        if digest is not None and fingerprint(row)!=digest:raise ValueError('Raw generation content seal changed')
        self.validate(dict(row,extracted_answer=None,correct=False,valid_final_answer=False))
        return row

    def save_raw(self,row):
        self.validate(dict(row,extracted_answer=None,correct=False,valid_final_answer=False))
        previous=self.load_raw(row['doc_id'])
        if previous is not None:
            if previous!=row:raise ValueError('Refusing to replace a completed raw generation')
            return
        path=self._path(row['doc_id']).with_name(f'raw-doc-{row["doc_id"]:05d}.json')
        atomic_text(path,json.dumps(row if self.v2 else dict(row,record_sha256=fingerprint(row)),ensure_ascii=False,allow_nan=False)+'\n')

    def import_source(self, source):
        from .identity import generation_compatible, scoring_compatible, decoding_options
        source=Path(source);manifest=json.loads((source/'manifest.json').read_text())
        if manifest['task']!=self.task: raise ValueError('Reuse source task differs')
        if not generation_compatible(manifest['identity'],self.identity): return self.progress()
        mode=self.identity['decoding']['mode']; policy=decoding_options(mode)
        matched=[]
        for doc_id,request in self.requests.items():
            path=source/f'raw-doc-{doc_id:05d}.json'
            if not path.exists(): continue
            raw=json.loads(path.read_text());raw.pop('record_sha256',None)
            if raw['identity']!=manifest['identity'] or raw['weight_version']!=self.identity['weights']:
                raise ValueError('Source generation belongs to another weight/identity')
            if raw['prompt_ids']!=request['prompt_ids']: continue
            actual=raw['actual_request']
            if actual['max_tokens']!=request['generation']['max_gen_toks']: continue
            for key in ['decoding_mode','remasking_strategy','dynamic_threshold']:
                if key in actual and actual[key]!=policy[key]:
                    raise ValueError('Source request disagrees with its decoding identity')
            # Legacy records predate the named modes, but the source manifest
            # above supplies the actual identical reveal policy.
            raw=dict(raw,identity=self.identity,actual_request=dict(actual,**{k:policy[k] for k in
                ['decoding_mode','remasking_strategy','dynamic_threshold']}))
            raw.update(performance_fields(raw,mode))
            existing=self.load_raw(doc_id)
            if existing is None:self.save_raw(raw)
            elif existing['token_ids']!=raw['token_ids'] or existing['output_text']!=raw['output_text']:continue
            matched.append(doc_id)
            scored=source/f'doc-{doc_id:05d}.json'
            if (self.load(doc_id) is None and scoring_compatible(manifest['identity']['scorer'],self.identity['scorer'])
                    and scored.exists()):
                old=json.loads(scored.read_text())
                if (old['identity']!=manifest['identity'] or old['token_ids']!=raw['token_ids']
                        or old['prompt_ids']!=raw['prompt_ids'] or old['output_text']!=raw['output_text']):
                    raise ValueError('Saved score differs from its generation')
                fields={k:old[k] for k in ['extracted_answer','correct','valid_final_answer','score_details','extraction_branch'] if k in old}
                self.save(dict(raw,**fields))
        if matched:
            summary=json.loads((source/'summary.json').read_text()) if (source/'summary.json').exists() else None
            if summary and summary['identity']!=manifest['identity']:raise ValueError('Source accounting identity changed')
            # Only a complete matching task has an attributable pooled wall time.
            # Mixed source subsets keep answers but do not invent a throughput.
            complete=summary is not None and sorted(matched)==manifest['doc_ids']==sorted(self.requests)
            atomic_text(self.root/'generation-accounting.json',json.dumps({
                'generation_seconds':summary['generation_seconds'] if complete else None,
                'allocated_npu_seconds':summary['allocated_npu_seconds'] if complete else None})+'\n')
        return self.progress()

    def progress(self):
        rows=[]
        for doc_id in sorted(self.requests):
            raw=self.load_raw(doc_id);score=self.load(doc_id)
            if score is not None and raw is None:raise ValueError('Completed score has no generation')
            rows.append({'doc_id':doc_id,'generation':'completed' if raw is not None else 'pending',
                         'scoring':'completed' if score is not None else 'pending'})
        value={'documents':rows,'generation_completed':sum(r['generation']=='completed' for r in rows),
               'scoring_completed':sum(r['scoring']=='completed' for r in rows),'doc_count':len(rows)}
        atomic_text(self.root/'progress.json',json.dumps(value)+'\n')
        return value

    def _summary_value(self,*,generation_seconds,allocated_npu_seconds):
        if any(v is not None and (not math.isfinite(v) or v<0) for v in [generation_seconds,allocated_npu_seconds]):
            raise ValueError('Invalid evaluation resource accounting')
        actual={int(p.stem.removeprefix('doc-')) for p in self.root.glob('doc-*.json')}
        if actual!=set(self.requests):raise ValueError('Partial or unexpected questions cannot publish a final summary')
        rows=[self.load(i) for i in sorted(actual)];correct=sum(r['correct'] for r in rows)
        summary={'schema_version':1,'task':self.task,'diagnostic':self.diagnostic,'identity':self.identity,
            'doc_ids':sorted(actual),'doc_count':len(rows),'correct':correct,'accuracy':correct/len(rows),
            'generated_tokens':sum(r['generated_tokens'] for r in rows),
            'stop_counts':{reason:sum(r['finish_reason']==reason for r in rows) for reason in ['eos','length']},
            'valid_answers':sum(r['valid_final_answer'] for r in rows),
            'max_new_tokens':sorted({r['actual_request']['max_tokens'] for r in rows}),
            'generation_seconds':generation_seconds,'allocated_npu_seconds':allocated_npu_seconds,
            'card_hours':allocated_npu_seconds/3600 if allocated_npu_seconds is not None else None}
        if self.v2:
            from .identity import decoding_options
            policy=decoding_options(self.identity['decoding']['mode']);ar=policy['mode']=='ar_greedy'
            forward={phase:sum(r['forward_calls'].get(phase,0) for r in rows) for phase in rows[0]['forward_calls'] if phase!='input_token_positions'}
            raw_tokens=sum(r['raw_generated_tokens'] for r in rows);steps=None if ar else sum(r['denoise_steps_total'] for r in rows)
            generated=summary['generated_tokens'];latencies=[r['elapsed_seconds'] for r in rows]
            summary.update(decoding_mode=policy['mode'],remasking_strategy=policy['remasking_strategy'],
                dynamic_threshold=policy['dynamic_threshold'],max_new_tokens=policy['max_new_tokens'],
                prompt_version=self.identity['prompt']['prompt_version'],scorer_version=self.identity['scorer']['scorer_version'],
                valid_rate=summary['valid_answers']/len(rows),total_prompt_tokens=sum(r['prompt_tokens'] for r in rows),
                total_generated_tokens=generated,avg_generated_tokens=generated/len(rows),total_raw_generated_tokens=raw_tokens,
                total_denoise_steps=steps,avg_denoise_steps=None if ar else steps/len(rows),
                avg_tokens_per_step_micro=None if ar else raw_tokens/steps,
                avg_tokens_per_step_macro=None if ar else sum(r['tokens_per_step'] for r in rows)/len(rows),
                total_forward_calls=forward,avg_forward_calls_per_doc=forward['total']/len(rows),
                total_input_token_positions=sum(r['forward_calls']['input_token_positions'] for r in rows),
                system_tokens_per_second=generated/generation_seconds if generation_seconds else None,
                per_npu_tokens_per_second=generated/allocated_npu_seconds if allocated_npu_seconds else None,
                latency_seconds={'mean':sum(latencies)/len(rows),'p50':_percentile(latencies,0.5),'p95':_percentile(latencies,0.95)})
        return summary

    def summarize(self,*,generation_seconds,allocated_npu_seconds):
        summary=self._summary_value(generation_seconds=generation_seconds,allocated_npu_seconds=allocated_npu_seconds)
        atomic_text(self.root/'summary.json',json.dumps(summary,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
        return summary

    def verify_summary(self):
        summary=json.loads((self.root/'summary.json').read_text())
        expected=self._summary_value(generation_seconds=summary['generation_seconds'],
                                     allocated_npu_seconds=summary['allocated_npu_seconds'])
        if summary!=expected:raise ValueError('Completed summary differs from the sealed per-question artifacts')
        return summary
