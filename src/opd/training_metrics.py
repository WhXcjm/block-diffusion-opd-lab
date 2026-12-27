"""Controller-side training metrics with TP de-duplication and DP coverage."""
import math


def aggregate_training_samples(samples, expected_batch):
    samples=sorted(samples,key=lambda row:row['sample_index'])
    if len(samples)!=expected_batch or len({r['sample_index'] for r in samples})!=len(samples):
        raise ValueError('Training metrics must cover each global batch position exactly once')
    supervised=sum(row['supervised_tokens'] for row in samples)
    aggregate={'sample_count':len(samples),'supervised_tokens':supervised,
        'zero_supervision_samples':sum(row['supervised_tokens']==0 for row in samples),
        'sample_mean_loss':sum(row['sample_loss'] for row in samples)/len(samples)}
    components=set().union(*(row.get('components',{}) for row in samples))
    for name in components:
        values=[]
        for row in samples:
            value=row.get('components',{}).get(name,{'sum':0,'count':0})
            if value['count']!=row['supervised_tokens'] or not math.isfinite(value['sum']):
                raise ValueError('Missing or invalid token-level component statistics: '+name)
            values.append(value)
        total=sum(value['sum'] for value in values);count=sum(value['count'] for value in values)
        aggregate[name+'_sum']=total
        aggregate[name+'_count']=count
        aggregate[name+'_token_mean']=total/count if count else None
        aggregate[name+'_sample_mean']=sum(value['sum']/value['count'] if value['count'] else 0
            for value in values)/len(samples)
    return aggregate,samples


def teacher_counter_metrics(receipts, *, tensor_parallel, replicated_branches=False):
    """Count disjoint d-OPD branches once per rank and replicated visopd branches once per group."""
    if tensor_parallel<1 or len(receipts)%tensor_parallel:raise ValueError('Incomplete teacher TP groups')
    metrics={}
    for key in ['forward_calls','input_token_positions','projected_rows','cache_forward_calls']:
        unique=0;branches=0
        for start in range(0,len(receipts),tensor_parallel):
            group=receipts[start:start+tensor_parallel];common=[]
            for row in group:
                branch=row.get('branch_'+key,0);total=row.get(key,0)
                if min(branch,total)<0 or branch>total:raise ValueError('Invalid teacher branch counters')
                if row.get('cache_forward_calls',0)>0 and 'branch_'+key not in row:
                    raise ValueError('Future-aware calls need separate candidate branch counters')
                common.append(total if replicated_branches else total - branch)
                branches += branch
                if not replicated_branches:
                    unique += branch
            if len(set(common))!=1:raise ValueError('TP common teacher inputs disagree')
            unique+=common[0]
        metrics['teacher/'+key+'_all_ranks']=sum(row.get(key,0) for row in receipts)
        metrics['teacher/'+key+'_unique_inputs']=unique
        metrics['teacher/branch_'+key+'_all_ranks']=branches
    return metrics
