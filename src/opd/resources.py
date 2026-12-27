"""Bounded cleanup of the current verl phase, including partial construction."""
import time


class ResourceCleanupError(RuntimeError):
    pass


def available_npus(cluster,nodes):
    # verl checks the per-node snapshot, which can lag Ray's global snapshot.
    per_node=sum(value.get('GPU',0) if 'GPU' in value else value.get('NPU',0) for value in nodes.values())
    return min(cluster.get('NPU',0),per_node)


def create_phase_pool(create,*,timeout=60,clock=time.monotonic,sleep=time.sleep):
    deadline=clock()+timeout
    while True:
        try:return create()
        except ValueError as exc:
            if not str(exc).startswith('Total available GPUs '):raise
            if clock()>=deadline:raise TimeoutError('verl per-node resource availability did not recover') from exc
            sleep(.1)


def release_phase_resources(group,pool,*,close,kill,remove,available,
                            timeout=60,clock=time.monotonic,sleep=time.sleep):
    errors=[];actors_attempted=groups_attempted=0
    def attempt(label,function):
        try:return function()
        except BaseException as exc:errors.append({'operation':label,'error':repr(exc)})
    if group is not None and close is not None:attempt('close_workers',lambda:close(group))
    actors=attempt('list_workers',lambda:list(group.workers)) if group is not None else []
    for actor in actors or []:
        actors_attempted+=1;attempt('kill_actor',lambda actor=actor:kill(actor))
    # Pool construction may have succeeded before the group constructor failed.
    # Remove every owned placement group even if closing/killing actors failed.
    groups=attempt('list_placement_groups',lambda:list(pool.pgs or [])) if pool is not None else []
    for pg in groups or []:
        groups_attempted+=1;attempt('remove_placement_group',lambda pg=pg:remove(pg))
    deadline=clock()+timeout;free=None
    while True:
        try:free=available()
        except BaseException as exc:
            errors.append({'operation':'check_resources','error':repr(exc)});break
        if free==16:break
        if clock()>=deadline:
            errors.append({'operation':'await_release','error':'Not all 16 NPU leases returned'});break
        sleep(.1)
    return {'errors':errors,'actors_attempted':actors_attempted,'placement_groups_attempted':groups_attempted,
            'all_npus_released':free==16,'available_npus':free}
