"""Failure agreement for phases that perform local IO, never collectives."""
import torch.distributed as dist


def local_phase(group, name, function):
    result=error=None
    try:result=function()
    except Exception as exc:error={'rank':dist.get_rank(),'phase':name,'error':repr(exc)}
    errors=[None]*dist.get_world_size(group)
    dist.all_gather_object(errors,error,group=group)
    failures=[value for value in errors if value is not None]
    if failures:raise RuntimeError('Distributed local phase failed: '+str(failures))
    return result
