"""Native Megatron optimizer adapter preserving the frozen FP32 AdamW update."""
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from megatron.core.optimizer.optimizer import FP32Optimizer
from opd.methods.common import learning_rate_multiplier


class OPDOptimizer(FP32Optimizer):
    def __init__(self, optimizer, config, mesh, qk_norm_parameters=()):
        super().__init__(optimizer,config,init_state_fn=lambda *_:None)
        self.mesh = mesh
        self.qk_norm_parameters = tuple(qk_norm_parameters)
        self.qk_norm_reductions = 0

    @torch.no_grad()
    def prepare_grads(self):
        result = super().prepare_grads()
        if self.mesh['tensor'].size()>1:
            # Q/K normalization follows local-head projections. Its replicated
            # scale sees only that rank's heads, unlike the full-hidden norms.
            locals_=[]
            for parameter in self.qk_norm_parameters:
                if parameter.grad is None:raise RuntimeError('Missing Q/K normalization gradient')
                if parameter.grad.device_mesh != self.mesh['data'] or any(p.is_partial() for p in parameter.grad.placements):
                    raise RuntimeError('Q/K norm gradient is not a fully DP-reduced, TP-local contribution')
                locals_.append(parameter.grad.to_local())
            # All scales have the same TP sum. One BF16 buffer preserves the
            # reduction semantics without 56 tiny collectives per update.
            reduced=torch.cat([value.reshape(-1) for value in locals_]).to(torch.bfloat16)
            dist.all_reduce(reduced,group=self.mesh['tensor'].get_group())
            offset=0
            for local in locals_:
                local.copy_(reduced[offset:offset+local.numel()].view_as(local))
                offset+=local.numel()
            self.qk_norm_reductions += len(locals_)
        return result

    @torch.no_grad()
    def clip_grad_norm(self, max_norm):
        """Count each TP/FSDP shard once, including TP-replicated norms."""
        data_rank,tensor_rank = self.mesh.get_coordinate()
        gradients,norms = [],[]
        for parameter in self.get_parameters():
            gradient = parameter.grad
            if gradient is None:continue
            if not isinstance(gradient,DTensor) or any(p.is_partial() for p in gradient.placements):
                raise RuntimeError('Expected fully reduced sharded or replicated gradients')
            local = gradient.to_local()
            if local.dtype != torch.float32:raise RuntimeError('Gradient storage must be FP32')
            gradients.append(local)
            mesh = gradient.device_mesh
            if mesh == self.mesh:representative = True
            elif mesh == self.mesh['data']:representative = tensor_rank == 0
            elif mesh == self.mesh['tensor']:representative = data_rank == 0
            else:raise RuntimeError(f'Unexpected gradient mesh: {mesh}')
            if representative and all(pos==0 or not placement.is_replicate() for placement,pos in
                                      zip(gradient.placements,mesh.get_coordinate(),strict=True)):
                norms.append(torch.linalg.vector_norm(local,dtype=torch.float32))
        if not gradients:raise RuntimeError('The update produced no gradients')
        total = gradients[0].new_zeros((),dtype=torch.float32)
        if norms:total = torch.stack(norms).square().sum()
        dist.all_reduce(total)
        total = total.sqrt()
        if not total.isfinite().item():raise RuntimeError('Nonfinite gradient norm')
        coefficient = (max_norm/(total+1e-6)).clamp(max=1.0)
        for gradient in gradients:gradient.mul_(coefficient)
        return total


class UpdateScheduler:
    """Translate MM sample increments to one frozen optimizer-update tick."""
    def __init__(self, optimizer, config):
        self.effective_batch = config['training']['effective_batch']
        self.completed_updates = 0
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda step:learning_rate_multiplier(step,config))

    def step(self, *, increment):
        if increment != self.effective_batch:
            raise RuntimeError('MindSpeed-MM changed the effective samples per optimizer update')
        self.scheduler.step()
        self.completed_updates += 1

    def state_dict(self):
        return {'completed_updates':self.completed_updates,'effective_batch':self.effective_batch,
                'scheduler':self.scheduler.state_dict()}

    def load_state_dict(self, state):
        if state['effective_batch'] != self.effective_batch:raise ValueError('Resume batch mismatch')
        self.scheduler.load_state_dict(state['scheduler'])
        self.completed_updates = state['completed_updates']
