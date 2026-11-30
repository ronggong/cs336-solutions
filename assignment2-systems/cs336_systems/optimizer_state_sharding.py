import torch
import torch.distributed as dist
from typing import Type, Any

class OptStateShard(torch.optim.Optimizer):
    def __init__(self, params, optimizer_cls: Type[torch.optim.Optimizer], **kwargs: Any):

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.optimizer_cls = optimizer_cls

        self.opt = None
        self.kwargs = kwargs
        super().__init__(params, kwargs)

    def step(self, closure=None, **kwargs):
        loss = self.opt.step(closure, **kwargs)
        for pg in self.param_groups:
            for i, param in enumerate(pg['params'].copy()):
                dist.broadcast(param, src=i % self.world_size)
        return loss

    def add_param_group(self, param_group: dict[str, Any]):
        
        super().add_param_group(param_group)
        params = param_group['params'].copy()
        #params_list = list(params)
        #assert len(params_list) >= self.world_size

        #rank_size = len(params_list) // self.world_size
        params_rank = []
        for i, param in enumerate(params):
            if i % self.world_size == self.rank:
                params_rank.append(param)
        #params_rank = params_list[self.rank*rank_size:(self.rank + 1)*rank_size] if self.rank < self.world_size - 1 else params_list[self.rank*rank_size:]

        # local group still have other arguments from param group
        kwargs = param_group.copy()
        kwargs.pop('params')
        pg_rank = [dict(params=params_rank, **kwargs)]

        if self.opt is None:
            # here the local param group should have the user params from param_group
            self.opt = self.optimizer_cls(pg_rank, **self.kwargs)
        else:
            self.opt.add_param_group(pg_rank[0])

def get_total_size(params):
    offset = 0
    metadata = []

    for p in params:
        metadata.append((p, offset, offset + p.numel()))
        offset += p.numel()
    return metadata, offset

class OptStateShard2(torch.optim.Optimizer):
    def __init__(self, params, optimizer_cls: Type[torch.optim.Optimizer], **kwargs: Any):

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.optimizer_cls = optimizer_cls

        self.opt = None
        self.kwargs = kwargs
        super().__init__(params, kwargs)

    def step(self, closure=None, **kwargs):
        for i, pg in enumerate(self.param_groups):
            params = pg['params'].copy()
            metadata, start, end = self.make_local_shard(params)
            j = 0
            for p, p_start, p_end in metadata:

                overlap_start = max(start, p_start)
                overlap_end = min(end, p_end)

                if overlap_start >= overlap_end:
                    continue

                if p.grad is None:
                    self.opt.param_groups[i]['params'][j].grad = None
                    j += 1
                    continue

                local_start = overlap_start - p_start
                local_end = overlap_end - p_start   

                self.opt.param_groups[i]['params'][j].grad = p.grad.detach().view(-1)[local_start:local_end]
                j += 1

        loss = self.opt.step(closure, **kwargs)

        # for each param slice, we need identify its src rank
        for pg in self.param_groups:
            params = pg['params'].copy()
            metadata, total = get_total_size(params)
            for p, p_start, p_end in metadata:
                for rank, start, end in self.param_ranks(p_start, p_end, total):
                    dist.broadcast(p.view(-1)[start-p_start:end-p_start], src=rank)
        return loss

    def param_ranks(self, p_start, p_end, total):
        ranks = []
        for rank in range(self.world_size):
            start = total * rank // self.world_size
            end = total * (rank + 1) // self.world_size
            overlap_start = max(start, p_start)
            overlap_end = min(end, p_end)
            if overlap_start >= overlap_end:
                continue
            ranks.append([rank, overlap_start, overlap_end])
        return ranks

    def make_local_shard(self, params):
        
        metadata, total = get_total_size(params)

        start = total * self.rank // self.world_size
        end = total * (self.rank + 1) // self.world_size
        return metadata, start, end

    def add_param_group(self, param_group: dict[str, Any]):
        
        super().add_param_group(param_group)
        params = param_group['params'].copy()

        metadata, start, end = self.make_local_shard(params)

        local_shard = []
        for p, p_start, p_end in metadata:
            overlap_start = max(start, p_start)
            overlap_end = min(end, p_end)

            if overlap_start >= overlap_end:
                continue

            local_start = overlap_start - p_start
            local_end = overlap_end - p_start   

            local_shard.append(torch.nn.Parameter(p.detach().view(-1)[local_start:local_end]))

        # local group still have other arguments from param group
        kwargs = param_group.copy()
        kwargs.pop('params')
        pg_rank = [dict(params=local_shard, **kwargs)]

        if self.opt is None:
            # here the local param group should have the user params from param_group
            self.opt = self.optimizer_cls(pg_rank, **self.kwargs)
        else:
            self.opt.add_param_group(pg_rank[0])

