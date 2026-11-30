import torch
import torch.distributed as dist

class NaiveDDP(torch.nn.Module):
    
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        for param in self.module.parameters():
            dist.broadcast(param, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self):
        #for param in self.module.parameters():
        #    if param.grad is not None:
        #        dist.all_reduce(param.grad, dist.ReduceOp.AVG)

        tensors = []
        for param in self.module.parameters():
            if param.grad is not None:
                tensors.append(param.grad)

        flatten = torch._utils._flatten_dense_tensors(tensors)
        dist.all_reduce(flatten, dist.ReduceOp.AVG)
        grads = torch._utils._unflatten_dense_tensors(flatten, tensors)

        i = 0
        for param in self.module.parameters():
            if param.grad is not None:
                param.grad = grads[i]
                i += 1
        
class NaiveDDP2(torch.nn.Module):
    
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        for param in self.module.parameters():
            dist.broadcast(param, src=0)

        self.handles = []
        for param in self.module.parameters():
            if param.requires_grad is True:
                h = param.register_post_accumulate_grad_hook(self.all_reduce_grad)

    def all_reduce_grad(self, param):
        handle = dist.all_reduce(param.grad, dist.ReduceOp.AVG, async_op=True)
        self.handles.append(handle)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self):
        for handle in self.handles:
            handle.wait()
        self.handles.clear()