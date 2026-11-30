import torch
import torch.distributed as dist
from cs336_basics.model import Embedding, Linear
from collections import defaultdict, deque
from typing import NamedTuple
from enum import Enum, auto


class ParamMeta(NamedTuple):
    numel: int
    shape: torch.Size
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool


class PendingGradient(NamedTuple):
    local_p: torch.nn.Parameter | None
    param: torch.nn.Parameter | None
    output_tensor: torch.Tensor | None
    param_meta: ParamMeta | None
    handle: dist.Work


class ModuleOrder(NamedTuple):
    prev_mod: torch.nn.Module | None
    next_mod: torch.nn.Module | None


class GatherState(Enum):
    NOT_STARTED = auto()
    PENDING = auto()
    READY = auto()


class PendingAllGather(NamedTuple):
    param: torch.nn.Parameter
    local_p: torch.nn.Parameter
    param_meta: ParamMeta
    handle: dist.Work
    buffer: torch.Tensor


def after_all_gather(p, tensor_out, pm, compute_dtype=None):
    p.data = tensor_out.view(*pm.shape)
    if p.grad is not None:
        p.grad = None


class FSDP(torch.nn.Module):
    """FSDP wrapper compatible with activation checkpointing (`use_reentrant=True`).

    During normal forward, uses async i+2 prefetching and frees full params after each
    module. During backward recomputation (detected via `_in_backward`), gathers each
    recomputed module's weights on demand without forward prefetching and keeps them
    materialized until that module's backward `reduce_scatter_grad` frees them,
    avoiding duplicate all-gathers.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        compute_dtype: torch.dtype | None = None,
        activation_checkpointing: bool = True,
    ):
        super().__init__()

        rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.compute_dtype = compute_dtype
        self.activation_checkpointing = activation_checkpointing
        self._in_backward = False

        self.module = module
        self.params = torch.nn.ParameterList()

        self.mod_id_local_p = defaultdict(list)
        self.all_param_local = {}
        i_local_p = 0
        modules = []
        for name, mod in self.module.named_modules():
            if isinstance(mod, (Embedding, Linear)):
                mod.register_forward_pre_hook(self.all_gather_mod_fwd)
                mod.register_forward_hook(self.reset_mod_params)
                mod.register_full_backward_pre_hook(self.all_gather_mod_bwd)
                modules.append(mod)
            else:
                mod.register_forward_pre_hook(self.replica_conversion)
            for p_name, param in mod.named_parameters(recurse=False):
                if not isinstance(mod, (Embedding, Linear)):
                    param.register_post_accumulate_grad_hook(self.all_reduce_grad)
                else:
                    param.register_post_accumulate_grad_hook(self.reduce_scatter_grad)
                    assert param.numel() % self.world_size == 0
                    start = rank * param.numel() // self.world_size
                    end = (rank + 1) * param.numel() // self.world_size
                    local_p = param.view(-1)[start:end].clone()
                    self.params.append(local_p)
                    param_meta = ParamMeta(
                        numel=param.numel(),
                        shape=param.shape,
                        dtype=param.dtype,
                        device=param.device,
                        requires_grad=param.requires_grad,
                    )
                    self.mod_id_local_p[id(mod)].append((i_local_p, p_name, param_meta))

                    empty_tensor = torch.empty(
                        0, dtype=param.dtype, device=param.device, requires_grad=param.requires_grad
                    )
                    param.data = empty_tensor
                    if param.grad is not None:
                        empty_grad = torch.empty(
                            0,
                            dtype=param.grad.dtype,
                            device=param.grad.device,
                            requires_grad=param.grad.requires_grad,
                        )
                        param.grad = None
                        param.grad = empty_grad

                    self.all_param_local[id(param)] = (i_local_p, param_meta)
                    i_local_p += 1

        self.handles_full_params = deque()
        self.handles_replica: list[PendingGradient] = []

        self.mod_order = {}
        for i in range(len(modules)):
            prev_mod = None if i == 0 else modules[i - 1]
            next_mod = None if i == len(modules) - 1 else modules[i + 1]
            self.mod_order[id(modules[i])] = ModuleOrder(prev_mod=prev_mod, next_mod=next_mod)

        self.all_gather_queue = defaultdict(list)
        self.all_gather_state = {}

    def all_gather_param(self, mod, p, local_p, pm: ParamMeta, async_op=False):
        with torch.no_grad():
            compute_dtype = self.compute_dtype if self.compute_dtype else pm.dtype
            tensor_out = torch.empty(
                pm.numel, dtype=compute_dtype, device=pm.device, requires_grad=pm.requires_grad
            )
            local_p = local_p.to(dtype=compute_dtype)
            handle = dist.all_gather_into_tensor(tensor_out, local_p, async_op=async_op)
            if async_op:
                self.all_gather_state[id(mod)] = GatherState.NOT_STARTED
                self.all_gather_queue[id(mod)].append(
                    PendingAllGather(
                        param=p, param_meta=pm, handle=handle, buffer=tensor_out, local_p=local_p
                    )
                )
            else:
                after_all_gather(p, tensor_out, pm)

    def all_gather_all_params(self, mod, async_op):
        for i_local_p, p_name, param_meta in self.mod_id_local_p[id(mod)]:
            local_p = self.params[i_local_p]
            p = getattr(mod, p_name)
            self.all_gather_param(mod, p, local_p, param_meta, async_op)
        if async_op:
            self.all_gather_state[id(mod)] = GatherState.PENDING

    def _ensure_params_gathered(self, mod):
        if id(mod) in self.all_gather_queue:
            for pending_gather in self.all_gather_queue[id(mod)]:
                pending_gather.handle.wait()
                after_all_gather(
                    pending_gather.param,
                    pending_gather.buffer,
                    pending_gather.param_meta,
                    self.compute_dtype,
                )
            del self.all_gather_queue[id(mod)]
            self.all_gather_state[id(mod)] = GatherState.READY

        for i_local_p, p_name, param_meta in self.mod_id_local_p[id(mod)]:
            p = getattr(mod, p_name)
            if p.numel() != param_meta.numel:
                local_p = self.params[i_local_p]
                self.all_gather_param(mod, p, local_p, param_meta, async_op=False)

    def all_gather_mod_fwd(self, mod, inputs):
        if self._in_backward:
            # Activation checkpointing recomputation during backward:
            # gather on demand and skip forward i+2 prefetching.
            self._ensure_params_gathered(mod)
            return

        order = self.mod_order[id(mod)]
        if order.prev_mod is None:
            for id_mod in self.all_gather_state:
                assert self.all_gather_state[id_mod] is GatherState.READY
            self.all_gather_all_params(mod, async_op=True)

        for pending_gather in self.all_gather_queue[id(mod)]:
            pending_gather.handle.wait()
            after_all_gather(
                pending_gather.param,
                pending_gather.buffer,
                pending_gather.param_meta,
                self.compute_dtype,
            )
        del self.all_gather_queue[id(mod)]
        self.all_gather_state[id(mod)] = GatherState.READY

        if order.next_mod is not None:
            if order.prev_mod is None:
                self.all_gather_all_params(order.next_mod, async_op=True)
            next_next_mod = self.mod_order[id(order.next_mod)].next_mod
            if next_next_mod is not None:
                self.all_gather_all_params(next_next_mod, async_op=True)

    def replica_conversion(self, mod, inputs):
        for p_name, param in mod.named_parameters(recurse=False):
            if self.compute_dtype is not None and self.compute_dtype != param.dtype:
                param._saved_data_fwd = param.data
                param._saved_dtype = param.dtype
                param.data = param.data.to(dtype=self.compute_dtype)

    def all_gather_mod_bwd(self, mod, grad_output):
        self._in_backward = True

        if self.activation_checkpointing:
            # Recomputed checkpoint blocks already have weights materialized from
            # all_gather_mod_fwd; non-checkpointed modules (e.g. lm_head, embeddings)
            # are gathered on demand here.
            self._ensure_params_gathered(mod)
            return

        order = self.mod_order[id(mod)]
        if order.next_mod is None:
            for id_mod in self.all_gather_state:
                assert self.all_gather_state[id_mod] is GatherState.READY
            self.all_gather_all_params(mod, async_op=True)

        for pending_gather in self.all_gather_queue[id(mod)]:
            pending_gather.handle.wait()
            after_all_gather(
                pending_gather.param,
                pending_gather.buffer,
                pending_gather.param_meta,
                self.compute_dtype,
            )
        del self.all_gather_queue[id(mod)]
        self.all_gather_state[id(mod)] = GatherState.READY

        if order.prev_mod is not None:
            if order.next_mod is None:
                self.all_gather_all_params(order.prev_mod, async_op=True)
            prev_prev_mod = self.mod_order[id(order.prev_mod)].prev_mod
            if prev_prev_mod is not None:
                self.all_gather_all_params(prev_prev_mod, async_op=True)

    def reset_full_param(self, param, pm):
        empty_tensor = torch.empty(
            0, dtype=pm.dtype, device=pm.device, requires_grad=pm.requires_grad
        )
        param.data = empty_tensor

    def reset_full_param_grad(self, param, pm):
        if param.grad is not None:
            empty_tensor = torch.empty(
                0, dtype=pm.dtype, device=pm.device, requires_grad=param.grad.requires_grad
            )
            param.grad = None
            param.grad = empty_tensor

    def reset_replicate(self, param):
        if hasattr(param, "_saved_data_fwd") and param._saved_dtype != self.compute_dtype:
            param.data = param._saved_data_fwd
            if param.grad is not None:
                param.grad = param.grad.to(dtype=param._saved_dtype)
            del param._saved_data_fwd
            del param._saved_dtype

    def reset_mod_params(self, mod, inp, out):
        if self._in_backward:
            # Keep recomputed weights alive for this block's immediate backward;
            # reduce_scatter_grad will free them right after gradients are computed.
            return
        for i_local_p, p_name, pm in self.mod_id_local_p[id(mod)]:
            param = getattr(mod, p_name)
            self.reset_full_param(param, pm)

    def reduce_scatter_grad(self, param):
        assert param is not None

        i_local_p, pm = self.all_param_local[id(param)]
        assert param.numel() == pm.numel

        self.reset_full_param(param, pm)

        local_p = self.params[i_local_p]

        output_tensor = torch.empty(
            param.grad.numel() // self.world_size,
            dtype=param.grad.dtype,
            device=param.grad.device,
        )
        handle = dist.reduce_scatter_tensor(
            output_tensor, param.grad.view(-1), dist.ReduceOp.AVG, async_op=True
        )
        self.handles_full_params.append(
            PendingGradient(
                local_p=local_p,
                param=param,
                output_tensor=output_tensor,
                param_meta=pm,
                handle=handle,
            )
        )

        while len(self.handles_full_params) > 2:
            pg = self.handles_full_params.popleft()
            pg.handle.wait()
            if pg.local_p.grad is None:
                pg.local_p.grad = pg.output_tensor.to(dtype=pg.param_meta.dtype)
            else:
                pg.local_p.grad += pg.output_tensor.to(dtype=pg.param_meta.dtype)
            self.reset_full_param_grad(pg.param, pg.param_meta)

    def all_reduce_grad(self, param):
        handle = dist.all_reduce(param.grad, dist.ReduceOp.AVG, async_op=True)
        self.handles_replica.append(
            PendingGradient(
                local_p=None, param=param, output_tensor=None, param_meta=None, handle=handle
            )
        )

    def forward(self, *args, **kwargs):
        self._in_backward = False
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self):
        self._in_backward = False
        while len(self.handles_full_params) > 0:
            pg = self.handles_full_params.popleft()
            pg.handle.wait()
            if pg.local_p.grad is None:
                pg.local_p.grad = pg.output_tensor.to(dtype=pg.param_meta.dtype)
            else:
                pg.local_p.grad += pg.output_tensor.to(dtype=pg.param_meta.dtype)
            self.reset_full_param_grad(pg.param, pg.param_meta)

        for pg in self.handles_replica:
            pg.handle.wait()
            self.reset_replicate(pg.param)
        self.handles_replica.clear()

    def parameters(self, recurse=True):
        for param in self.params:
            yield param
        if recurse:
            for name, mod in self.module.named_modules():
                if isinstance(mod, (Embedding, Linear)):
                    continue
                for p_name, param in mod.named_parameters(recurse=False):
                    yield param
