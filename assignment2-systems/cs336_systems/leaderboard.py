import torch
import triton
import cs336_basics
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.model import BasicsTransformerLM
from cs336_systems.optimizer import AdamW
from tests.common import _setup_process_group
from cs336_systems.fsdp import FSDP
import torch.distributed as dist
from contextlib import nullcontext

import torch.nn as nn
from cs336_basics.model import RotaryEmbedding, Linear
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor
import warnings
from cs336_systems.attention_triton import attn_triton_fn
from cs336_systems.fused_lm_head_ce import fused_lm_head_cross_entropy

class CausalMultiHeadSelfAttentionTriton(nn.Module):
    """Multi-Head Self-Attention

    This function implements section 3.2.2 of the Transformer paper. In particular,
    given an input tensor of shape `(batch_size, sequence_length, d_model)`, we project
    it to create queries, keys, and values, and then perform causal multi-headed attention with
    those queries, keys, and values.

    Args:
        d_model: int
            The dimensionality of the model embeddings and sublayer outputs.
        num_heads: int
            Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.

    Returns:
        Tensor of shape `(batch_size, sequence_length, d_model)`.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        positional_encoder: RotaryEmbedding | None = None,
    ):
        super().__init__()
        if positional_encoder is None:
            warnings.warn("No positional encoder provided", stacklevel=2)
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads

        self.d_k = d_model // num_heads
        self.d_v = self.d_k

        self.q_proj = Linear(self.d_model, self.num_heads * self.d_k)
        self.k_proj = Linear(self.d_model, self.num_heads * self.d_k)
        self.v_proj = Linear(self.d_model, self.num_heads * self.d_v)

        self.output_proj = Linear(self.num_heads * self.d_v, self.d_model)

        self.positional_encoder: RotaryEmbedding | None = positional_encoder  # RoPE

    def forward(
        self, x: Float[Tensor, " ... seq d_k"], token_positions: Int[Tensor, " ... seq"] | None = None
    ) -> Float[Tensor, " ... seq d_v"]:
        """
        Args:
            x: The input to perform multi-headed self-attention on.
            positional_ids: The positional indices along the sequence dimension of the input embeddings.

        Returns:
            Self-attention outputs.
        """
        *batch_dims, sequence_length, d_model = x.size()
        assert d_model == self.d_model

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Take apart each head from the embedding dimension of Q, K, V to shape (..., num_heads, seq_len, d_k).
        Q, K, V = (
            rearrange(X, "... seq (heads d) -> ... heads seq d", heads=self.num_heads)
            for X in (Q, K, V)
        )  # fmt: skip

        if self.positional_encoder is not None:  # RoPE is enabled
            if token_positions is not None:  # We got explicit position ids
                # Duplicate token positions for each head
                token_positions = rearrange(token_positions, "... seq -> ... 1 seq")

            Q = self.positional_encoder(Q, token_positions).to(dtype=x.dtype)
            K = self.positional_encoder(K, token_positions).to(dtype=x.dtype)

        ## Construct causal mask
        #iota = torch.arange(sequence_length, device=x.device)
        #qi = rearrange(iota, "query -> query 1")
        #kj = rearrange(iota, "key   -> 1   key")
        #causal_mask = qi >= kj  # (query, key)
        #causal_mask = causal_mask.__getitem__((None,) * len(batch_dims) + (...,))  # Add appropriate leading dimensions

        Q, K, V = (
            rearrange(X, "... seq d -> (...) seq d")
            for X in (Q, K, V)
        )  # fmt: skip

        # Shape: (..., num_heads, sequence_length, d_k)
        #attn_output = scaled_dot_product_attention(K=K, Q=Q, V=V, mask=causal_mask)
        attn_output = attn_triton_fn(Q, K, V, True)

        # Concatenate the attention output from all heads.
        # (..., sequence_length, num_heads * d_v).
        attn_output = rearrange(attn_output.reshape(*batch_dims, self.num_heads, sequence_length, self.d_v), "... heads seq d_v -> ... seq (heads d_v)", heads=self.num_heads).contiguous()

        # Apply the output projection
        output = self.output_proj(attn_output)
        return output

cs336_basics.model.CausalMultiHeadSelfAttention = CausalMultiHeadSelfAttentionTriton

class FusedLMHeadCrossEntropy(Linear):
    def forward(self, x: Tensor, targets: Tensor | None = None) -> Tensor:
        if targets is None:
            return super().forward(x)
        return fused_lm_head_cross_entropy(x, self.weight, targets)

class FusedBasicsTransformerLM(BasicsTransformerLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        d_out, d_in = self.lm_head.weight.shape
        self.lm_head = FusedLMHeadCrossEntropy(d_in, d_out)

    def forward(self, x: Tensor, targets: Tensor | None = None) -> Tensor:
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        return self.lm_head(x, targets)

class Config:
    ctx_len = 8192 #32768
    vocab_size = 151936
    d_model = 4096
    d_ff = 11008
    num_layers = 34
    num_heads = 32
    torch_dtype = torch.bfloat16
    is_causal = True
    batch_size = 2
    warmup = 100 # 10_000
    rep = 500 # 30_000
cfg = Config()

def test_timing_forward_backward(rank, world_size):
    if cfg.torch_dtype == torch.float32:
        context = nullcontext()
    else:
        context = torch.autocast(device_type="cuda", dtype=cfg.torch_dtype)
    device = _setup_process_group(rank=rank, world_size=world_size, backend="nccl")
    x, y = torch.randint(high=cfg.vocab_size, size=(2, cfg.batch_size, cfg.ctx_len))
    assert x.size(0) % world_size == 0
    local_bs = int(y.size(0) / world_size)

    offset = rank * local_bs
    ddp_x = x[offset : offset + local_bs, ...].to(device)
    ddp_y = y[offset : offset + local_bs, ...].to(device)
    
    #model = BasicsTransformerLM(context_length=cfg.ctx_len,
    #                            vocab_size=cfg.vocab_size,
    #                            d_model=cfg.d_model,
    #                            d_ff=cfg.d_ff,
    #                            num_layers=cfg.num_layers,
    #                            num_heads=cfg.num_heads)
    model = FusedBasicsTransformerLM(context_length=cfg.ctx_len,
                                vocab_size=cfg.vocab_size,
                                d_model=cfg.d_model,
                                d_ff=cfg.d_ff,
                                num_layers=cfg.num_layers,
                                num_heads=cfg.num_heads)
    model.to(device)

    model = FSDP(model, compute_dtype=cfg.torch_dtype)

    optimizer = AdamW(model.parameters())

    #compiled_cross_entropy = torch.compile(cross_entropy)

    signal = torch.ones(1, device=device)
    def train_step():

        dist.broadcast(signal, src=0)
        if signal.item() == 0:
            return
        torch.cuda.reset_peak_memory_stats()

        optimizer.zero_grad(set_to_none=True)
        with context:
            #res = model(ddp_x)
            #loss = compiled_cross_entropy(res, ddp_y)
            loss = model(ddp_x, targets=ddp_y)
        loss.backward()
        loss = None
        model.finish_gradient_synchronization()
        optimizer.step()
        
        torch.cuda.synchronize()
        print(f'rank {rank}: {torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024} GiB, {torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024} GiB', flush=True)
    if rank == 0:
        timing_results = triton.testing.do_bench(train_step, rep=cfg.rep, warmup=cfg.warmup)
        signal = torch.zeros(1, device=device)
        dist.broadcast(signal, src=0)
    else:
        while True:
            if signal.item() == 0:
                break
            train_step()

    if rank == 0:
        print(timing_results, flush=True)

    dist.destroy_process_group()

if __name__ == '__main__':
    import torch.multiprocessing as mp

    world_size = 2
    mp.spawn(
        test_timing_forward_backward,
        args=(world_size,),
        nprocs=world_size,
        join=True,
    )