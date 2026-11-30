from cs336_basics.model import BasicsTransformerLM, TransformerBlock, RotaryEmbedding
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import clip_gradient, cross_entropy
import cs336_basics
import yaml
import torch
import logging
from logging.handlers import RotatingFileHandler
import sys
from pathlib import Path
from timeit import default_timer as timer

import torch.cuda.nvtx as nvtx
from jaxtyping import Bool, Float
from torch import Tensor
from cs336_basics.model import softmax
from einops import einsum
import math
from contextlib import nullcontext

@nvtx.range("scaled dot product attention")
def annotated_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """Scaled dot-product attention.

    This function implements Eq. 1 of the Transformer paper.

    Args:
        Q: Tensor of queries, may have any number of leading dimensions.
        K: Tensor of keys, sharing leading dimensions with Q.
        V: Tensor of values, sharding leading dimensions with Q and K.
        mask: An (optional) mask of shape (..., seq_len, seq_len).
            Attention scores for positions with a mask value of `False` should
            be masked out, i.e., not affect the softmaxed attention probabilities.

    Returns:
        torch.FloatTensor of shape (..., seq_len, value_dimension)
        with the output of running your scaled dot product attention
        implementation with the provided key, query, and value tensors.
    """

    d_k = K.shape[-1]
    with nvtx.range("computing attention scores"):
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)

    if mask is not None:
        attention_scores = torch.where(mask, attention_scores, float("-inf"))

    with nvtx.range("compute softmax"):
        attention_weights = softmax(attention_scores, dim=-1)  # Softmax over the key dimension

    with nvtx.range("final matmul"):
        return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


#cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention

def setup_logger(log_file):
    """
    Sets up a logger with a custom format and outputs to both console and file.
    """
    logger = logging.getLogger("cs336")
    logger.setLevel(logging.DEBUG)  # Capture all levels: DEBUG and above

    # Prevent adding handlers multiple times if setup_logger() is called again
    if logger.hasHandlers():
        logger.handlers.clear()

    # Define log format
    log_format = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(filename)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)  # Console shows INFO and above
    console_handler.setFormatter(log_format)

    # File handler with rotation (max 1MB per file, keep 3 backups)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=20_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)  # File logs everything
    file_handler.setFormatter(log_format)

    # Add handlers to logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.propagate = False

    return logger



def random_data_gen(vocab_size, batch_size, context_len, device):
    x = torch.randint(0, vocab_size, (batch_size, context_len), dtype=torch.int64, device=device)
    y = torch.randint(0, vocab_size, (batch_size, context_len), dtype=torch.int64, device=device)
    return x, y

def timer_call(step):
    if step < 10:
        return
    return timer()

def profiling(conf_yaml, model_type, out_dir, do_sync, profile_memory):

    out_dir = Path(out_dir)

    logger = setup_logger(out_dir / 'log')

    logger.info(f"Do cuda sync {do_sync}")
    logger.info(f"profile memory {profile_memory}")

    with open(conf_yaml, 'r') as f:
        conf = yaml.safe_load(f)

    model_conf = conf[model_type]
    train_conf = conf['train']

    model = BasicsTransformerLM(vocab_size=train_conf['vocab_size'],
                                context_length=model_conf['context_len'],
                                d_model=model_conf['d_model'],
                                num_layers=model_conf['num_layers'],
                                num_heads=model_conf['num_heads'],
                                d_ff=model_conf['d_ff'])

    model = torch.compile(model)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Found cuda device")
        model.to(device=device)
    else:
        device = torch.device("cpu")
        logger.info("Found cpu device")

    dtype = torch.bfloat16 if train_conf['dtype'] == 'bfloat16' else torch.float32

    if dtype == torch.float32:
        context = nullcontext()
    else:
        context = torch.autocast(device_type="cuda", dtype=dtype)

    opt = AdamW(model.parameters())

    for i in range(11):
        x, y = random_data_gen(train_conf['vocab_size'], train_conf['batch_size'], model_conf['context_len'], device)

        if profile_memory and i == 0:
            torch.cuda.memory._record_memory_history(max_entries=1000000)

        if do_sync:
            torch.cuda.synchronize()
            forward_start = timer_call(i)

        #if i == 0:
        #    torch.cuda.synchronize()
        #    torch.cuda.cudart().cudaProfilerStart()
            
        with context:
            logits = model(x)
        

        if do_sync:
            torch.cuda.synchronize()
            forward_end = timer_call(i)

        loss = cross_entropy(logits, y)

        if do_sync:
            torch.cuda.synchronize()
            backward_start = timer_call(i)

        loss.backward()

        if do_sync:
            torch.cuda.synchronize()
            backward_end = timer_call(i)

        clip_gradient(model.parameters(), train_conf['grad_clip'])

        if do_sync:
            torch.cuda.synchronize()
            opt_start = timer_call(i)
        
        opt.step()

        #if i == 0:
        #    torch.cuda.synchronize()
        #    torch.cuda.cudart().cudaProfilerStop()

        if profile_memory and i == 0:
            torch.cuda.memory._dump_snapshot( out_dir / "memory_snapshot.pickle")

            torch.cuda.memory._record_memory_history(enabled=None)
        
        if do_sync:
            torch.cuda.synchronize()
            opt_end = timer_call(i)

            if forward_start is not None:
                logger.info(f'forward time {forward_end-forward_start}, backward time {backward_end-backward_start}, opt time {opt_end-opt_start}')

def random_data_gen_transformer_block(batch_size, context_len, d_model, dtype, device):
    x = torch.rand((batch_size, context_len, d_model), dtype=dtype, device=device)
    y = torch.rand((batch_size, context_len, d_model), dtype=dtype, device=device)
    return x, y

import traceback

def mem_size(t):
    return t.numel() * t.element_size() / 1024 / 1024

total_size = 0
def pack_hook(t):
    if isinstance(t, torch.nn.Parameter):
        return t

    global total_size
    total_size += mem_size(t)
    shape, dtype, grad_fn = t.shape, t.dtype, t.grad_fn
    print(f"Saving residual: {shape=}, {dtype=}, {grad_fn=}", file=sys.stdout, flush=True)
    #traceback.print_list(traceback.extract_stack()[-10:-1], file=sys.stdout)
    #sys.stdout.flush()
    return t

def unpack_hook(t):
    shape, dtype, grad_fn = t.shape, t.dtype, t.grad_fn
    print(f"Loading residual: {shape=}, {dtype=}, {grad_fn=}")
    return t

from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint

def profiling_transformer_block(conf_yaml, model_type, out_dir, do_sync, profile_memory):

    out_dir = Path(out_dir)

    logger = setup_logger(out_dir / 'log')

    logger.info(f"Do cuda sync {do_sync}")
    logger.info(f"profile memory {profile_memory}")

    with open(conf_yaml, 'r') as f:
        conf = yaml.safe_load(f)

    model_conf = conf[model_type]
    train_conf = conf['train']
    d_model = model_conf['d_model']
    num_heads = model_conf['num_heads']
    d_ff = model_conf['d_ff']

    d_head = d_model // num_heads

    rope = RotaryEmbedding(model_conf['context_len'], d_head, 10_000.0)

    model = torch.nn.ModuleList([
        TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, positional_encoder=rope)
        for _ in range(32)
    ])

    blocks = list(model)

    def prefix(x0, n):
        if n == 0:
            return x0

        # Checkpoint the entire preceding prefix, not individual blocks.
        h = checkpoint(
            lambda z: prefix(z, n - 1),
            x0,
            use_reentrant=False,
        )
        return blocks[n - 1](h)

    def checkpointed_layers(x, blocks, k):
        for start in range(0, len(blocks), k):
            group = tuple(blocks[start:start + k])

            def run_group(z, group=group):  # Bind this group for backward.
                for block in group:
                    z = block(z)           # No checkpoint inside.
                return z

            x = checkpoint(run_group, x, use_reentrant=False)
        return x

    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Found cuda device")
        model.to(device=device)
    else:
        device = torch.device("cpu")
        logger.info("Found cpu device")

    dtype = torch.bfloat16 if train_conf['dtype'] == 'bfloat16' else torch.float32

    if dtype == torch.float32:
        context = nullcontext()
    else:
        context = torch.autocast(device_type="cuda", dtype=dtype)

    for i in range(1):
        x, y = random_data_gen_transformer_block(
            train_conf['batch_size'],
            model_conf['context_len'],
            model_conf['d_model'],
            dtype,
            device
        )

        if profile_memory and i == 0:
            torch.cuda.memory._record_memory_history(max_entries=1000000)

        if do_sync:
            torch.cuda.synchronize()
            forward_start = timer_call(i)

        #if i == 0:
        #    torch.cuda.synchronize()
        #    torch.cuda.cudart().cudaProfilerStart()
            
        with context:
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
                #logits = checkpoint(lambda z: prefix(z, len(blocks)), x, use_reentrant=False)
                #logits = checkpoint(model, x, use_reentrant=False)
                #for layer in blocks:
                #    x = layer(x)
                #logits = x
                logits = checkpointed_layers(x, blocks, 3)

        print(f"Total size of saved tensors in single TransformerBlock: {total_size:.2f} MiB")
        
        if do_sync:
            torch.cuda.synchronize()
            forward_end = timer_call(i)

        loss = torch.sum((y - logits)**2)

        if do_sync:
            torch.cuda.synchronize()
            backward_start = timer_call(i)

        loss.backward()
        
        #if i == 0:
        #    torch.cuda.synchronize()
        #    torch.cuda.cudart().cudaProfilerStop()

        if profile_memory and i == 0:
            torch.cuda.memory._dump_snapshot( out_dir / "memory_snapshot_transformer_block.pickle")

            torch.cuda.memory._record_memory_history(enabled=None)
        
        if do_sync:
            torch.cuda.synchronize()
            backward_end = timer_call(i)

            if forward_start is not None:
                logger.info(f'forward time {forward_end-forward_start}, backward time {backward_end-backward_start}')