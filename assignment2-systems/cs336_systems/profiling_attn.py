from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.attention_triton import attn_triton_fn
import yaml
import torch
import logging
from logging.handlers import RotatingFileHandler
import sys
from pathlib import Path
from timeit import default_timer as timer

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


def random_data_gen(batch_size, context_len, d_model, dtype, device):
    q = torch.rand((batch_size, context_len, d_model), dtype=dtype, device=device, requires_grad=True)
    k = torch.rand((batch_size, context_len, d_model), dtype=dtype, device=device, requires_grad=True)
    v = torch.rand((batch_size, context_len, d_model), dtype=dtype, device=device, requires_grad=True)

    return q, k, v

def mem_size(t):
    return t.numel() * t.element_size() / 1024 / 1024

from contextlib import nullcontext

def profiling_attn(conf_yaml, model_type, out_dir, do_sync, compiled):

    out_dir = Path(out_dir)

    logger = setup_logger(out_dir / 'log')

    logger.info(f"Do cuda sync {do_sync}")
    logger.info(f"compiled {compiled}")

    with open(conf_yaml, 'r') as f:
        conf = yaml.safe_load(f)

    train_conf = conf['train']

    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Found cuda device")
    else:
        device = torch.device("cpu")
        logger.info("Found cpu device")

    dtype = torch.bfloat16 if train_conf['dtype'] == 'bfloat16' else torch.float32

    attn = attn_triton_fn
    #attn = torch.compile(scaled_dot_product_attention) if compiled else scaled_dot_product_attention

    for d_model in [128]: # [16, 32, 64, 128]:
        for context_len in [16384]: # [256, 1024, 4096, 8192, 16384]:
            q, k, v = random_data_gen(8, context_len, d_model, dtype, device)

            y = torch.rand((8, context_len, d_model), dtype=dtype, device=device)

            for i in range(3):
                out = attn(q, k, v)
                loss = torch.mean((y-out)**2)
                loss.backward()
                #logger.info(f'q grad {q.grad}')
                q.grad, k.grad, v.grad = None, None, None

            forward_time = 0
            backward_time = 0

            for i in range(100):
                if do_sync:
                    torch.cuda.synchronize()
                    forward_start = timer()
                out = attn(q, k, v)
                torch.cuda.synchronize()

                if do_sync:
                    forward_end = timer()
                    forward_time += (forward_end - forward_start)

                logger.info(f'd_model {d_model} context_len {context_len} iter {i} forward allocated {torch.cuda.memory_allocated() / 1024 / 1024:.2f} MiB, reserved {torch.cuda.memory_reserved() / 1024 / 1024:.2f} MiB')

                loss = torch.mean((y - out)**2)

                if do_sync:
                    torch.cuda.synchronize()
                    backward_start = timer()
                loss.backward()
                torch.cuda.synchronize()
                if do_sync:
                    backward_end = timer()
                    backward_time += (backward_end - forward_start)

                logger.info(f'd_model {d_model} context_len {context_len} iter {i} backward allocated {torch.cuda.memory_allocated() / 1024 / 1024:.2f} MiB, reserved {torch.cuda.memory_reserved() / 1024 / 1024:.2f} MiB')

                #logger.info(f'q grad {q.grad}')
                q.grad, k.grad, v.grad = None, None, None


            if do_sync:
                if backward_start is not None:
                    logger.info(f'd_model {d_model} context_len {context_len} forward time {forward_time} backward time {backward_time}')
