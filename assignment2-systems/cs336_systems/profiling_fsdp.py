from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import clip_gradient, cross_entropy
import yaml
import torch
import logging
from logging.handlers import RotatingFileHandler
import sys
from pathlib import Path
from timeit import default_timer as timer

from contextlib import nullcontext

from tests.common import _setup_process_group
from cs336_systems.fsdp import FSDP
import torch.distributed as dist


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



def random_data_gen(vocab_size, batch_size, context_len):
    x = torch.randint(0, vocab_size, (batch_size, context_len), dtype=torch.int64)
    y = torch.randint(0, vocab_size, (batch_size, context_len), dtype=torch.int64)
    return x, y

def timer_call(step):
    if step < 10:
        return
    return timer()

def profiling(rank, world_size, conf_yaml, model_type, out_dir, do_sync, profile_memory):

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

    device = _setup_process_group(rank=rank, world_size=world_size, backend="nccl")

    dist.barrier()

    model.to(device)    
    
    #model = torch.compile(model)

    dtype = torch.bfloat16 if train_conf['dtype'] == 'bfloat16' else torch.float32

    model = FSDP(model, compute_dtype=dtype)

    if dtype == torch.float32:
        context = nullcontext()
    else:
        context = torch.autocast(device_type="cuda", dtype=dtype)

    opt = AdamW(model.parameters())
    #opt = OptStateShard(model.parameters(), AdamW)

    for i in range(15):
        opt.zero_grad(set_to_none=True)

        x, y = random_data_gen(train_conf['vocab_size'], train_conf['batch_size'], model_conf['context_len'])

        assert x.size(0) % world_size == 0
        local_bs = int(y.size(0) / world_size)

        offset = rank * local_bs
        ddp_x = x[offset : offset + local_bs, ...].to(device)
        ddp_y = y[offset : offset + local_bs, ...].to(device)

        if rank == 0 and profile_memory and i == 0:
            torch.cuda.memory._record_memory_history(max_entries=1000000)

        if do_sync:
            torch.cuda.synchronize()
            forward_start = timer_call(i)

        if i == 11:
            if rank == 0:
                torch.cuda.cudart().cudaProfilerStart()
            dist.barrier()
            torch.cuda.synchronize()
            
        with context:
            logits = model(ddp_x)
        

        #if do_sync:
        #    torch.cuda.synchronize()
        #    forward_end = timer_call(i)

        loss = cross_entropy(logits, ddp_y)

        logits = None

        #if do_sync:
        #    torch.cuda.synchronize()
        #    backward_start = timer_call(i)


        loss.backward()

        #if do_sync:
        #    torch.cuda.synchronize()
        #    backward_end = timer_call(i)

        model.finish_gradient_synchronization()
        
        #if do_sync:
        #    torch.cuda.synchronize()
        #    grad_end = timer_call(i)

        clip_gradient(model.parameters(), train_conf['grad_clip'])

        #if do_sync:
        #    torch.cuda.synchronize()
        #    opt_start = timer_call(i)
        
        opt.step()

        if i == 11:
            dist.barrier()
            torch.cuda.synchronize()
            if rank == 0:
                torch.cuda.cudart().cudaProfilerStop()

        if rank == 0 and profile_memory and i == 1:
            torch.cuda.memory._dump_snapshot( out_dir / "memory_snapshot.pickle")

            torch.cuda.memory._record_memory_history(enabled=None)
        
        if do_sync:
            torch.cuda.synchronize()
            opt_end = timer_call(i)

            if rank == 0 and forward_start is not None:
                logger.info(f'all time {opt_end - forward_start}')
                #logger.info(f'grad time {grad_end-backward_end}')

if __name__ == '__main__':
    import argparse
    import torch.multiprocessing as mp

    parser = argparse.ArgumentParser()
    parser.add_argument("conf_yaml")
    parser.add_argument("model_type")
    parser.add_argument("out_dir")
    parser.add_argument("--do_sync", action="store_true")
    parser.add_argument("--profile_memory", action="store_true")
    args = parser.parse_args()

    world_size = 2
    mp.spawn(
        profiling,
        args=(world_size, args.conf_yaml, args.model_type, args.out_dir, args.do_sync, args.profile_memory),
        nprocs=world_size,
        join=True,
    )
