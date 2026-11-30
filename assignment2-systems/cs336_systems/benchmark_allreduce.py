import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from timeit import default_timer as timer


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def distributed_demo(rank, world_size):
    setup(rank, world_size)

    print(f'device count {torch.cuda.device_count()}', flush=True)
    print(f'current device {torch.cuda.current_device()}', flush=True)

    one_mb = 1000**2
    for tz in (one_mb, 10*one_mb, 100*one_mb, 1000*one_mb):
        s = int(tz / 4)
        data = torch.rand((s,), dtype=torch.float32).to("cuda")
        print(f"rank {rank} data (before all-reduce) device {data.device}: {data.size(0) * 4 / 1000 / 1000} MB", flush=True)

        for i in range(6):
            timings = [0 for _ in range(world_size)]
            start = timer()
            dist.all_reduce(data, async_op=False)
            torch.cuda.synchronize()
            reduce_time = timer() - start
            dist.all_gather_object(timings, reduce_time)
            if rank == 0:
                print(f"{i} data size {tz / 1000 / 1000} MB, all reduce avg time {sum(timings) / world_size}")

if __name__ == "__main__":
    world_size = 8
    mp.spawn(fn=distributed_demo, args=(world_size, ), nprocs=world_size, join=True)