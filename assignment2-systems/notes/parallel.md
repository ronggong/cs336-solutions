# Distributed Communication

gpu 2
1 0.14
10 0.21
100 0.67
1000 5.7 

gpu 4
1 0.23
10 0.50
100 1.0
1000 7.7

gpu 8
1 0.32
10 0.37
100 1.2
1000 8.7

For small tensors, the increase of the time is less than 2x, e.g. from 1 -> 10. For larger tensors, the increase of the time is more, 8x e.g. from 100 -> 1000. This might mean that small tensors, the speed is bound by interconnect latency, but for larger tensor it is bounded by bandwidth.

## Benchmark naive ddp

all time 0.6409142320044339, grad sync time 0.08491679700091481

with flatten and unflatten, grad sync time 0.08211542991921306

with overlap backward and grad sync, 0.5909659520257264

## With state shard

speed for 1 update: 0.5s, peak memory 38.6G, parameter 12.3G, opt 12.7G
speed for nonshared: 0.6s, peak memory 50.1G, parameter 12.3G, opt 24.1G

# FSDP

Requirements:
1. local params shard stored in each rank and works for the optimizer: use nn.parameters for local params.
2. full params gather for forward and backward, start gather the L layer when L-2 layer forward is finished. Or reversely for backward, start L-2 layer backward, when L is finished. Full params gathered in the module's param tensor. In forward_pre_hook
3. full params release when there are not reference to them, once after forward of the layer in forward hook, once when finishing backward of that layer, in accum grad hook, not in backward hook because it doesn't mean the gradients is ready.
4. gradients calculation during backward on the full params in the module, which should holds the grad and be part of the autograd graph.
5. gradients reduce and scatter to all ranks' local param before call optimizer: split the grad each local rank param grad
6. free all params' grad when the layer's reduce-scatter is done

module all params tensors and grad should be freed after the use to reduce memory peak.

reduce scatter should have a moving buffer, otherwise the grad of all layers will accumulate, cause memory peak.

Replica - non embedding or linear layers should be kept as they are in the module. We use all reduce for their gradients.

fsdp_counting:
a. FSDP will only allocate params / N size of memory for params and for gradients. So this will save 2 * params * (N-1) / N memory compared with the state shard.

# 8 Analyzing Parallelism Strategies

## alternate_ring_all_reduce
(N - 1) * S / W, because each sending uses S size.

## data_parallel_calcs
In all reduce, only weights grad are communicated. So when calculating the communication time, we only need calculate for the weights grad.
The communication time is independent of the batch size for feed forward.
The communication becomes bottleneck when the partition size N > 1 + BW/C.
B: batch size, W: communication egress in bytes/second, C: FLOPs/second. The sequence length

## fsdp_calcs
The backward communication time is the same as DP because we communicate for all params first by all gather, then all gradients by reduce scatter. But for FSDP, it needs also forward communication of parameters.
Both communication to computation threshold is 1 + BW/C

## tp_calcs
In the backward we need all reduce for the input gradient because each GPU has partial gradients of the input and we need complete gradients for it. We don't need to communicate weights grad, because the each gpu has only the partial weights.

For backward, when N > 1 + 3 W Dff / C, the communication becomes bottleneck. This means larger Dff, we can use more TP shard.

## fsdp_tp_calcs
the same gpu cannot do at the same time FSDP and TP, because TP needs to work on the non-FSDP divisible batch. If we have 8 gpus, we can for example use N_FSDP = 4 and N_TP = 2. This means we divide the overall batch to 4 sub batches, then every 2 gpus work on 1 sub batch with TP. So there is a problem that is how to choose N_FSDP and N_TP to have the best computation time. One principal could be we try to minimize the communication cost while make sure the training is not communication bounded. 
Once we have the formular of computation time and communication time of the FSDP + TP regarding N_FSDP and N_TP, N_GPU = N_FSDP * N_TP, we can find the relation between N_TP and N because we can replace N_FSDP by N_GPU / N_TP. Then we can calculate the minimum communication time relation between N_TP and N. Then we increase we can find an inequality of N at the threshold of computation time >= computation time.
Above is the case FSDP and TP cannot be overlapped. In reality, these two parallellism can be overlapped somehow. In the best case, we have the communication time is the max of T_FSDP and T_TP. The miminum communication time happens when T_FSDP = T_TP. From which we can have the optimial setting of N_FSDP and N_TP. Then from T_FSDP_comm < T_compute and T_TP_comm < T_compute, we can deduce two inequalites of N_FSDP and N_TP. Multiply these two inequalities we have the inequality of N.

# Leaderboard

2 A100 80G

compiled loss + compiled optimizer + triton attn forward: ctx_len max = 1024
+ triton attn backward: reduced 2GiB memory consumption, and make the training faster
+ lm head + loss fused (AI implemented it): 8192 ctx_len OOM
+ activation checkpointing (AI implemented it), runs transformer block.forward() again on the backward pass. It can process ctx_len = 32768, but at the cost of slower?