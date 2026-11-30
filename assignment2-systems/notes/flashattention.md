# FlashAttention

## Core idea
1. Reduce the transfer time between SRAM and HBM because HBM is one scale slower than SRAM.
2. Split Q, K, V in blocks and do the compuation on SRAM. Only transfer back the streaming stats and output back to the HBM.
3. Not save activations in forward pass, recompute them during backward because recomputation is faster and it's memory bounded.

## FlashAttention 1

In B.1 Memory-efficient forward pass. I think the basic idea is that we can process column by column, and this saves memory from O(N^2) -> O(N) + O(d)

## FlashAttention 2 impl

The impl has 2 parallel streams: batch and sequence length dim. One block is the (seq length tile, feature) matrix.

m is the rescaling factor of the accumulated softmax numerator. l is the accumulated softmax denominator.

It consumes much less forward memory than the pytorch version.

Change the tile size to 64 reduced the forward time to 0.25.

tile size = 64: forward 0.24566380109172314 backward time 1.7994088114937767
tile size = 128: forward 0.58, backward 2.15