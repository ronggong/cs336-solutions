# Profiling Experiment Notes

## CUDA kernel runtime: one model forward pass

### Measurement scope

- One model forward pass, **excluding loss calculation**.
- Tool: Nsight Systems, CUDA GPU Kernel Summary.
- Values below interpret the profiler’s commas as decimal separators.

### Recorded result

The kernel identified as having the highest cumulative GPU time was the BF16 elementwise division kernel.

| Metric | Value |
|---|---:|
| GPU kernel time share | 10.0% |
| Cumulative GPU time | 7.771 ms |
| Invocations | 12 |
| Average duration | 647.598 µs |
| Median duration | 646.558 µs |
| Minimum duration | 645.695 µs |
| Maximum duration | 649.950 µs |
| Standard deviation | 1.720 µs |

### Full kernel name

```text
void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::DivFunctor<c10::BFloat16>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)
```

### Source attribution

Based on my NVTX investigation, this kernel occurs during **softmax normalization within scaled dot-product attention**.

The observed attention-score tensor shape was **[64, 12, 512, 512]**.

### Remaining checks

- Record the capture identifier and model configuration: here we use a **small** model.
- Confirm the table covers exactly one model forward pass.
- Record the forward-plus-backward summary separately to determine whether the same kernel has the highest cumulative time in that scope: yes, the same kernal for backward pass.

### Float32

When using float32 for the model, I see the matmul kernels use 65% of the compute time. This means the GPU is slower with float32.

---

The **10.0%** is the share of summed GPU kernel durations in the report’s scope—not necessarily 10% of the forward pass’s wall-clock time.

In forward and backward, around 20% time spent on matmul kernels. For a full step, there is also 20% time spent on matmul kernels.

For element-wise kernels, forward: 64%, backward: 73% and full step: 71%.

In a scaled dot product, only 0.36ms spent on matmul and 1.8ms spent on softmax. matmul FLOPs is around 33.5m * 64 * 12 * 2.

Scaled dot product consumes much more FLOPs than element-wise mul.

## Mixed precision

On a H100 GPU, if we use `torch.autocast` I see model parameters are float32, activation after fc1 is float16, activation after ln is float32. Loss and gradients are float32. This is different than the cpu, where I see ln and loss are float16. This is because for CPU, these ops are not in the float32 lists. However, it doesn't mean the internally computation is done by float16.

bfloat16 speedup more for larger models. e.g. xl has 3.44x float32 -> bfloat16 speedup, while small only has 1.16x.

Optimizer doesn't benefit from the speedup because it works in float32.

## Memory profile

(a) bfloat16 mixed precision xl model context length 1024 forward has peak forward memory 30.8G. Full step has peak memory first at 30.8 for forward, then starts the backward. The memory drops because of releasing the activations while allocating for gradients. The optimzer starts to allocate the memory. We don't see the gradient memory release at the optimizer memory peak.

(b) 128 content length has foward peak 19.8G. Full step peak is 50.8G. So the context length only reduced the forward peak because of the attention score is quadratically to the context length.

(c) Using mixed precision I don't see forward peak memory or full step peak memory reduction. By contrary, I see tiny forward peak memory increase.

(e) Largest stack traces come from softmax. 128MiB

(f) From Nsight systems I see for one TransformerBlock, the allocated memory is 586 MiB. I cannot check the memory saved from an operation in Nsight Systems. I used `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)` and `traceback` to check the packed tensors. What I found are below tensors are packed:

```
1. x and the rsqrt tensors in the RMSNorm
2. x and rms in x = x * rms in the RMSNorm
3. weight and x in the RMSNorm
4. many intermediate tensors in the RoPE
5. Q and K in the scaled_dot_product
6. attention scores
7. torch.max, exp, sum and returned output of the attention weights softmax operations
8. V and attention weights in the final matmul
9. RMSNorm intermediate tensors for the feedforward
10. Intermediate tensors in SwiGLU
11. Many Linear layer intermediate tensors
```

Below are the packed tensor sizes:

```
RMS:
10 10 10
10 10 10
= 60

attn
Q K V:
12.5 5 12.5 5 12.5 5 = 52.5
output proj
12.5 5 = 17.5

scaled dot product:
5 5 1 5 64 = 80
SoftMax 128 128 = 256

SwiGLU 50 5 20 20 20 50 5 20 20 50 20 = 280
```

In total 746, largest is from scaled_dot_product=336, then SwiGLU=280, then RMSNorm.

746 > 586, which means some of them are pre-allocated or reused memory?

Regarding the gradients allocation during the backward, I have a profiling for only one tranformer block forward and backward pass. I see 400MiB memory allocated for gradients.

A compiled transformer block uses 2x less memory for the packed tensors.

### Gradient checkpointing

(a) The strategy that minimizes the peak activation memory should be the prefix recursive checkpointing, i.e. checkpoint(block(n-1)checkpoint(prefix(n-1))). This recomputes the cross-boundaries inputs, as well as each block internal activations.

```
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
```

Although this method will recomputes N**2 block activations, as the innermost block activations would be recomputed N times.

(b) I found for xl model config 36 blocks, checkpointing each block has the least peak memory. My assumption is the block internal activation predominates over the cross-boundaries input memory. 2048 context length also has the least memory with checkpointing each block.

### pytorch_attention
A lot of memory are spend on holding the saved activations for the backward. Especially the attention scores and the softmax intermediates.

Make the attention as one operation without saving any activations.

The 100 times forwards are 2.46s.
The 100 times backwards are 5.65s.

After compile 
the forward time becomes 0.79s
the backward time becomes 1.85s

Entire model:
no compile
forward time 0.05447042407467961, backward time 0.13619449001271278, opt time 0.16638653597328812
compile
forward time 0.024355370000193943, backward time 0.07340773499981879, opt time 0.16746034800053167

