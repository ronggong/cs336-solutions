import torch
import triton
import triton.language as tl


@triton.jit
def _fused_ce_fwd_bwd_inplace_kernel(
    Logits_ptr,
    Y_ptr,
    Loss_ptr,
    Inv_n_valid_ptr,
    V,
    stride_ln,
    stride_y,
    ignore_index,
    WRITE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Fused cross-entropy forward + in-place backward over a chunk of logits.

    Each program processes one token row of length V:
      1. Online-softmax pass to compute logsumexp(z) and per-token loss.
      2. (Optional) In-place overwrite of the row with (softmax(z) - one_hot(y)) * inv_n_valid.
    """
    row = tl.program_id(0).to(tl.int64)
    row_ptr = Logits_ptr + row * stride_ln
    y_i = tl.load(Y_ptr + row * stride_y)
    out_dtype = Logits_ptr.dtype.element_ty

    if y_i == ignore_index:
        tl.store(Loss_ptr + row, 0.0)
        if WRITE_GRAD:
            zeros = tl.zeros((BLOCK_V,), dtype=out_dtype)
            for v_start in range(0, V, BLOCK_V):
                offs_v = v_start + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + offs_v, zeros, mask=offs_v < V)
        return

    # Pass 1: online logsumexp across the vocabulary
    m_i = -float("inf")
    l_i = 0.0
    for v_start in range(0, V, BLOCK_V):
        offs_v = v_start + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        z = tl.load(row_ptr + offs_v, mask=mask_v, other=-float("inf")).to(tl.float32)
        m_block = tl.max(z, axis=0)
        m_new = tl.maximum(m_i, m_block)
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(z - m_new), axis=0)
        m_i = m_new

    lse = m_i + tl.log(l_i)
    z_target = tl.load(row_ptr + y_i).to(tl.float32)
    tl.store(Loss_ptr + row, lse - z_target)

    # Pass 2: overwrite logits row in-place with dL/dz
    if WRITE_GRAD:
        inv_n_valid = tl.load(Inv_n_valid_ptr)
        for v_start in range(0, V, BLOCK_V):
            offs_v = v_start + tl.arange(0, BLOCK_V)
            mask_v = offs_v < V
            z = tl.load(row_ptr + offs_v, mask=mask_v, other=-float("inf")).to(tl.float32)
            p = tl.exp(z - lse)
            g = tl.where(offs_v == y_i, p - 1.0, p) * inv_n_valid
            tl.store(row_ptr + offs_v, g.to(out_dtype), mask=mask_v)


class FusedLMHeadCrossEntropyFunction(torch.autograd.Function):
    """Chunked fused LM head + cross-entropy with immediate fused backward in forward().

    Processes tokens in chunks of size `chunk_size` so logits peak memory is bounded at
    O(chunk_size * V) instead of O(N * V). For each chunk:
      1. Computes logits via cuBLAS (`x_chunk @ weight.T`) into a reused scratch buffer.
      2. Runs a single fused Triton kernel to compute chunk loss and overwrite the scratch
         buffer in-place with `dlogits`.
      3. Immediately accumulates `dX` and `dW` via cuBLAS directly in compute dtype.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        assert x.is_cuda and weight.is_cuda and targets.is_cuda, "All inputs must be CUDA tensors"
        assert weight.ndim == 2, f"Expected weight of shape (V, D), got {tuple(weight.shape)}"
        assert x.shape[-1] == weight.shape[1], (
            f"Hidden dim mismatch: x has {x.shape[-1]}, weight has {weight.shape[1]}"
        )
        assert x.shape[:-1] == targets.shape, (
            f"Batch/seq shape mismatch: x has {tuple(x.shape[:-1])}, targets has {tuple(targets.shape)}"
        )
        assert chunk_size > 0, f"chunk_size must be positive, got {chunk_size}"

        orig_x_shape = x.shape
        orig_x_dtype = x.dtype
        orig_w_dtype = weight.dtype

        if torch.is_autocast_enabled("cuda"):
            compute_dtype = torch.get_autocast_dtype("cuda")
        else:
            compute_dtype = torch.promote_types(orig_x_dtype, orig_w_dtype)

        V, D = weight.shape
        N = targets.numel()

        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dw = bool(ctx.needs_input_grad[1])
        need_grad = compute_dx or compute_dw

        if N == 0:
            loss = torch.zeros((), device=x.device, dtype=torch.float32)
            dx = torch.zeros_like(x) if compute_dx else None
            dw = torch.zeros_like(weight) if compute_dw else None
            ctx.save_for_backward(dx, dw)
            return loss

        x_2d = x.reshape(N, D)
        if x_2d.dtype != compute_dtype:
            x_2d = x_2d.to(compute_dtype)
        x_2d = x_2d.contiguous()

        w_2d = weight
        if w_2d.dtype != compute_dtype:
            w_2d = w_2d.to(compute_dtype)
        w_2d = w_2d.contiguous()

        y_1d = targets.reshape(N).contiguous()

        valid_mask = y_1d != ignore_index
        n_valid = valid_mask.sum()
        inv_n_valid = torch.where(
            n_valid > 0,
            1.0 / n_valid.clamp(min=1).to(torch.float32),
            torch.zeros((), device=x.device, dtype=torch.float32),
        )

        eff_chunk = min(N, chunk_size)
        logits_buf = torch.empty((eff_chunk, V), device=x.device, dtype=compute_dtype)
        losses_buf = torch.empty((eff_chunk,), device=x.device, dtype=torch.float32)

        dx_buf = torch.empty((N, D), device=x.device, dtype=compute_dtype) if compute_dx else None
        dw_buf = torch.empty((V, D), device=x.device, dtype=compute_dtype) if compute_dw else None

        loss_sum = torch.zeros((), device=x.device, dtype=torch.float32)

        BLOCK_V = 4096
        w_t = w_2d.T

        for start in range(0, N, eff_chunk):
            end = min(start + eff_chunk, N)
            cur_n = end - start

            x_chunk = x_2d[start:end]
            y_chunk = y_1d[start:end]
            logits_chunk = logits_buf[:cur_n]
            losses_chunk = losses_buf[:cur_n]

            torch.mm(x_chunk, w_t, out=logits_chunk)

            _fused_ce_fwd_bwd_inplace_kernel[(cur_n,)](
                logits_chunk,
                y_chunk,
                losses_chunk,
                inv_n_valid,
                V,
                logits_chunk.stride(0),
                y_chunk.stride(0),
                ignore_index,
                WRITE_GRAD=need_grad,
                BLOCK_V=BLOCK_V,
                num_warps=8,
            )

            loss_sum += losses_chunk.sum()

            if compute_dx:
                torch.mm(logits_chunk, w_2d, out=dx_buf[start:end])

            if compute_dw:
                if start == 0:
                    torch.mm(logits_chunk.T, x_chunk, out=dw_buf)
                else:
                    dw_buf.addmm_(logits_chunk.T, x_chunk, beta=1.0, alpha=1.0)

        del logits_buf, losses_buf

        loss = loss_sum * inv_n_valid

        dx = None
        if compute_dx:
            dx = dx_buf if dx_buf.dtype == orig_x_dtype else dx_buf.to(orig_x_dtype)
            dx = dx.reshape(orig_x_shape)

        dw = None
        if compute_dw:
            dw = dw_buf if dw_buf.dtype == orig_w_dtype else dw_buf.to(orig_w_dtype)

        ctx.save_for_backward(dx, dw)
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        dx, dw = ctx.saved_tensors
        if dx is not None:
            dx = dx * grad_output.to(dx.dtype)
        if dw is not None:
            dw = dw * grad_output.to(dw.dtype)
        return dx, dw, None, None, None


def fused_lm_head_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute cross-entropy loss directly from hidden states and LM head weights.

    Args:
        x: Hidden states of shape (..., d_model).
        weight: LM head weight matrix of shape (vocab_size, d_model).
        targets: Target token indices of shape (...).
        ignore_index: Target value to ignore in loss and gradient computation.
        chunk_size: Number of tokens per chunk (bounds logits scratch memory to
            chunk_size * vocab_size elements).

    Returns:
        Scalar mean cross-entropy loss (float32).
    """
    return FusedLMHeadCrossEntropyFunction.apply(x, weight, targets, ignore_index, chunk_size)
