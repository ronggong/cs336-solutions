import torch
import triton
import math
import triton.language as tl


@triton.jit
def flash_fwd_kernel(Q_ptr, K_ptr, V_ptr,
O_ptr, L_ptr,
stride_qb, stride_qq, stride_qd,
stride_kb, stride_kk, stride_kd,
stride_vb, stride_vk, stride_vd,
stride_ob, stride_oq, stride_od,
stride_lb, stride_lq,
N_QUERIES, N_KEYS,
scale,
D: tl.constexpr,
Q_TILE_SIZE: tl.constexpr,
K_TILE_SIZE: tl.constexpr,
is_causal: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D),
            strides=(stride_kk, stride_kd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )
    V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D),
            strides=(stride_vk, stride_vd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    o = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), value=-float("inf"), dtype=tl.float32)
    for i in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):

        # (Q_TILE_SIZE, D)
        q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        # (K_TILE_SIZE, D)
        k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        # (K_TILE_SIZE, D)
        v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
        #if query_tile_index == 0 and batch_index == 0 and i == 0:
        #    tl.device_print('q', q)
        #    tl.device_print('k', k)
        #    tl.device_print('v', v)
        # (Q_TILE_SIZE, K_TILE_SIZE)
        s = tl.dot(q, tl.trans(k, (1, 0))) * scale

        if is_causal:
            q_range = tl.arange(0, q.shape[0]) + query_tile_index * Q_TILE_SIZE
            k_range = tl.arange(0, k.shape[0]) + i * K_TILE_SIZE
            mask = q_range[:, None] >= k_range[None, :]
            s = tl.where(mask, s, -1e6)
        #if query_tile_index == 0 and batch_index == 0 and i == 0:
        #    tl.device_print('s', s)
        m_new = tl.maximum(m, tl.max(s, axis=-1))
        #if query_tile_index == 0 and batch_index == 0 and i == 0:
        #    tl.device_print('m_new', m_new)
        mdiff = tl.exp(m - m_new)
        m = m_new
        # (Q_TILE_SIZE, K_TILE_SIZE)
        p = tl.exp(s - m_new[:, None])
        #if query_tile_index == 0 and batch_index == 0 and i == 0:
        #    tl.device_print('p', p)
        # (Q_TILE_SIZE)
        l = mdiff*l + tl.sum(p, axis=-1)
        #if query_tile_index == 0 and batch_index == 0 and i == 0:
        #    tl.device_print('l', l)
        o = tl.dot(p.to(dtype=v.dtype), v, acc=mdiff[:, None]*o)
        #if query_tile_index == 0 and batch_index == 0 and i == 0:
        #    tl.device_print('o', o)

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
    inv_l = 1 / l
    o = inv_l[:, None]*o
    l = m + tl.log(l)
    tl.store(O_block_ptr, o.to(O_block_ptr.type.element_ty), boundary_check=(0, 1))
    tl.store(L_block_ptr, l.to(L_block_ptr.type.element_ty), boundary_check=(0,))

def backward_fn(L, Q, K, V, O, o_grad, mask=None):
    d = 1 / math.sqrt(Q.size(-1))

    D = torch.sum(O*o_grad, dim=-1, keepdim=True)
    S = Q @ torch.transpose(K, -2, -1) * d # this is N^2 memory
    S = torch.where(mask, S, -1e6)
    # (Q, K) - (Q, 1)
    P = torch.exp(S - L[..., None])
    dV = torch.transpose(P, -2, -1) @ o_grad
    dP = o_grad @ torch.transpose(V, -2, -1)
    dS = P * (dP - D)
    dQ = dS @ K * d
    dK = torch.transpose(dS, -2, -1) @ Q * d

    return dQ, dK, dV

backward_fn_compile = torch.compile(backward_fn)

@triton.jit
def flash_bwd_kernel1(Q_ptr, K_ptr, V_ptr,
dO_ptr, L_ptr, D_ptr, dK_ptr, dV_ptr,
stride_qb, stride_qq, stride_qd,
stride_kb, stride_kk, stride_kd,
stride_vb, stride_vk, stride_vd,
stride_dob, stride_doq, stride_dod,
stride_lb, stride_lq,
stride_db, stride_dq,
stride_dkb, stride_dkk, stride_dkd,
stride_dvb, stride_dvk, stride_dvd,
N_QUERIES, N_KEYS,
scale,
D: tl.constexpr,
Q_TILE_SIZE: tl.constexpr,
K_TILE_SIZE: tl.constexpr,
is_causal: tl.constexpr,
):
    # Program indices
    key_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_dob,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D),
            strides=(stride_kk, stride_kd),
            offsets=(key_tile_index * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )
    V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D),
            strides=(stride_vk, stride_vd),
            offsets=(key_tile_index * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(0,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    D_block_ptr = tl.make_block_ptr(
        D_ptr + batch_index * stride_db,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(0,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    dK_block_ptr = tl.make_block_ptr(
            dK_ptr + batch_index * stride_dkb,
            shape=(N_KEYS, D),
            strides=(stride_dkk, stride_dkd),
            offsets=(key_tile_index * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )
    dV_block_ptr = tl.make_block_ptr(
            dV_ptr + batch_index * stride_dvb,
            shape=(N_KEYS, D),
            strides=(stride_dvk, stride_dvd),
            offsets=(key_tile_index * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )

    k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
    dk = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)
    dv = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)
    for i in range(tl.cdiv(N_QUERIES, Q_TILE_SIZE)):
        q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        do = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
        l = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
        d = tl.load(D_block_ptr, boundary_check=(0,), padding_option="zero")
        s = tl.dot(q, tl.trans(k, (1, 0))) * scale # fp32
        if is_causal:
            q_range = tl.arange(0, q.shape[0]) + i * Q_TILE_SIZE
            k_range = tl.arange(0, k.shape[0]) + key_tile_index * K_TILE_SIZE
            mask = q_range[:, None] >= k_range[None, :]
            s = tl.where(mask, s, -1e6)
        p = tl.exp(s - l[:, None]) # fp32
        dv = dv + tl.dot(tl.trans(p.to(dtype=do.dtype)), do) # fp32
        dp = tl.dot(do, tl.trans(v)) # fp32
        ds = p * (dp - d[:, None])
        dk = dk + tl.dot(tl.trans(ds.to(dtype=q.dtype)), q) * scale
        Q_block_ptr = Q_block_ptr.advance((Q_TILE_SIZE, 0))
        dO_block_ptr = dO_block_ptr.advance((Q_TILE_SIZE, 0))
        L_block_ptr = L_block_ptr.advance((Q_TILE_SIZE,))
        D_block_ptr = D_block_ptr.advance((Q_TILE_SIZE,))
    tl.store(dK_block_ptr, dk.to(dK_block_ptr.type.element_ty), boundary_check=(0, 1))
    tl.store(dV_block_ptr, dv.to(dV_block_ptr.type.element_ty), boundary_check=(0, 1))

@triton.jit
def flash_bwd_kernel2(Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr, dQ_ptr,
stride_qb, stride_qq, stride_qd,
stride_kb, stride_kk, stride_kd,
stride_vb, stride_vk, stride_vd,
stride_dob, stride_doq, stride_dod,
stride_lb, stride_lq,
stride_db, stride_dq,
stride_dqb, stride_dqq, stride_dqd,
N_QUERIES, N_KEYS,
scale,
D: tl.constexpr,
Q_TILE_SIZE: tl.constexpr,
K_TILE_SIZE: tl.constexpr,
is_causal: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_dob,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D),
            strides=(stride_kk, stride_kd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )
    V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D),
            strides=(stride_vk, stride_vd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    D_block_ptr = tl.make_block_ptr(
        D_ptr + batch_index * stride_db,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    dQ_block_ptr = tl.make_block_ptr(
            dQ_ptr + batch_index * stride_dqb,
            shape=(N_QUERIES, D),
            strides=(stride_dqq, stride_dqd),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0)
        )

    q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    do = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
    l = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
    d = tl.load(D_block_ptr, boundary_check=(0,), padding_option="zero")
    dq = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    for i in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
        s = tl.dot(q, tl.trans(k, (1, 0))) * scale # fp32
        if is_causal:
            q_range = tl.arange(0, q.shape[0]) + query_tile_index * Q_TILE_SIZE
            k_range = tl.arange(0, k.shape[0]) + i * K_TILE_SIZE
            mask = q_range[:, None] >= k_range[None, :]
            s = tl.where(mask, s, -1e6)
        p = tl.exp(s - l[:, None]) # fp32
        dp = tl.dot(do, tl.trans(v)) # fp32
        ds = p * (dp - d[:, None]) # fp32
        dq = dq + tl.dot(ds.to(dtype=k.dtype), k) * scale
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    tl.store(dQ_block_ptr, dq.to(dQ_block_ptr.type.element_ty), boundary_check=(0, 1))

class AttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        Bq = 64 # Q_TILE_SIZE
        Bk = 64 # K_TILE_SIZE
        Tq = triton.cdiv(Q.size(-2), Bq)   # q seq_len // Bq
        d = 1 / math.sqrt(Q.size(-1))
        L = torch.zeros(Q.size()[:-1], dtype=torch.float32, device=Q.device)
        O = torch.zeros_like(Q)

        flash_fwd_kernel[(Tq, Q.size(0))](
            Q, K, V, O, L,
            Q.stride(0), Q.stride(-2), Q.stride(-1),
            K.stride(0), K.stride(-2), K.stride(-1),
            V.stride(0), V.stride(-2), V.stride(-1),
            O.stride(0), O.stride(-2), O.stride(-1),
            L.stride(0), L.stride(-1),
            Q.size(-2), K.size(-2),
            scale=d, D=Q.size(-1),
            Q_TILE_SIZE=Bq, K_TILE_SIZE=Bk,
            is_causal=is_causal
        )
        
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, o_grad):
        L, Q, K, V, O = ctx.saved_tensors
        assert Q.dtype == K.dtype == V.dtype == o_grad.dtype
        is_causal = ctx.is_causal
        *batch_dims, sequence_length, _ = Q.size()

        #if ctx.is_causal:
        #    q_range = torch.arange(sequence_length, device=Q.device)
        #    k_range = torch.arange(K.size(-2), device=K.device)
        #    mask = q_range[:, None] >= k_range[None, :]
        #else:
        #    mask = torch.ones((sequence_length, K.size(-2)), device=Q.device, dtype=torch.bool) 
        #mask = mask.__getitem__((None,) * len(batch_dims) + (...,))  # Add appropriate leading dimensions

        #dQ, dK, dV = backward_fn_compile(L, Q, K, V, O, o_grad, mask)

        Bq = 64 # Q_TILE_SIZE
        Bk = 64 # K_TILE_SIZE
        Tq = triton.cdiv(Q.size(-2), Bq)   # q seq_len // Bq
        Tk = triton.cdiv(K.size(-2), Bk)
        d = 1 / math.sqrt(Q.size(-1))
        dQ = torch.zeros(Q.size(), dtype=Q.dtype, device=Q.device)
        dK = torch.zeros(K.size(), dtype=K.dtype, device=K.device)
        dV = torch.zeros(V.size(), dtype=V.dtype, device=V.device)

        D = torch.sum(O.float()*o_grad.float(), dim=-1, dtype=torch.float32)

        #def flash_bwd_kernel1(Q_ptr, K_ptr, V_ptr,
        #dO_ptr, L_ptr, D_ptr, dK_ptr, dV_ptr,
        #stride_qb, stride_qq, stride_qd,
        #stride_kb, stride_kk, stride_kd,
        #stride_vb, stride_vk, stride_vd,
        #stride_dob, stride_doq, stride_dod,
        #stride_lb, stride_lq,
        #stride_db, stride_dq,
        #stride_dkb, stride_dkk, stride_dkd,
        #stride_dvb, stride_dvk, stride_dvd,
        #N_QUERIES, N_KEYS,
        #scale,
        #D: tl.constexpr,
        #Q_TILE_SIZE: tl.constexpr,
        #K_TILE_SIZE: tl.constexpr,
        #is_causal: tl.constexpr,
        #):

        flash_bwd_kernel1[(Tk, Q.size(0))](
            Q, K, V, o_grad, L, D, dK, dV,
            Q.stride(0), Q.stride(-2), Q.stride(-1),
            K.stride(0), K.stride(-2), K.stride(-1),
            V.stride(0), V.stride(-2), V.stride(-1),
            o_grad.stride(0), o_grad.stride(-2), o_grad.stride(-1),
            L.stride(0), L.stride(-1),
            D.stride(0), D.stride(-1),
            dK.stride(0), dK.stride(-2), dK.stride(-1),
            dV.stride(0), dV.stride(-2), dV.stride(-1),
            Q.size(-2), K.size(-2),
            scale=d, D=Q.size(-1),
            Q_TILE_SIZE=Bq, K_TILE_SIZE=Bk,
            is_causal=is_causal
        )

        #@triton.jit
        #def flash_bwd_kernel2(Q_ptr, K_ptr, V_ptr, dO_ptr, dQ_ptr,
        #stride_qb, stride_qq, stride_qd,
        #stride_kb, stride_kk, stride_kd,
        #stride_vb, stride_vk, stride_vd,
        #stride_dob, stride_doq, stride_dod,
        #stride_dqb, stride_dqq, stride_dqd,
        #N_QUERIES, N_KEYS,
        #scale,
        #D: tl.constexpr,
        #Q_TILE_SIZE: tl.constexpr,
        #K_TILE_SIZE: tl.constexpr,
        #is_causal: tl.constexpr,
        #):

        flash_bwd_kernel2[(Tq, Q.size(0))](
            Q, K, V, o_grad, L, D, dQ,
            Q.stride(0), Q.stride(-2), Q.stride(-1),
            K.stride(0), K.stride(-2), K.stride(-1),
            V.stride(0), V.stride(-2), V.stride(-1),
            o_grad.stride(0), o_grad.stride(-2), o_grad.stride(-1),
            L.stride(0), L.stride(-1),
            D.stride(0), D.stride(-1),
            dQ.stride(0), dQ.stride(-2), dQ.stride(-1),
            Q.size(-2), K.size(-2),
            scale=d, D=Q.size(-1),
            Q_TILE_SIZE=Bq, K_TILE_SIZE=Bk,
            is_causal=is_causal
        )

        return dQ, dK, dV, None

attn_triton_fn = AttentionTriton().apply