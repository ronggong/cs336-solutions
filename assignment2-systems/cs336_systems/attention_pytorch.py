import torch
import math

def softmax(x, dim=-1):
    rescaled_input = x - torch.max(x, dim=dim, keepdim=True)[0]
    exponentiated_rescaled_input = torch.exp(rescaled_input)
    L = torch.sum(exponentiated_rescaled_input, dim=dim, keepdim=True)
    return exponentiated_rescaled_input / L, torch.log(L)


class AttentionPytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        Bq = 16
        Bk = 16
        Tq = Q.size(-2) // Bq
        Tk = K.size(-2) // Bk
        d = math.sqrt(Q.size(-1))
        L = torch.zeros(Q.size()[:-1], dtype=Q.dtype, device=Q.device)
        O = torch.zeros_like(Q)

        for i in range(Tq):
            Qi = Q[..., i*Bq:(i+1)*Bq, :]
            Oi = torch.zeros_like(Qi)
            li = torch.zeros(Qi.size()[:-1], dtype=Qi.dtype, device=Qi.device)
            mi = torch.ones(Qi.size()[:-1], dtype=Qi.dtype, device=Qi.device) * -torch.inf
            for j in range(Tk):
                Kj = K[..., j*Bk:(j+1)*Bk, :]
                Vj = V[..., j*Bk:(j+1)*Bk, :]
                if i == 0 and j == 0:
                    print('q', Qi[0])
                    print('k', Kj[0])
                    print('v', Vj[0])
                Sij = Qi @ torch.transpose(Kj, -2, -1) / d
                if i == 0 and j == 0:
                    print('s', Sij[0])
                mij = torch.maximum(mi, torch.max(Sij, dim=-1)[0])
                if i == 0 and j == 0:
                    print('m', mij[0])
                #print('m', mij)
                mdiffexp = torch.exp(mi - mij)
                mi = mij
                Pi = torch.exp(Sij - mi[..., None])
                if i == 0 and j == 0:
                    print('p', Pi[0])
                #print('p', Pi)
                li = mdiffexp*li + torch.sum(Pi, dim=-1)
                if i == 0 and j == 0:
                    print('l', li[0])
                #print('l', li)
                Oi = torch.diag_embed(mdiffexp)@Oi + Pi@Vj
                if i == 0 and j == 0:
                    print('o', Oi[0])
                #print('o', Oi)
            Oi = torch.linalg.inv(torch.diag_embed(li))@Oi
            Li = mi + torch.log(li)
            L[..., i*Bq:(i+1)*Bq] = Li
            O[..., i*Bq:(i+1)*Bq, :] = Oi
        
        ctx.save_for_backward(L, Q, K, V, O)
        return O

    @staticmethod
    def backward(ctx, o_grad):
        raise NotImplementedError()