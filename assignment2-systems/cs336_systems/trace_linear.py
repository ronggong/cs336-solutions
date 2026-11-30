from cs336_basics.model import Linear
from cs336_basics.optimizer import AdamW
import torch
from timeit import default_timer as timer


def random_data_gen(vocab_size, batch_size, context_len, device):
    x = torch.rand((batch_size, context_len, vocab_size), dtype=torch.float, device=device)
    y = torch.rand((batch_size, context_len, vocab_size), dtype=torch.float, device=device)
    return x, y

def timer_call(step):
    if step < 10:
        return
    return timer()

def profiling():

    model = Linear(512, 512)

    device = torch.device("cpu")

    opt = AdamW(model.parameters())

    for i in range(1):
        x, y = random_data_gen(512, 16, 10, device)

        logits = model(x)

        loss = torch.mean(torch.sqrt((logits - y) ** 2))

        loss.backward()

        opt.step()

if __name__ == '__main__':
    profiling()