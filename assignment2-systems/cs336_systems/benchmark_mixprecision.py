from torch import nn
import torch
from cs336_basics.nn_utils import cross_entropy

class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        print('fc1', x.dtype)
        x = self.ln(x)
        print('ln', x.dtype)
        x = self.fc2(x)
        return x

def main():
    model = ToyModel(512, 256)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    model.to(dtype=torch.float32, device=device)
    x = torch.rand((1, 256, 512), dtype=torch.float32, device=device)
    target = torch.randint(0, 10, (1, 256), dtype=torch.int64, device=device)

    with torch.autocast(device_type=device_str, dtype=torch.float16):
        for param in model.parameters():
            print(param.dtype)
        y = model(x)
        print('logit', y.dtype, y.size())
        loss = cross_entropy(y, target)
        print('loss', loss.dtype)
    loss.backward()
    for param in model.parameters():
        print(param.grad.dtype)