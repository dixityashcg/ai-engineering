import torch

print(torch.__version__)
print("MPS available:", torch.backends.mps.is_available())

device = torch.device("mps")
x = torch.rand(1000, 1000, device=device)
y = x @ x
print(y.device, y.sum().item())