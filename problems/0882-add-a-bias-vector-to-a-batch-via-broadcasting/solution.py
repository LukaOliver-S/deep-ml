import torch

def add_bias(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    res = x + b
    return res
    pass
