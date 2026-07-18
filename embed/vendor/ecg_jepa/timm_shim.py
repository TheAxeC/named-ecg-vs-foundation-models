import torch, torch.nn as nn
def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    with torch.no_grad():
        tensor.normal_(mean, std).clamp_(a, b)
    return tensor
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__(); self.drop_prob = drop_prob
    def forward(self, x):
        return x
