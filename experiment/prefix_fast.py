"""Optional linear-time prefix operator for the STRONGER CROWN baseline.

It implements the same prefix sum and its exact algebraic transpose, without
materializing a triangular matrix. No nonlinear relaxation is changed.
"""

import torch
from auto_LiRPA import register_custom_op
from auto_LiRPA.operators.base import Bound
from auto_LiRPA.linear_bound import LinearBound


def prefix(x):
    return torch.cat([torch.zeros_like(x[..., :1]), torch.cumsum(x[..., :-1], -1)], -1)


def transpose_prefix(x):
    if x is None:
        return None
    return torch.cat(
        [
            torch.flip(torch.cumsum(torch.flip(x[..., 1:], [-1]), -1), [-1]),
            torch.zeros_like(x[..., :1]),
        ],
        -1,
    )


class PrefixFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return prefix(x)

    @staticmethod
    def symbolic(g, x):
        return g.op("alpha_camera::Prefix", x).setType(x.type())


class BoundPrefix(Bound):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.use_default_ibp = True

    def forward(self, x):
        return prefix(x)

    def bound_backward(self, last_lA, last_uA, x, **kwargs):
        return [(transpose_prefix(last_lA), transpose_prefix(last_uA))], 0, 0

    def bound_forward(self, dim_in, x):
        return LinearBound(prefix(x.lw), prefix(x.lb), prefix(x.uw), prefix(x.ub))


register_custom_op("alpha_camera::Prefix", BoundPrefix)


class FastOfficialBlend(torch.nn.Module):
    def __init__(self, colors):
        super().__init__()
        self.register_buffer("colors", colors)

    def forward(self, alpha):
        logs = torch.log(torch.relu(1 - alpha - 1e-6) + 1e-6)
        trans = torch.exp(-torch.relu(-PrefixFunction.apply(logs)))
        return (
            trans.unsqueeze(-1)
            * torch.relu(alpha).unsqueeze(-1)
            * torch.relu(self.colors)
        ).sum(1)
