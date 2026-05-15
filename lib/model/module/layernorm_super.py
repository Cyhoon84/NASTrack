import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch import Tensor, Size
from typing import Union, List, Tuple
import numbers
from timm.models.layers import Mlp, DropPath, trunc_normal_, lecun_normal_

# from lib.models.layers.attn import Attention
import torch.nn.functional as F
_shape_t = Union[int, List[int], Size]

# class LayerNormSuper(torch.nn.LayerNorm):
#     def __init__(self, super_embed_dim, eps=1e-6):
#         super().__init__(super_embed_dim)

#         # the largest embed dim
#         self.super_embed_dim = super_embed_dim

#         # the current sampled embed dim
#         self.sample_embed_dim = None
#         self.eps = eps
#         self.samples = {}
#         self.profiling = False

#     def profile(self, mode=True):
#         self.profiling = mode

#     def sample_parameters(self, resample=False):
#         if self.profiling or resample:
#             return self._sample_parameters()
#         return self.samples

#     def _sample_parameters(self):
#         self.samples['weight'] = self.weight[:self.sample_embed_dim]
#         self.samples['bias'] = self.bias[:self.sample_embed_dim]
#         return self.samples

#     def set_sample_config(self, sample_embed_dim):
#         self.sample_embed_dim = sample_embed_dim
#         self._sample_parameters()

#     def forward(self, x):
#         self.sample_parameters()
#         return F.layer_norm(x, (self.sample_embed_dim,), weight=self.samples['weight'], bias=self.samples['bias'], eps=self.eps)

#     def calc_sampled_param_num(self):
#         assert 'weight' in self.samples.keys()
#         assert 'bias' in self.samples.keys()
#         return self.samples['weight'].numel() + self.samples['bias'].numel()

#     def get_complexity(self, sequence_length):
#         return sequence_length * self.sample_embed_dim


class LayerNormSuper(nn.Module):

    __constants__ = ['normalized_shape', 'eps', 'elementwise_affine']
    normalized_shape: Tuple[int, ...]
    eps: float
    elementwise_affine: bool

    def __init__(self, normalized_shape: _shape_t, eps: float = 1e-5, elementwise_affine: bool = True,
                 bias: bool = True, device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            # mypy error: incompatible types in assignment
            normalized_shape = (normalized_shape,)  # type: ignore[assignment]
        self.normalized_shape = tuple(normalized_shape)  # type: ignore[arg-type]
        self.eps = eps
        self.elementwise_affine = elementwise_affine


        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.empty(self.normalized_shape, **factory_kwargs))
            if bias:
                self.bias = nn.Parameter(torch.empty(self.normalized_shape, **factory_kwargs))
            else:
                self.register_parameter('bias', None)
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)
    def set_sample_config(self,sample_embed_dim):
        self.dim = sample_embed_dim

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(input, (self.dim,), self.weight[:self.dim], self.bias[:self.dim], self.eps)

    def extra_repr(self) -> str:
        return '{normalized_shape}, eps={eps}, ' \
            'elementwise_affine={elementwise_affine}'.format(**self.__dict__)

    def calc_sampled_param_num(self):
        # assert 'weight' in self.samples.keys()
        # assert 'bias' in self.samples.keys()
        return self.weight[:self.dim].numel() + self.bias[:self.dim].numel()

    def get_complexity(self, sequence_length):
        return sequence_length * self.dim