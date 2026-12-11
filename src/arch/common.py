from collections.abc import Callable
from typing import Final, Literal, TypeAlias

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

__all__ = ["Activation", "BiaslessLayerNorm", "NormType", "make_activation", "make_norm"]


Activation: TypeAlias = Literal["RELU", "GELU", "SELU", "SWISH", "SILU"]

_ACTIVATIONS: Final[dict[Activation, Callable[[], nn.Module]]] = {
    "RELU": nn.ReLU,
    "GELU": nn.GELU,
    "SELU": nn.SELU,
    "SWISH": nn.SiLU,
    "SILU": nn.SiLU,
}


def make_activation(activation: Activation) -> nn.Module:
    return _ACTIVATIONS[activation]()


class BiaslessLayerNorm(nn.Module):
    beta: Parameter

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.gamma = Parameter(torch.ones(input_dim))
        self.register_buffer("beta", torch.zeros(input_dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, normalized_shape=x.shape[-1:], weight=self.gamma, bias=self.beta)


NormType: TypeAlias = Literal["BN", "LN"]

_NORMS: Final[dict[NormType, Callable[[int], nn.Module]]] = {
    "BN": nn.BatchNorm1d,
    "LN": BiaslessLayerNorm,
}


def make_norm(norm: NormType, dim: int) -> nn.Module:
    return _NORMS[norm](dim)
