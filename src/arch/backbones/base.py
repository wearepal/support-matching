from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch.nn as nn

__all__ = ["BackboneFactory", "BackboneFactoryOut"]

type BackboneFactoryOut[M: nn.Module] = tuple[M, int]


@dataclass
class BackboneFactory(ABC):
    @abstractmethod
    def __call__(self, input_dim: int) -> BackboneFactoryOut[nn.Module]:
        raise NotImplementedError()
