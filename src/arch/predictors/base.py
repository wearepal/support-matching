from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch.nn as nn

__all__ = ["PredictorFactory", "PredictorFactoryOut"]

type PredictorFactoryOut[M: nn.Module] = tuple[M, int]


@dataclass(eq=False)
class PredictorFactory(ABC):
    @abstractmethod
    def __call__(
        self, input_dim: int, *, target_dim: int, batch_size: int
    ) -> PredictorFactoryOut[nn.Module]:
        raise NotImplementedError()
