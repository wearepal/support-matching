from dataclasses import dataclass, field
from typing import override

from conduit.types import Loss
from ranzen.torch.loss import CrossEntropyLoss, ReductionType, reduce
import torch
from torch import Tensor
import torch.nn as nn

from .erm import Erm

__all__ = ["SdErm", "SdCrossEntropyLoss"]


class SdCrossEntropyLoss(nn.Module, Loss):
    """Cross-entropy loss with spectral-decoupling."""

    lambda_: float | Tensor
    gamma: float | Tensor

    def __init__(
        self,
        loss_fn: Loss | None = None,
        *,
        lambda_: float | tuple[float, ...] | list[float] = 1.0,
        gamma: float | tuple[float, ...] | list[float] = 0.0,
    ) -> None:
        super().__init__()
        if loss_fn is None:
            cross_entropy: Loss = CrossEntropyLoss(reduction=ReductionType.mean)
            loss_fn = cross_entropy
        self.loss_fn = loss_fn
        if isinstance(lambda_, (tuple, list)):
            self.register_buffer("lambda_", torch.as_tensor(lambda_, dtype=torch.float))
        else:
            self.lambda_ = lambda_
        if isinstance(gamma, (tuple, list)):
            self.register_buffer("gamma", torch.as_tensor(gamma, dtype=torch.float).unsqueeze(0))
        else:
            self.gamma = gamma

    @property
    def reduction(self) -> ReductionType | str:
        return self.loss_fn.reduction

    @reduction.setter
    def reduction(self, value: ReductionType | str) -> None:
        self.loss_fn.reduction = value

    @override
    def forward(self, input: Tensor, *, target: Tensor) -> Tensor:
        lambda_ = self.lambda_
        if isinstance(lambda_, Tensor) and lambda_.numel() > 1:
            # one value per class; a single value is shared by all classes
            lambda_ = lambda_[target]
        loss = self.loss_fn(input, target=target)
        reg = 0.5 * reduce(
            lambda_ * (input - self.gamma).square().sum(dim=1),
            reduction_type=self.reduction,
        )
        return loss + reg


@dataclass(repr=False, eq=False)
class SdErm(Erm):
    """ERM with spectral decoupling applied to the logits, as proposed in `Gradient Starvation`_
    .. _Gradient Starvation:
        https://arxiv.org/abs/2011.09468
    """

    lambda_: float | list[float] = field(
        default_factory=lambda: [1.0],
        doc="Strength of the regularization; a list gives one value per class.",
    )
    gamma: float | list[float] = field(
        default_factory=lambda: [0.0],
        doc="Target value of the logits; a list gives one value per class.",
    )

    @override
    def build_criterion(self) -> SdCrossEntropyLoss:
        return SdCrossEntropyLoss(lambda_=self.lambda_, gamma=self.gamma)
