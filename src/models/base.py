from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, ClassVar, Final, Generic, Literal, Protocol, TypeAlias, TypeVar, override

from conduit.types import LRScheduler
import torch
from torch import Tensor
from torch.cuda.amp.grad_scaler import GradScaler
import torch.nn as nn
from torch.nn.parameter import Parameter

from src.utils import import_string

from .utils import DcModule, exclude_from_weight_decay

__all__ = ["Model", "Optimizer", "OptimizerCfg"]


Optimizer: TypeAlias = Literal["ADAM", "RADAM"]

_OPTIMIZERS: Final[dict[Optimizer, type[torch.optim.Optimizer]]] = {
    "ADAM": torch.optim.AdamW,
    "RADAM": torch.optim.RAdam,
}


@dataclass
class OptimizerCfg:
    """Configuration for an optimizer."""

    optimizer_cls: Optimizer = "ADAM"
    lr: float = 5.0e-4
    weight_decay: float = 0
    optimizer_kwargs: dict[str, Any] | None = field(
        default=None, doc="Further keyword arguments for the optimizer."
    )
    scheduler_cls: str | None = field(
        default=None,
        doc="Import path of the LR scheduler class, e.g. torch.optim.lr_scheduler.CosineAnnealingLR.",
    )
    scheduler_kwargs: dict[str, Any] | None = field(
        default=None, doc="Keyword arguments for the LR scheduler."
    )

    def build_optimizer(
        self, named_params: Iterable[tuple[str, Parameter]]
    ) -> torch.optim.Optimizer:
        kwargs: dict[str, Any] = {"weight_decay": self.weight_decay, "lr": self.lr}
        if self.optimizer_kwargs is not None:
            kwargs.update(self.optimizer_kwargs)
        params = exclude_from_weight_decay(named_params, weight_decay=kwargs["weight_decay"])
        return _OPTIMIZERS[self.optimizer_cls](**kwargs, params=params)

    def build_scheduler(self, optimizer: torch.optim.Optimizer) -> LRScheduler | None:
        if self.scheduler_cls is None:
            return None
        scheduler_cls = import_string(self.scheduler_cls)
        return scheduler_cls(optimizer=optimizer, **(self.scheduler_kwargs or {}))


class ModuleLike(Protocol):
    def __call__(self, inputs: Tensor) -> Tensor: ...


M = TypeVar("M", bound=ModuleLike, default=nn.Module, covariant=True)


@dataclass(repr=False, eq=False)
class Model(DcModule, Generic[M]):
    _PBAR_COL: ClassVar[str] = "#ffe252"

    model: M
    opt: OptimizerCfg

    @cached_property
    def optimizer(self) -> torch.optim.Optimizer:
        return self.opt.build_optimizer(self.named_parameters())

    @cached_property
    def scheduler(self) -> LRScheduler | None:
        return self.opt.build_scheduler(self.optimizer)

    def step(self, grad_scaler: GradScaler | None = None, scaler_update: bool = True) -> None:
        if grad_scaler is None:
            self.optimizer.step()
        else:
            grad_scaler.step(self.optimizer)
            if scaler_update:
                grad_scaler.update()
        if self.scheduler is not None:
            self.scheduler.step()

    @override
    def forward(self, inputs: Tensor) -> Any:
        return self.model(inputs)
