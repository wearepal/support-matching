from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Self, final

from torch import nn
from torch.nn.parameter import Parameter

__all__ = ["DcModule", "exclude_from_weight_decay", "none_default"]


def exclude_from_weight_decay(
    named_params: Iterable[tuple[str, Parameter]],
    weight_decay: float = 0.0,
    exclusion_patterns: tuple[str, ...] = ("bias",),
) -> list[dict[str, list[Parameter] | float]]:
    params: list[Parameter] = []
    excluded_params: list[Parameter] = []

    for name, param in named_params:
        if not param.requires_grad:
            continue
        elif any(layer_name in name for layer_name in exclusion_patterns):
            excluded_params.append(param)
        else:
            params.append(param)

    return [
        {"params": params, "weight_decay": weight_decay},
        {"params": excluded_params, "weight_decay": 0.0},
    ]


def none_default() -> Any:
    """Default of ``None`` for a ``DcModule`` field that may hold an ``nn.Module``.

    With a plain ``= None`` default, the dataclass sets ``None`` as a class attribute.
    ``nn.Module.__setattr__`` stores submodules in ``_modules`` instead of the instance
    ``__dict__``, so attribute lookup would then find the class attribute and return ``None``.
    With ``default_factory``, no class attribute is created.
    """
    return field(default_factory=lambda: None)


@dataclass(repr=False, eq=False)
class DcModule(nn.Module):
    @final
    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        obj = object.__new__(cls)
        nn.Module.__init__(obj)
        return obj
