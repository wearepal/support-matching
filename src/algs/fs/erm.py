from dataclasses import dataclass, field
from typing import override

from conduit.types import Loss
from torch import Tensor
import torch.nn as nn

from src.data import DataModule
from src.data.utils import EvalTuple
from src.loss import PolynomialLossCfg
from src.models import Classifier

from .base import FsAlg

__all__ = ["Erm"]


@dataclass(repr=False, eq=False)
class Erm(FsAlg):
    criterion: PolynomialLossCfg | None = field(
        default=None, doc="The loss function. If not set, cross-entropy is used."
    )

    def build_criterion(self) -> Loss | None:
        return None if self.criterion is None else self.criterion.build()

    @override
    def routine(self, dm: DataModule, *, model: nn.Module) -> EvalTuple[Tensor, None]:
        classifier = Classifier(model=model, opt=self.opt, criterion=self.build_criterion())
        classifier.fit(
            train_data=dm.train_dataloader(),
            test_data=dm.test_dataloader(),
            steps=self.steps,
            val_interval=self.val_interval,
            device=self.device,
            grad_scaler=self.grad_scaler,
            use_wandb=True,
        )

        # Generate predictions with the trained model
        return classifier.predict(dm.test_dataloader(), device=self.device)
