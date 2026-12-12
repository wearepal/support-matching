from dataclasses import dataclass, field
from typing import Annotated, Any

import nematocyte
from pydantic import Discriminator, Tag

from src.data.factories import ACSCfg, Camelyon17Cfg, CelebACfg, ColoredMNISTCfg
from src.data.nih import NIHChestXRayDatasetCfg
from src.data.utils import resolve_device
from src.labelling.pipeline import (
    CentroidalLabelNoiser,
    ClipClassifier,
    KmeansOnClipEncodings,
    UniformLabelNoiser,
)

from .base import BaseRelay

__all__ = ["LabelRelay"]


type DatasetGroup = Annotated[
    Annotated[ACSCfg, Tag("acs")]
    | Annotated[ColoredMNISTCfg, Tag("cmnist")]
    | Annotated[CelebACfg, Tag("celeba")]
    | Annotated[Camelyon17Cfg, Tag("camelyon17")]
    | Annotated[NIHChestXRayDatasetCfg, Tag("nih")],
    Discriminator(nematocyte.pick),
]

type LabellerGroup = Annotated[
    Annotated[CentroidalLabelNoiser, Tag("centroidal_noise")]
    | Annotated[ClipClassifier, Tag("classifier")]
    | Annotated[KmeansOnClipEncodings, Tag("kmeans")]
    | Annotated[UniformLabelNoiser, Tag("uniform_noise")],
    Discriminator(nematocyte.pick),
]


@dataclass(eq=False, kw_only=True)
class LabelRelay(BaseRelay):
    ds: DatasetGroup = field(default_factory=ColoredMNISTCfg, doc="The dataset.")
    labeller: LabellerGroup = field(
        default_factory=UniformLabelNoiser, doc="How the deployment set is labelled."
    )
    gpu: int = 0

    def run(self, raw_config: dict[str, Any] | None = None) -> float | None:
        ds = self.ds()
        run = self.wandb.init(raw_config, (ds, self.labeller))
        device = resolve_device(self.gpu)
        self.init_dm(ds, self.labeller, device=device)
        if run is not None:
            run.finish()
