from dataclasses import dataclass, field
from typing import Annotated, Any

import nematocyte
from pydantic import Discriminator, Tag
import torch.nn as nn

from src.algs.fs import Dro, Erm, Gdro, Jtt, LfF, SdErm
from src.arch.backbones import DenseNet, LinearResNet, ResNet, SimpleCNN
from src.arch.predictors.fcn import Fcn
from src.data import NIHChestXRayDatasetCfg
from src.data.factories import ACSCfg, Camelyon17Cfg, CelebACfg, ColoredMNISTCfg, NICOPPCfg
from src.labelling.pipeline import (
    CentroidalLabelNoiser,
    GroundTruthLabeller,
    KmeansOnClipEncodings,
    LabelFromArtifact,
    NullLabeller,
    UniformLabelNoiser,
)

from .base import BaseRelay

__all__ = ["FsRelay"]


type DatasetGroup = Annotated[
    Annotated[ACSCfg, Tag("acs")]
    | Annotated[ColoredMNISTCfg, Tag("cmnist")]
    | Annotated[CelebACfg, Tag("celeba")]
    | Annotated[Camelyon17Cfg, Tag("camelyon17")]
    | Annotated[NIHChestXRayDatasetCfg, Tag("nih")]
    | Annotated[NICOPPCfg, Tag("nicopp")],
    Discriminator(nematocyte.pick),
]

type BackboneGroup = Annotated[
    Annotated[DenseNet, Tag("densenet")]
    | Annotated[ResNet, Tag("resnet")]
    | Annotated[SimpleCNN, Tag("simple")]
    | Annotated[LinearResNet, Tag("linear")],
    Discriminator(nematocyte.pick),
]

type LabellerGroup = Annotated[
    Annotated[CentroidalLabelNoiser, Tag("centroidal_noise")]
    | Annotated[GroundTruthLabeller, Tag("gt")]
    | Annotated[KmeansOnClipEncodings, Tag("kmeans")]
    | Annotated[LabelFromArtifact, Tag("artifact")]
    | Annotated[NullLabeller, Tag("none")]
    | Annotated[UniformLabelNoiser, Tag("uniform_noise")],
    Discriminator(nematocyte.pick),
]

type FsAlgGroup = Annotated[
    Annotated[Dro, Tag("dro")]
    | Annotated[Erm, Tag("erm")]
    | Annotated[Gdro, Tag("gdro")]
    | Annotated[Jtt, Tag("jtt")]
    | Annotated[LfF, Tag("lff")]
    | Annotated[SdErm, Tag("sd")],
    Discriminator(nematocyte.pick),
]


@dataclass(eq=False, kw_only=True)
class FsRelay(BaseRelay):
    alg: FsAlgGroup = field(default_factory=Erm, doc="The fair-supervised algorithm.")
    ds: DatasetGroup = field(default_factory=ColoredMNISTCfg, doc="The dataset.")
    backbone: BackboneGroup = field(default_factory=SimpleCNN, doc="The backbone network.")
    predictor: Fcn = field(default_factory=Fcn)
    labeller: LabellerGroup = field(
        default_factory=NullLabeller, doc="How the deployment set is labelled."
    )

    def run(self, raw_config: dict[str, Any] | None = None) -> float | None:
        ds = self.ds()
        run = self.wandb.init(raw_config, (ds, self.labeller, self.backbone, self.predictor))
        dm = self.init_dm(ds, self.labeller, device=self.alg.device)
        backbone, out_dim = self.backbone(input_dim=dm.dim_x[0])
        predictor, _ = self.predictor(input_dim=out_dim, target_dim=dm.card_y)
        model = nn.Sequential(backbone, predictor)
        result = self.alg.run(dm=dm, model=model)
        if run is not None:
            run.finish()
        return result
