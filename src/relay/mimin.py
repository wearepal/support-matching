from dataclasses import dataclass, field
from typing import Annotated, Any

from loguru import logger
import nematocyte
from pydantic import Discriminator, Tag

from src.algs import MiMin
from src.algs.adv import Evaluator
from src.arch.autoencoder import AeFromArtifact, ResNetAE, SimpleConvAE, VqGanAe
from src.arch.predictors.fcn import Fcn
from src.data.factories import Camelyon17Cfg, CelebACfg, ColoredMNISTCfg
from src.data.nih import NIHChestXRayDatasetCfg
from src.labelling.pipeline import (
    CentroidalLabelNoiser,
    GroundTruthLabeller,
    KmeansOnClipEncodings,
    LabelFromArtifact,
    NullLabeller,
    UniformLabelNoiser,
)
from src.models import Model, OptimizerCfg, SplitAeCfg, SplitLatentAe

from .base import BaseRelay

__all__ = ["MiMinRelay"]


type DatasetGroup = Annotated[
    Annotated[ColoredMNISTCfg, Tag("cmnist")]
    | Annotated[CelebACfg, Tag("celeba")]
    | Annotated[Camelyon17Cfg, Tag("camelyon17")]
    | Annotated[NIHChestXRayDatasetCfg, Tag("nih")],
    Discriminator(nematocyte.pick),
]

type AeArchGroup = Annotated[
    Annotated[AeFromArtifact, Tag("artifact")]
    | Annotated[ResNetAE, Tag("resnet")]
    | Annotated[SimpleConvAE, Tag("simple")]
    | Annotated[VqGanAe, Tag("vqgan")],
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


@dataclass(eq=False, kw_only=True)
class MiMinRelay(BaseRelay):
    alg: MiMin = field(default_factory=MiMin)
    ae_arch: AeArchGroup = field(default_factory=SimpleConvAE, doc="Autoencoder architecture.")
    disc_arch: Fcn = field(default_factory=Fcn)
    disc: OptimizerCfg = field(default_factory=OptimizerCfg)
    eval: Evaluator = field(default_factory=Evaluator)
    ae: SplitAeCfg = field(default_factory=SplitAeCfg)
    ae_opt: OptimizerCfg = field(default_factory=OptimizerCfg)
    ds: DatasetGroup = field(default_factory=ColoredMNISTCfg, doc="The dataset.")
    labeller: LabellerGroup = field(
        default_factory=NullLabeller, doc="How the deployment set is labelled."
    )

    def run(self, raw_config: dict[str, Any] | None = None) -> None:
        ds = self.ds()
        run = self.wandb.init(raw_config, (ds, self.labeller, self.ae_arch, self.disc_arch))
        dm = self.init_dm(ds, self.labeller, device=self.alg.device)
        match tuple(dm.dim_x):
            case (c,):
                input_shape = (c, 0, 0)
            case (c, h, w):
                input_shape = (c, h, w)
            case _:
                raise ValueError(f"Unsupported input shape: {dm.dim_x}")
        ae_pair = self.ae_arch(input_shape=input_shape)
        ae = SplitLatentAe(
            opt=self.ae_opt,
            cfg=self.ae,
            model=ae_pair,
            feature_group_slices=dm.feature_group_slices,
        )
        logger.info(f"Encoding dim: {ae.latent_dim}, {ae.encoding_size}")
        card_s = dm.card_s
        target_dim = card_s if card_s > 2 else 1
        disc_net, _ = self.disc_arch(input_dim=ae.encoding_size.zy, target_dim=target_dim)
        disc = Model(opt=self.disc, model=disc_net)
        self.alg.fit_and_evaluate(dm=dm, ae=ae, disc=disc, evaluator=self.eval)
        if run is not None:
            run.finish()
