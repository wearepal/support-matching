from dataclasses import asdict, dataclass, field
import math
from typing import Annotated, Any

from loguru import logger
import nematocyte
from pydantic import Discriminator, Tag
from ranzen import some

from src.algs import SupportMatching
from src.algs.adv import Evaluator, NeuralScorer, NullScorer
from src.algs.base import NaNLossError
from src.arch.autoencoder import (
    AeFromArtifact,
    ResNetAE,
    SimpleAE,
    SimpleConvAE,
    VqGanAe,
    save_ae_artifact,
)
from src.arch.predictors.fcn import Fcn, SetFcn
from src.data.factories import ACSCfg, Camelyon17Cfg, CelebACfg, ColoredMNISTCfg, NICOPPCfg
from src.data.nih import NIHChestXRayDatasetCfg
from src.labelling.pipeline import (
    CentroidalLabelNoiser,
    GroundTruthLabeller,
    KmeansOnClipEncodings,
    LabelFromArtifact,
    NullLabeller,
    UniformLabelNoiser,
)
from src.models import OptimizerCfg, SplitLatentAe
from src.models.autoencoder import SplitAeCfg
from src.models.discriminator import DiscOptimizerCfg, NeuralDiscriminator
from src.utils import full_class_path

from .base import BaseRelay

__all__ = ["SupMatchRelay"]


type DatasetGroup = Annotated[
    Annotated[ACSCfg, Tag("acs")]
    | Annotated[ColoredMNISTCfg, Tag("cmnist")]
    | Annotated[CelebACfg, Tag("celeba")]
    | Annotated[Camelyon17Cfg, Tag("camelyon17")]
    | Annotated[NIHChestXRayDatasetCfg, Tag("nih")]
    | Annotated[NICOPPCfg, Tag("nicopp")],
    Discriminator(nematocyte.pick),
]

type AeArchGroup = Annotated[
    Annotated[AeFromArtifact, Tag("artifact")]
    | Annotated[ResNetAE, Tag("resnet")]
    | Annotated[SimpleConvAE, Tag("simple")]
    | Annotated[VqGanAe, Tag("vqgan")]
    | Annotated[SimpleAE, Tag("fcn")],
    Discriminator(nematocyte.pick),
]

type DiscArchGroup = Annotated[
    Annotated[Fcn, Tag("sample")] | Annotated[SetFcn, Tag("set")],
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

type ScorerGroup = Annotated[
    Annotated[NeuralScorer, Tag("neural")] | Annotated[NullScorer, Tag("none")],
    Discriminator(nematocyte.pick),
]


@dataclass(eq=False, kw_only=True)
class SupMatchRelay(BaseRelay):
    alg: SupportMatching = field(default_factory=SupportMatching)
    ae: SplitAeCfg = field(default_factory=SplitAeCfg)
    ae_opt: OptimizerCfg = field(default_factory=OptimizerCfg)
    ae_arch: AeArchGroup = field(default_factory=SimpleConvAE, doc="Autoencoder architecture.")
    ds: DatasetGroup = field(default_factory=ColoredMNISTCfg, doc="The dataset.")
    disc_arch: DiscArchGroup = field(
        default_factory=SetFcn, doc="Architecture of the discriminator."
    )
    disc: DiscOptimizerCfg = field(default_factory=DiscOptimizerCfg)
    eval: Evaluator = field(default_factory=Evaluator)
    labeller: LabellerGroup = field(
        default_factory=NullLabeller, doc="How the deployment set is labelled."
    )
    scorer: ScorerGroup = field(default_factory=NullScorer, doc="How the model is scored.")
    artifact_name: str | None = field(default=None, doc="Save model weights under this name.")

    def run(self, raw_config: dict[str, Any] | None = None) -> float | None:
        ds = self.ds()
        run = self.wandb.init(raw_config, (ds, self.labeller, self.ae_arch, self.disc_arch))
        dm = self.init_dm(ds, self.labeller, device=self.alg.device)
        # dm.print_statistics()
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
        disc_net, _ = self.disc_arch(
            input_dim=ae.encoding_size.zy, target_dim=1, batch_size=dm.batch_size_tr
        )
        disc = NeuralDiscriminator(model=disc_net, opt=self.disc, criterion=self.disc.criterion)
        try:
            score = self.alg.fit_evaluate_score(
                dm=dm, ae=ae, disc=disc, evaluator=self.eval, scorer=self.scorer
            )
        except NaNLossError:
            logger.info("Stopping due to NaN loss")
            return -math.inf
        if some(run):
            if self.artifact_name is not None:
                if isinstance(self.ae_arch, AeFromArtifact):
                    # An `AeFromArtifact` doesn't know how to instantiate the model architecture,
                    # so we have to take the information from the loaded config.
                    ae_config = self.ae_arch.factory_config
                else:
                    ae_config = asdict(self.ae_arch) | {"_target_": full_class_path(self.ae_arch)}
                save_ae_artifact(
                    run=run, model=ae_pair, factory_config=ae_config, name=self.artifact_name
                )
            run.finish()
        return score
