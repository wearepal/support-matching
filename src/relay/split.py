from dataclasses import dataclass, field
from typing import Annotated, Any

import nematocyte
from pydantic import Discriminator, Tag

from src.data import RandomSplitter
from src.data.factories import Camelyon17Cfg, CelebACfg, NICOPPCfg
from src.data.nih import NIHChestXRayDatasetCfg
from src.logging import WandbConf

__all__ = ["SplitRelay"]


type DatasetGroup = Annotated[
    Annotated[CelebACfg, Tag("celeba")]
    | Annotated[Camelyon17Cfg, Tag("camelyon17")]
    | Annotated[NIHChestXRayDatasetCfg, Tag("nih")]
    | Annotated[NICOPPCfg, Tag("nicopp")],
    Discriminator(nematocyte.pick),
]

# For compatibility with the other relays, this is a group with only one option.
type SplitterGroup = Annotated[
    Annotated[RandomSplitter, Tag("random")], Discriminator(nematocyte.pick)
]


@dataclass(eq=False, kw_only=True)
class SplitRelay:
    ds: DatasetGroup = field(default_factory=CelebACfg, doc="The dataset.")
    split: SplitterGroup = field(
        default_factory=RandomSplitter, doc="How the dataset is split into train/dep/test."
    )
    wandb: WandbConf = field(default_factory=WandbConf)

    def run(self, raw_config: dict[str, Any] | None = None) -> None:
        assert isinstance(self.split, RandomSplitter)

        ds = self.ds()
        run = self.wandb.init(raw_config, (ds,), with_tag="artgen")
        self.split.save_as_artifact = True
        self.split(ds)
        if run is not None:
            run.finish()
