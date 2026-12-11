"""Dataset factories."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias, override

from conduit.data import TernarySample
from conduit.data.datasets.vision import (
    Camelyon17,
    Camelyon17Split,
    Camelyon17SplitScheme,
    CdtVisionDataset,
    CelebA,
    CelebASplit,
    CelebAttr,
    ColoredMNIST,
    NICOPP,
    NicoPPTarget,
)
from conduit.data.datasets.vision.camelyon17 import Camelyon17Attr
from conduit.fair.data.datasets import (
    ACSDataset,
    ACSHorizon,
    ACSSetting,
    ACSState,
    ACSSurvey,
    ACSSurveyYear,
)
from torch import Tensor

from src.data.common import DatasetFactory, process_data_dir

__all__ = ["ACSCfg", "Camelyon17Cfg", "CelebACfg", "ColoredMNISTCfg", "NICOPPCfg"]

_ROOT_DOC = "Directory of the dataset. If not set, a default for the current machine is used."


@dataclass(kw_only=True)
class Camelyon17Cfg(DatasetFactory):
    root: Path | None = field(default=None, doc=_ROOT_DOC)
    download: bool = True
    transform: Any = None  # Optional[Union[Compose, BasicTransform, Callable[[Image], Any]]]
    split: Camelyon17Split | None = None
    split_scheme: Camelyon17SplitScheme = Camelyon17SplitScheme.OFFICIAL
    superclass: Camelyon17Attr = Camelyon17Attr.TUMOR
    subclass: Camelyon17Attr = Camelyon17Attr.CENTER

    @override
    def __call__(self) -> CdtVisionDataset[TernarySample, Tensor, Tensor]:
        return Camelyon17(
            root=process_data_dir(self.root),
            download=self.download,
            transform=self.transform,
            split=self.split,
            split_scheme=self.split_scheme,
            superclass=self.superclass,
            subclass=self.subclass,
        )


@dataclass(kw_only=True)
class CelebACfg(DatasetFactory):
    root: Path | None = field(default=None, doc=_ROOT_DOC)
    download: bool = True
    superclass: CelebAttr = CelebAttr.SMILING
    subclass: CelebAttr = CelebAttr.MALE
    transform: Any = None  # Optional[Union[Compose, BasicTransform, Callable[[Image], Any]]]
    split: CelebASplit | None = None

    @override
    def __call__(self) -> CdtVisionDataset[TernarySample, Tensor, Tensor]:
        return CelebA(
            root=process_data_dir(self.root),
            download=self.download,
            superclass=self.superclass,
            subclass=self.subclass,
            transform=self.transform,
            split=self.split,
        )


@dataclass(kw_only=True)
class ColoredMNISTCfg(DatasetFactory):
    root: Path | None = field(default=None, doc=_ROOT_DOC)
    download: bool = True
    transform: Any = None  # Optional[Union[Compose, BasicTransform, Callable[[Image], Any]]]
    label_map: dict[int, int] | None = None
    colors: list[int] | None = None
    num_colors: int = 10
    scale: float = 0.2
    correlation: float | None = None
    binarize: bool = False
    greyscale: bool = False
    background: bool = False
    black: bool = True
    split: Any = None  # Optional[Union[ColoredMNISTSplit, str, List[int]]]
    seed: int | None = 42

    @override
    def __call__(self) -> CdtVisionDataset[TernarySample, Tensor, Tensor]:
        return ColoredMNIST(
            root=process_data_dir(self.root),
            download=self.download,
            transform=self.transform,
            label_map=self.label_map,
            colors=self.colors,
            num_colors=self.num_colors,
            scale=self.scale,
            correlation=self.correlation,
            binarize=self.binarize,
            greyscale=self.greyscale,
            background=self.background,
            black=self.black,
            split=self.split,
            seed=self.seed,
        )


@dataclass(kw_only=True)
class NICOPPCfg(DatasetFactory):
    root: Path | None = field(default=None, doc=_ROOT_DOC)
    target_attrs: list[NicoPPTarget] | None = None
    transform: Any = None  # Optional[Union[Compose, BasicTransform, Callable[[Image], Any]]]

    @override
    def __call__(self) -> NICOPP:
        return NICOPP(
            root=process_data_dir(self.root),
            transform=self.transform,
            superclasses=self.target_attrs,
        )


Setting: TypeAlias = Literal["employment", "income", "employment_disability"]


@dataclass(kw_only=True)
class ACSCfg(DatasetFactory):
    setting: Setting
    survey_year: ACSSurveyYear = ACSSurveyYear.YEAR_2018
    horizon: ACSHorizon = ACSHorizon.ONE_YEAR
    survey: ACSSurvey = ACSSurvey.PERSON
    states: list[str] = field(
        default_factory=lambda: ["AL"], doc="US states, by their two-letter abbreviation."
    )

    def __post_init__(self) -> None:
        if unknown := [state for state in self.states if state not in ACSState.__members__]:
            raise ValueError(f"Unknown US state(s): {', '.join(unknown)}.")

    @override
    def __call__(self) -> ACSDataset:
        match self.setting:
            case "employment":
                setting = ACSSetting.employment
            case "income":
                setting = ACSSetting.income
            case "employment_disability":
                setting = ACSSetting.employment_disability
        return ACSDataset(
            setting=setting,
            survey_year=self.survey_year,
            horizon=self.horizon,
            survey=self.survey,
            states=[ACSState[state] for state in self.states],
        )
