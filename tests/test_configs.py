"""Check that the YAML files in `conf/` compose into valid configs.

Every file is composed with nematocyte in the same way as when a program runs, and the
relay it is meant for (see `RELAY_PATTERNS`) is built from it. This catches YAML files
that still use renamed fields, invalid values or config names that don't exist.
"""

from fnmatch import fnmatch
from functools import cache
from pathlib import Path
from typing import Any, Final

import nematocyte
import pytest

from src.relay import FsRelay, LabelRelay, MiMinRelay, SplitRelay, SupMatchRelay

CONFIG_DIR: Final = Path(__file__).parents[1] / "conf"

RELAYS: Final[dict[str, Any]] = {
    "supmatch": SupMatchRelay,
    "fs": FsRelay,
    "label": LabelRelay,
    "mimin": MiMinRelay,
    "split": SplitRelay,
}

RELAY_PATTERNS: Final[list[tuple[str, str]]] = [
    ("alg/nicopp.yaml", "fs"),
    ("alg/opt/*", "fs"),
    ("run/sweeper/fs_*", "fs"),
    ("experiment/label/*", "label"),
    ("experiment/nih/sb10_mimin.yaml", "mimin"),
    ("experiment/nih/sb10_ae_baseline.yaml", "supmatch"),
    ("experiment/nih/sm/*", "supmatch"),
    ("experiment/nih/*", "fs"),
    ("experiment/celeba/rn50/*", "supmatch"),
    ("experiment/celeba/sm/*", "supmatch"),
    ("experiment/celeba/*", "fs"),
]
"""Which relay a config file is meant for; the first matching pattern wins.

Files that match none of the patterns (for example, the options of config groups that all
relays share) are checked with `DEFAULT_RELAY`.
"""
DEFAULT_RELAY: Final = "supmatch"

NOT_STANDALONE: Final[dict[str, str]] = {
    "split/artifact/celeba_base.yaml": "template for the CelebA splits; needs an `artifact_name`",
}
"""Files that can't be composed on their own; they are skipped."""

_CELEBA_SPLIT: Final = ["split=artifact/celeba_no_smiling_females"]
EXTRA_OVERRIDES: Final[dict[str, list[str]]] = {
    # These experiments are run with one of the CelebA splits on the command line.
    "experiment/celeba/erm.yaml": _CELEBA_SPLIT,
    "experiment/celeba/fs_base.yaml": _CELEBA_SPLIT,
    "experiment/celeba/gdro.yaml": _CELEBA_SPLIT,
    "experiment/celeba/gdro_poly.yaml": _CELEBA_SPLIT,
    "experiment/celeba/george.yaml": _CELEBA_SPLIT,
    "experiment/celeba/george_sa.yaml": _CELEBA_SPLIT,
    "experiment/celeba/sm/northern_resonance.yaml": _CELEBA_SPLIT,
    "experiment/celeba/sm/pt.yaml": _CELEBA_SPLIT,
    # These sweepers sweep over keys that only some algorithms have.
    "run/sweeper/fs_dro.yaml": ["alg=dro"],
    "run/sweeper/fs_erm_poly.yaml": ["alg.criterion=_some_"],
    "run/sweeper/fs_gdro.yaml": ["alg=gdro"],
    "run/sweeper/fs_gdro_poly.yaml": ["alg=gdro", "alg.criterion=_some_"],
    "run/sweeper/fs_jtt.yaml": ["alg=jtt"],
    "run/sweeper/fs_lff.yaml": ["alg=lff"],
    "run/sweeper/fs_sd.yaml": ["alg=sd"],
}
"""Files that need command-line overrides to be complete."""

KNOWN_BROKEN: Final[dict[str, str]] = {}
"""Files that are known not to compose; the test fails once they work again."""

CONFIG_FILES: Final = sorted(p.relative_to(CONFIG_DIR) for p in CONFIG_DIR.rglob("*.y*ml"))


def _relay_for(path: Path) -> str:
    return next(
        (relay for pattern, relay in RELAY_PATTERNS if fnmatch(path.as_posix(), pattern)),
        DEFAULT_RELAY,
    )


@cache
def _validator(relay: str, overrides: tuple[str, ...]) -> nematocyte.Validator:
    """One validator per relay and set of overrides; the schema is checked once for each."""
    return nematocyte.Validator(RELAYS[relay], CONFIG_DIR, overrides=overrides)


def _case(path: Path) -> Any:
    marks = []
    if (reason := KNOWN_BROKEN.get(path.as_posix())) is not None:
        marks.append(pytest.mark.xfail(reason=reason, strict=True))
    if (reason := NOT_STANDALONE.get(path.as_posix())) is not None:
        marks.append(pytest.mark.skip(reason=reason))
    return pytest.param(path, marks=marks, id=path.as_posix())


@pytest.mark.parametrize("path", [_case(p) for p in CONFIG_FILES])
def test_config_is_valid(path: Path) -> None:
    overrides = tuple(EXTRA_OVERRIDES.get(path.as_posix(), ()))
    result = _validator(_relay_for(path), overrides).validate(path)
    if result.error is not None:
        raise result.error


@pytest.mark.parametrize(
    "pattern",
    [p for p, _ in RELAY_PATTERNS]
    + list(NOT_STANDALONE)
    + list(EXTRA_OVERRIDES)
    + list(KNOWN_BROKEN),
)
def test_pattern_matches_a_file(pattern: str) -> None:
    """Make sure that the lists above don't refer to files that were moved or deleted."""
    assert any(fnmatch(p.as_posix(), pattern) for p in CONFIG_FILES)
