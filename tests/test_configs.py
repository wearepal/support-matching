"""Check that the YAML files in `conf/` compose into valid configs.

Every file is composed with Hydra and then instantiated as the relay it is meant for (see
`RELAY_PATTERNS`), which catches YAML files that still use renamed fields, invalid values
or config paths that don't exist. See `hydra_qol.validate_configs` for how each file is
composed.
"""

from collections.abc import Iterator
import dataclasses
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Final

from hydra.core.config_store import ConfigStore
from hydra_qol import ValidationContext, setup_validation, validate_config
import pytest

from src.relay import FsRelay, LabelRelay, MiMinRelay, SplitRelay, SupMatchRelay

CONFIG_DIR: Final = Path(__file__).parents[1] / "conf"
SCHEMA_NAME: Final = "config_schema"
"""The name that `src.run.base.launch` registers the relays under."""

RELAYS: Final[dict[str, Any]] = {
    "supmatch": SupMatchRelay,
    "fs": FsRelay,
    "label": LabelRelay,
    "mimin": MiMinRelay,
    "split": SplitRelay,
}

RELAY_PATTERNS: Final[list[tuple[str, str]]] = [
    ("alg/nicopp.yaml", "fs"),
    ("hydra/sweeper/fs/*", "fs"),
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
    "enc/*": "`enc` is not a config group of any relay",
    "alg/pred/*": "option of the nested group `alg/pred`, which isn't checked on its own",
    "split/celeba/artifact/base.yaml": "fragment that is included by other split configs",
    "split/celeba/random/base.yaml": "fragment that is included by other split configs",
    "split/nicopp/base.yaml": "fragment that is included by other split configs",
    "hydra/sweeper/fs/dro.yaml": "sweeps over keys of `alg=dro`",
    "hydra/sweeper/fs/erm_poly.yaml": "sweeps over `alg.criterion`, which ERM doesn't set",
    "hydra/sweeper/fs/gdro.yaml": "sweeps over keys of `alg=gdro`",
    "hydra/sweeper/fs/gdro_poly.yaml": "sweeps over keys of `alg=gdro`",
    "hydra/sweeper/fs/jtt.yaml": "sweeps over keys of `alg=jtt`",
    "hydra/sweeper/fs/lff.yaml": "sweeps over keys of `alg=lff`",
    "hydra/sweeper/fs/sd.yaml": "sweeps over keys of `alg=sd`",
}
"""Files that can't be composed on their own; they are skipped."""

KNOWN_BROKEN: Final[dict[str, str]] = {
    "experiment/celeba/erm.yaml": "selects the fragment `split=celeba/artifact/base`",
    "experiment/celeba/fs_base.yaml": "selects the fragment `split=celeba/artifact/base`",
    "experiment/celeba/gdro.yaml": "selects the fragment `split=celeba/artifact/base`",
    "experiment/celeba/gdro_poly.yaml": "selects the fragment `split=celeba/artifact/base`",
    "experiment/celeba/george.yaml": "`labeller/celeba/kmeans` sets `gpu`",
    "experiment/celeba/george_sa.yaml": "`labeller/celeba/centroidal_noise` doesn't exist",
    "experiment/celeba/sm/northern_resonance.yaml": "selects the fragment `split=celeba/artifact/base`",
    "experiment/celeba/sm/pt.yaml": "selects the fragment `split=celeba/artifact/base`",
    "experiment/label/nih/sb10_gender_infiltration_kmeans.yaml": "`labeller/nih/kmeans` sets `gpu`",
    "experiment/label/nih/sb10_gender_no_finding_kmeans.yaml": "`labeller/nih/kmeans` sets `gpu`",
    "experiment/nih/dro.yaml": "`wandb.group` refers to `ds.sens_attr`, which CMNIST doesn't have",
    "experiment/nih/gdro_gt.yaml": "missing `# @package _global_` header",
    "experiment/nih/george.yaml": "`labeller/nih/kmeans` sets `gpu`",
    "experiment/nih/jtt.yaml": "sets `alg.id_steps` but selects `alg=erm`",
    "experiment/nih/sb10_ae_baseline.yaml": "includes `experiment/nih/sb10_sm`, which doesn't exist",
    "experiment/nih/sb10_mimin.yaml": "selects `disc_arch=fcn`, but `disc_arch` is not a group",
    "experiment/nih/sm/sb10_gender_infiltration_pt.yaml": "selects `ae_arch=vqgan/imagnet` (typo)",
    "experiment/nih/sm/sb10_sm_winter_pine_sa.yaml": "includes `experiment/nih/sb10_sm_winter_pine`, which doesn't exist",
    "labeller/celeba/kmeans.yaml": "sets `gpu`, which `KmeansOnClipEncodings` doesn't have",
    "labeller/nih/kmeans.yaml": "sets `gpu`, which `KmeansOnClipEncodings` doesn't have",
    "split/camelyon17/base.yaml": "sets `log_dataset`, which `RandomSplitter` doesn't have",
    "split/camelyon17/sb2.yaml": "sets `data_prop` to null",
}
"""Files that are known not to compose; the test fails once they work again."""

CONFIG_FILES: Final = sorted(p.relative_to(CONFIG_DIR) for p in CONFIG_DIR.rglob("*.y*ml"))


def _relay_for(path: Path) -> str:
    return next(
        (relay for pattern, relay in RELAY_PATTERNS if fnmatch(path.as_posix(), pattern)),
        DEFAULT_RELAY,
    )


def _case(path: Path) -> Any:
    marks = []
    if (reason := KNOWN_BROKEN.get(path.as_posix())) is not None:
        marks.append(pytest.mark.xfail(reason=reason, strict=True))
    for pattern, reason in NOT_STANDALONE.items():
        if fnmatch(path.as_posix(), pattern):
            marks.append(pytest.mark.skip(reason=reason))
            break
    return pytest.param(_relay_for(path), path, marks=marks, id=path.as_posix())


@pytest.fixture(scope="module")
def context(request: pytest.FixtureRequest) -> Iterator[ValidationContext]:
    """Register one relay (and only that relay) and initialize Hydra with `conf/`."""
    relay = RELAYS[request.param]
    # The relays share group names, so remove what the previous relay registered;
    # otherwise its options would still be available.
    repo = ConfigStore.instance().repo
    repo.pop(f"{SCHEMA_NAME}.yaml", None)
    for other in RELAYS.values():
        for group in other.options:
            repo.pop(group, None)

    with pytest.MonkeyPatch.context() as mp:
        # The dataset root is mandatory in some dataset configs because it is filled in
        # at launch time (see `src.run.base.launch`), so give it a placeholder here.
        for ds_cls in relay.options.get("ds", {}).values():
            root = ds_cls.__dataclass_fields__.get("root")
            if root is not None and root.default is dataclasses.MISSING:
                mp.setattr(root, "default", "data")
        # The SLURM launcher configs read this environment variable.
        mp.setenv("SLURM_NODELIST", "node")
        with setup_validation(
            relay,
            relay.options,
            schema_name=SCHEMA_NAME,
            config_dir=CONFIG_DIR,
            config_with_defaults="config",
        ) as ctx:
            yield ctx


@pytest.mark.parametrize(
    ("context", "path"), [_case(p) for p in CONFIG_FILES], indirect=["context"]
)
def test_config_is_valid(context: ValidationContext, path: Path) -> None:
    result = validate_config(path, context)
    if result.error is not None:
        raise result.error


@pytest.mark.parametrize("pattern", [p for p, _ in RELAY_PATTERNS] + list(NOT_STANDALONE))
def test_pattern_matches_a_file(pattern: str) -> None:
    assert any(fnmatch(p.as_posix(), pattern) for p in CONFIG_FILES)


@pytest.mark.parametrize("path", list(KNOWN_BROKEN))
def test_known_broken_file_exists(path: str) -> None:
    assert (CONFIG_DIR / path).is_file()
