from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shlex
import sys
from typing import Any, Literal, TypeAlias, Union

from conduit.data.datasets.vision.base import CdtVisionDataset
from loguru import logger
import nematocyte
import torch
from torch import Tensor
import torchvision
import torchvision.transforms.functional as TF
import wandb

from src.data.data_module import DataModule

__all__ = ["WandbConf", "job_logging", "log_attention", "log_images", "reconstruct_cmd"]

Run: TypeAlias = Union[  # noqa: UP007
    wandb.sdk.wandb_run.Run,
    wandb.sdk.lib.disabled.RunDisabled,  # type: ignore
    None,
]


WandbMode: TypeAlias = Literal["online", "offline", "disabled"]


@contextmanager
def job_logging() -> Iterator[None]:
    """Send the log messages of the current job to the terminal and to its `run.log`.

    nematocyte only sets up Python's `logging`, which libraries use; this project logs with
    loguru. Both append to the same file, at the level that is set with `run.log=...`.

    If the job fails, the traceback is logged as well, which nematocyte only prints. This has to
    happen in this module: the function that nematocyte calls is pickled for a job on SLURM,
    together with a copy of every `logger` in it, and a copy doesn't write to `run.log`.
    """
    nematocyte.configure_logging()
    job = nematocyte.job()
    # Removing the old sinks also closes the file of the previous job in a multirun.
    logger.remove()
    logger.add(sys.stderr, level=job["log_level"])
    # `diagnose` would add the values of variables, such as whole tensors, to tracebacks.
    logger.add(Path(job["dir"]) / "run.log", level=job["log_level"], diagnose=False)
    try:
        yield
    except Exception:
        logger.exception("Job failed")
        raise


def reconstruct_cmd() -> str:
    """Reconstruct the command that started this job, with the job's own overrides.

    In a multirun, the overrides include the values of the sweep for this job.
    """
    program = Path(sys.argv[0]).name
    try:
        job_dir = Path(nematocyte.job()["dir"])
    except nematocyte.ConfigError:  # not inside a run
        return shlex.join([program, *sys.argv[1:]])
    overrides = json.loads((job_dir / ".nematocyte" / "overrides.json").read_text())
    return shlex.join([program, *overrides])


@dataclass
class WandbConf:
    name: str | None = None
    mode: WandbMode = "online"
    id: str | None = None
    anonymous: bool | None = None
    project: str | None = "support-matching"
    group: str | None = None
    entity: str | None = "predictive-analytics-lab"
    tags: list[str] | None = None
    reinit: bool = True
    job_type: str | None = None
    resume: str | None = None
    dir: str | None = "local_logging"
    notes: str | None = None

    def init(
        self,
        raw_config: dict[str, Any] | None = None,
        cfgs_for_group: tuple[object, ...] = (),
        with_tag: str | None = None,
    ) -> Run:
        if self.tags is None:
            self.tags = []
        self.tags.extend(cfg_obj.__class__.__name__ for cfg_obj in cfgs_for_group)
        if with_tag is not None:
            self.tags.append(with_tag)
        # TODO: not sure whether `reinit` really should be hardcoded
        self.reinit = True
        kwargs = asdict(self)
        if raw_config is not None:
            raw_config["cmd"] = reconstruct_cmd()
        return wandb.init(**kwargs, config=raw_config)


def log_images(
    images: Tensor,
    *,
    dm: DataModule,
    name: str,
    step: int,
    nsamples: int | Sequence[int] = 64,
    ncols: int = 8,
    monochrome: bool = False,
    prefix: str | None = None,
    caption: str | None = None,
) -> None:
    """Make a grid of the given images, save them in a file and log them with W&B"""
    prefix = "train/" if prefix is None else f"{prefix}/"

    if isinstance(dm.train, CdtVisionDataset):
        images = dm.denormalize(images)

    if monochrome:
        images = images.mean(dim=1, keepdim=True)

    if isinstance(nsamples, int):
        blocks = [images[:nsamples]]
    else:
        blocks = []
        start_index = 0
        for num in nsamples:
            blocks.append(images[start_index : start_index + num])
            start_index += num

    # torchvision.utils.save_image(images, f'./experiments/finn/{prefix}{name}.png', nrow=nrows)
    shw = [
        torchvision.utils.make_grid(block, nrow=ncols, pad_value=1.0).clamp(0, 1).cpu()
        for block in blocks
    ]
    shw = [wandb.Image(TF.to_pil_image(i), caption=caption) for i in shw]
    wandb.log({prefix + name: shw}, step=step)


def log_attention(
    dm: DataModule,
    *,
    images: Tensor,
    attention_weights: Tensor,
    name: str,
    step: int,
    nbags: int,
    border_width: int = 3,
    ncols: int = 8,
    prefix: str | None = None,
) -> None:
    """Make a grid of the given images, save them in a file and log them with W&B"""
    prefix = "train_" if prefix is None else f"{prefix}_"

    if isinstance(dm.train, CdtVisionDataset):
        images = dm.denormalize(images)

    images = images.view(*attention_weights.shape, *images.shape[1:])
    images = images[:nbags].cpu()
    attention_weights = attention_weights[:nbags]
    padding = attention_weights.view(nbags, -1, 1, 1, 1)

    w_padding = padding.expand(-1, -1, 3, border_width, images.size(-1)).cpu()
    images = torch.cat([w_padding, images, w_padding], dim=-2)
    h_padding = padding.expand(-1, -1, 3, images.size(-2), border_width).cpu()
    images = torch.cat([h_padding, images, h_padding], dim=-1)

    shw = [
        torchvision.utils.make_grid(block, nrow=ncols, pad_value=1.0).clamp(0, 1)
        for block in images.unbind(dim=0)
    ]
    shw = [wandb.Image(TF.to_pil_image(image), caption=f"bag_{i}") for i, image in enumerate(shw)]
    wandb.log({prefix + name: shw}, step=step)
