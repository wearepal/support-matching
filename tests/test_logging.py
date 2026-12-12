"""Check that the messages and the traceback of a job end up in its `run.log`."""

from collections.abc import Iterator
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
from typing import Any

import cloudpickle
from loguru import logger
import nematocyte
import pytest

from src.run.base import run_relay


@dataclass
class _Relay:
    seed: int = 0
    fail: bool = False

    def run(self, raw_config: dict[str, Any] | None = None) -> float | None:
        logger.info("from loguru, seed {}", self.seed)
        logger.debug("debug message")
        logging.getLogger("library").info("from logging")
        if self.fail:
            raise RuntimeError("something broke")
        return 0.0


@nematocyte.main(_Relay, config_path="../conf")
def _main(relay: _Relay) -> float | None:
    return run_relay(relay)


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)
    logger.remove()
    logger.add(sys.stderr)


def test_messages_are_in_the_log_file(tmp_path: Path) -> None:
    _main([f"run.output_dir={tmp_path / 'out'}"])
    log = (tmp_path / "out" / "0" / "run.log").read_text()
    assert "from loguru, seed 0" in log
    assert "from logging" in log
    assert "debug message" not in log


def test_level_applies_to_loguru(tmp_path: Path) -> None:
    _main(["run.log=debug", f"run.output_dir={tmp_path / 'debug'}"])
    assert "debug message" in (tmp_path / "debug" / "0" / "run.log").read_text()
    _main(["run.log=warn", f"run.output_dir={tmp_path / 'warn'}"])
    assert (tmp_path / "warn" / "0" / "run.log").read_text() == ""


def test_jobs_of_a_multirun_have_separate_logs(tmp_path: Path) -> None:
    _main(["--multirun", "seed=1,2", f"run.output_dir={tmp_path / 'out'}"])
    logs = [(tmp_path / "out" / str(i) / "run.log").read_text() for i in range(2)]
    assert "seed 1" in logs[0] and "seed 2" not in logs[0]
    assert "seed 2" in logs[1] and "seed 1" not in logs[1]


def test_traceback_is_in_the_log_file(tmp_path: Path) -> None:
    with pytest.raises((RuntimeError, SystemExit)):
        _main(["fail=true", f"run.output_dir={tmp_path / 'out'}"])
    log = (tmp_path / "out" / "0" / "run.log").read_text()
    assert "Job failed" in log
    assert "RuntimeError: something broke" in log


def test_traceback_is_in_the_log_file_of_a_pickled_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """On SLURM, submitit pickles the job, which must not give it a copy of the logger."""
    # A script is the module `__main__`, whose functions are pickled by value.
    monkeypatch.setattr(_main, "__module__", "__main__")
    monkeypatch.setattr(_main.__wrapped__, "__module__", "__main__")  # type: ignore
    main = cloudpickle.loads(cloudpickle.dumps(_main))
    assert main is not _main
    with pytest.raises((RuntimeError, SystemExit)):
        main(["fail=true", f"run.output_dir={tmp_path / 'out'}"])
    log = (tmp_path / "out" / "0" / "run.log").read_text()
    assert "Job failed" in log
    assert "RuntimeError: something broke" in log
