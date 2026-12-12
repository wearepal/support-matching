from typing import Any, Protocol

import nematocyte

from src.logging import job_logging

__all__ = ["Experiment", "run_relay"]


class Experiment(Protocol):
    def run(self, raw_config: dict[str, Any] | None = None) -> float | None: ...


def run_relay(relay: Experiment) -> float | None:
    """Run the relay that nematocyte built from the config, inside of a job."""
    # The config as plain dicts, for logging. Subconfigs get the name of their class
    # appended to their key, as in `ds/CelebACfg`.
    raw_config: dict[str, Any] = {
        f"{key}/{type(getattr(relay, key)).__name__}" if isinstance(value, dict) else key: value
        for key, value in nematocyte.run_config().items()
    }
    with job_logging():
        return relay.run(raw_config)
