from typing import Any, Protocol

from loguru import logger
import nematocyte

from src.logging import configure_logging
from src.relay.supmatch import SupMatchRelay

__all__ = ["Experiment", "launch"]


class Experiment(Protocol):
    def run(self, raw_config: dict[str, Any] | None = None) -> float | None: ...


def launch(relay_cls: type[Experiment]) -> None:
    @nematocyte.main(relay_cls, config_path="../../conf")
    def main(relay: Experiment) -> float | None:
        configure_logging()
        # The config as plain dicts, for logging. Subconfigs get the name of their class
        # appended to their key, as in `ds/CelebACfg`.
        raw_config: dict[str, Any] = {
            f"{key}/{type(getattr(relay, key)).__name__}" if isinstance(value, dict) else key: value
            for key, value in nematocyte.run_config().items()
        }
        try:
            return relay.run(raw_config)
        except Exception:
            # nematocyte prints the traceback, but doesn't write it to `run.log`.
            logger.exception("Job failed")
            raise

    main()


if __name__ == "__main__":
    launch(SupMatchRelay)
