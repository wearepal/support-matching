import nematocyte

from src.relay import SplitRelay
from src.run.base import run_relay


@nematocyte.main(SplitRelay, config_path="../../conf")
def main(relay: SplitRelay) -> float | None:
    return run_relay(relay)


if __name__ == "__main__":
    main()
