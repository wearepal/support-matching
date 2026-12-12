import nematocyte

from src.relay import LabelRelay
from src.run.base import run_relay


@nematocyte.main(LabelRelay, config_path="../../conf")
def main(relay: LabelRelay) -> float | None:
    return run_relay(relay)


if __name__ == "__main__":
    main()
