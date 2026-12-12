import nematocyte

from src.relay import SupMatchRelay
from src.run.base import run_relay


@nematocyte.main(SupMatchRelay, config_path="../../conf")
def main(relay: SupMatchRelay) -> float | None:
    return run_relay(relay)


if __name__ == "__main__":
    main()
