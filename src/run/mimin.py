import nematocyte

from src.relay import MiMinRelay
from src.run.base import run_relay


@nematocyte.main(MiMinRelay, config_path="../../conf")
def main(relay: MiMinRelay) -> float | None:
    return run_relay(relay)


if __name__ == "__main__":
    main()
