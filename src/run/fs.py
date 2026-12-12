import nematocyte

from src.relay import FsRelay
from src.run.base import run_relay


@nematocyte.main(FsRelay, config_path="../../conf")
def main(relay: FsRelay) -> float | None:
    return run_relay(relay)


if __name__ == "__main__":
    main()
