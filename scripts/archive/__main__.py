"""Rebuild the run browser from checked-in results and scalar objective logs."""

from .catalog import precision, sweep
from .studies import compositions, learning, pilots, structured


def main():
    precision()
    sweep()
    compositions()
    pilots()
    structured()
    learning()


if __name__ == "__main__":
    main()
