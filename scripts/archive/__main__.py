"""Rebuild the run browser from checked-in results and scalar objective logs."""

from scripts.blind_report import report as blind
from scripts.refined_report import report as refined

from .catalog import precision, sweep
from .studies import compositions, learning, pilots, structured


def main():
    precision()
    sweep()
    compositions()
    pilots()
    structured()
    learning()
    blind()
    refined()


if __name__ == "__main__":
    main()
