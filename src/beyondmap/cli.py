"""Command line: ``beyondmap fetch | analyze | maps | all``."""

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="beyondmap", description=__doc__)
    parser.add_argument(
        "step", choices=["fetch", "analyze", "maps", "all"],
        help="fetch rebuilds data/processed from source; all = analyze + maps",
    )  # fmt: skip
    parser.add_argument(
        "--index-csv", type=Path, help="use an already downloaded v1.0/claude_ai.csv for fetch"
    )
    args = parser.parse_args(argv)

    if args.step == "fetch":
        from . import data

        data.fetch(args.index_csv)
        return

    from . import analysis

    result = analysis.run()
    if args.step in ("analyze", "all"):
        analysis.save(result)
    if args.step in ("maps", "all"):
        from . import maps

        maps.draw_all(result)


if __name__ == "__main__":
    main()
