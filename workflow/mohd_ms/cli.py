"""Command-line entry point.

mohd-ms lipidomics
mohd-ms metabolomics [--steps pos neg combine]
mohd-ms all
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import lipidomics, metabolomics
from .config import load_config

METABOLOMICS_STEPS = ("pos", "neg", "combine")


def _logging(out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    logfile = logging.FileHandler(out_dir / f"{name}.log", mode="w", encoding="utf-8")
    logfile.setFormatter(fmt)
    root.addHandler(console)
    root.addHandler(logfile)


def _run_metabolomics(cfg, steps, logs: Path) -> None:
    for step in steps:
        _logging(logs, f"metabolomics_{step}")
        metabolomics.run(cfg, steps=(step,))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="mohd-ms", description="MOHD lipidomics and polar metabolomics processing"
    )
    p.add_argument(
        "-c",
        "--config",
        default="config/config.yml",
        help="configuration file (default: %(default)s)",
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("lipidomics", help="process all lipid batches")
    met = sub.add_parser(
        "metabolomics", help="process polar positive and negative modes, then combine them"
    )
    met.add_argument(
        "--steps",
        nargs="+",
        choices=METABOLOMICS_STEPS,
        default=list(METABOLOMICS_STEPS),
        help="select steps to run in pipeline order (default: all)",
    )
    sub.add_parser("all", help="run the lipidomics and metabolomics workflows")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    logs = cfg.output_dir / "logs"
    if args.command in ("lipidomics", "all"):
        _logging(logs, "lipidomics")
        lipidomics.run(cfg)
    if args.command == "metabolomics":
        _run_metabolomics(cfg, [s for s in METABOLOMICS_STEPS if s in args.steps], logs)
    elif args.command == "all":
        _run_metabolomics(cfg, METABOLOMICS_STEPS, logs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
