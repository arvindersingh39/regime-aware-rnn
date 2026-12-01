"""CLI entry point for M5 synthetic forecasting checks on S1-S3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from regrnn.checks import KNS_REJECT_MSG, run_synthetic_check
from regrnn.two_stage import set_determinism


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for M5 synthetic checks."""
    parser = argparse.ArgumentParser(
        description="Run M5 synthetic forecasting and link checks on S1-S3."
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=["S1", "S2", "S3"],
        default=["S1", "S2", "S3"],
        help="Synthetic datasets to run (default: S1 S2 S3).",
    )
    parser.add_argument(
        "--labels",
        choices=["true", "kns"],
        default="true",
        help="Regime label source (default: true; kns raises ValueError).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Integer base random seed (default: 0).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=5000,
        help="Series length n (default: 5000).",
    )
    parser.add_argument(
        "--draft",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use draft grid (default: True; pass --no-draft for full grid).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results",
        help="Output directory for CSVs and synthetic_checks.json (default: results).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run synthetic checks on S1-S3, and write JSON output.

    CLI flags:
    - ``--sets``: subset of ``{S1, S2, S3}`` (default ``['S1', 'S2', 'S3']``)
    - ``--labels``: ``{true, kns}`` (default ``'true'``; ``'kns'`` raises ``ValueError``)
    - ``--seed``: integer base seed (default ``0``)
    - ``--n``: series length (default ``5000``)
    - ``--draft`` / ``--no-draft``: draft grid toggle (default ``True``)
    - ``--out``: output directory (default ``'results'``)

    Configures float64, ``torch.use_deterministic_algorithms(True)``,
    ``torch.set_num_threads(1)``, and initial numpy/torch seeding from
    ``--seed``, then runs ``regrnn.checks.run_synthetic_check`` per set
    (which deterministically reseeds per set, per model, and per config from
    ``--seed``, so ``--sets S2`` alone is bit-identical to ``--sets S1 S2 S3``).
    Writes ``{out}/synthetic_checks.json`` with top-level ``labels`` and set
    entries, and prints ``labels=true`` plus a one-line summary per set to stdout.

    Returns
    -------
    int
        Exit status ``0`` on completion.
    """
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.labels == "kns":
        raise ValueError(KNS_REJECT_MSG)
    if args.labels != "true":
        raise ValueError(f"Unsupported labels mode {args.labels!r}; expected 'true'.")

    np.random.seed(args.seed)
    set_determinism(args.seed)

    payload: dict[str, Any] = {"labels": args.labels}
    print(f"labels={args.labels}")

    for name in args.sets:
        entry = run_synthetic_check(
            name=name,
            n=args.n,
            seed=args.seed,
            draft=bool(args.draft),
            out_dir=args.out,
            labels=args.labels,
        )
        payload[name] = entry
        print(
            f"{name}: rmse_net={entry['rmse_net']:.6f} "
            f"rmse_vanilla={entry['rmse_vanilla']:.6f} "
            f"ratio={entry['ratio']:.4f} "
            f"L1_net={entry['L1_net']:.6f} "
            f"L1_chain={entry['L1_chain']:.6f} "
            f"L1_diff={entry['L1_diff']:+.6f} "
            f"link_diff={entry['link_check_abs_diff']:.2e} "
            f"rmse/sigma={entry['rmse_over_noise']:.4f} "
            f"time={entry['wall_time_s']:.2f}s"
        )

    out_path = Path(args.out) / "synthetic_checks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
