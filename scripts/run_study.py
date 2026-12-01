"""Run the regime-aware RNN study end to end.

    PYTHONPATH=src python scripts/run_study.py --data data/sp500_daily_returns.csv --out results/sp500
    PYTHONPATH=src python scripts/run_study.py --synthetic paper --out results/paper
    PYTHONPATH=src python scripts/run_study.py --synthetic S1 --out results/S1

--draft (default) uses n_h, tau in {8, 16}, eta = 1e-3, lambda in {0.1, 1}, <= 60 epochs per stage;
--no-draft runs the full grid (100 configurations x 2 lambdas, <= 200 epochs: many hours).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from regrnn.study import paper_table, prepare_paper_set, prepare_sp500, run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help="CSV with (dlycaldt, sprtrn) or (date, return)")
    src.add_argument("--synthetic", choices=["S1", "S2", "S3", "paper"])
    ap.add_argument("--start", default="1982-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--train-end", default="2014-12-31")
    ap.add_argument("--val-end", default="2023-12-31")
    ap.add_argument("--kns-json", type=Path, default=None,
                    help="reuse KNS parameters (keys m, sigma, P) instead of fitting them")
    ap.add_argument("--labels", choices=["smoothed", "filtered"], default="smoothed",
                    help="S&P 500 regime targets: hindsight (smoothed) or real-time (filtered) KNS regimes")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draft", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args(argv)

    if a.data is not None:
        prep = prepare_sp500(a.data, a.start, a.end, a.train_end, a.val_end, kns_json=a.kns_json,
                             labels_from=a.labels)
        run(prep, a.out, draft=a.draft, seed=a.seed)
        return 0
    names = ["S1", "S2", "S3"] if a.synthetic == "paper" else [a.synthetic]
    results = {name: run(prepare_paper_set(name, n=a.n, seed=a.seed), a.out / name, draft=a.draft, seed=a.seed)
               for name in names}
    if len(results) > 1:
        print(paper_table(results, a.out).round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
