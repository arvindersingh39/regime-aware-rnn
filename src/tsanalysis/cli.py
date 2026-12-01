"""Command line: `tsanalysis data.csv --out report/`."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tsanalysis", description="General analysis of one time series: properties, "
                                "volatility, autocorrelation, stationarity, seasonality, GARCH, ARMA and regimes.")
    p.add_argument("file", help="CSV, Excel or Parquet file with a date column and a value column")
    p.add_argument("--out", default=None, help="output folder (default: <file name>_report)")
    p.add_argument("--date-col", default=None, help="date column (detected if omitted)")
    p.add_argument("--value-col", default=None, help="value column (the numeric column with most values if omitted)")
    p.add_argument("--kind", default="auto", choices=["auto", "level", "change"],
                   help="treat the series as a level (analyse its changes) or as a change already")
    p.add_argument("--name", default=None, help="display name used in titles")
    p.add_argument("--units", default="", help="units of the values, e.g. USD, ppm or %%")
    p.add_argument("--regimes", default="auto", help="auto, 0 (skip), 2 or 3")
    p.add_argument("--no-garch", action="store_true", help="skip the GARCH(1,1) fit")
    p.add_argument("--no-arma", action="store_true", help="skip the ARMA order search")
    a = p.parse_args(argv)

    from pathlib import Path

    from .report import analyse

    out = a.out or f"{Path(a.file).stem}_report"
    try:
        rep = analyse(a.file, out, date_col=a.date_col, value_col=a.value_col, kind=a.kind, name=a.name,
                      units=a.units, regimes=a.regimes if a.regimes == "auto" else int(a.regimes),
                      garch=False if a.no_garch else "auto", arma=not a.no_arma)
    except ValueError as e:
        print(f"tsanalysis: {e}", file=sys.stderr)
        return 2
    i = rep.info
    print(f"{i.name}: {i.freq.label}, {i.span}, n = {i.n:,}, treated as a {i.kind}")
    for row in rep.verdict:
        print(f"  {row['Question']:<34} {row['Answer']:<14} {row['Evidence']}")
    print(f"Report written to {Path(out) / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
