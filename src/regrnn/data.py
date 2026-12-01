"""Daily return data loader and validator."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


def load_returns(
    path_or_frame: str | os.PathLike[str] | pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.Series:
    """Load daily simple returns and convert to per cent log returns.

    Accepts a CSV path or DataFrame containing either ``(dlycaldt, sprtrn)`` or
    ``(date, return)`` (else raises ``ValueError``). Parses dates via
    ``pd.to_datetime``, drops rows with NaN returns, raises ``ValueError`` on
    unparseable dates, duplicate dates, or simple returns ``<= -1`` (or
    non-finite), sorts ascending by date, keeps ``start <= date <= end``
    inclusively, and computes ``r_t = 100 * np.log1p(R_t)``.

    Returns:
        pd.Series of float64 per cent log returns named ``'r'`` with a sorted
        unique ``DatetimeIndex`` named ``'date'``.
    """
    if isinstance(path_or_frame, pd.DataFrame):
        df = path_or_frame.copy()
    else:
        df = pd.read_csv(path_or_frame)

    cols = set(df.columns)
    if "dlycaldt" in cols and "sprtrn" in cols:
        date_col, ret_col = "dlycaldt", "sprtrn"
    elif "date" in cols and "return" in cols:
        date_col, ret_col = "date", "return"
    else:
        raise ValueError(
            "Input must contain columns ('dlycaldt', 'sprtrn') or ('date', 'return')."
        )

    try:
        dates = pd.to_datetime(df[date_col])
    except Exception as exc:
        raise ValueError(f"Failed to parse dates in column '{date_col}'.") from exc

    if dates.isna().any():
        raise ValueError(f"Column '{date_col}' contains missing or unparseable dates.")

    try:
        returns = pd.to_numeric(df[ret_col])
    except Exception as exc:
        raise ValueError(f"Failed to convert column '{ret_col}' to numeric.") from exc

    valid_mask = ~returns.isna()
    dates = dates.loc[valid_mask]
    returns = returns.loc[valid_mask].astype(np.float64)

    if dates.duplicated().any():
        raise ValueError("Duplicate dates found in return series.")

    ret_vals = returns.to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(ret_vals)):
        raise ValueError("Non-finite return values encountered.")
    if np.any(ret_vals <= -1.0):
        raise ValueError("Simple returns must be strictly greater than -1.")

    idx = pd.DatetimeIndex(dates, name="date")
    series_ret = pd.Series(ret_vals, index=idx, dtype=np.float64)
    series_ret = series_ret.sort_index(ascending=True, kind="mergesort")

    if start is not None:
        start_ts = pd.Timestamp(start)
        if pd.isna(start_ts):
            raise ValueError("Invalid start date.")
        series_ret = series_ret.loc[series_ret.index >= start_ts]

    if end is not None:
        end_ts = pd.Timestamp(end)
        if pd.isna(end_ts):
            raise ValueError("Invalid end date.")
        series_ret = series_ret.loc[series_ret.index <= end_ts]

    r_vals = 100.0 * np.log1p(series_ret.to_numpy(dtype=np.float64, copy=False))
    return pd.Series(r_vals, index=series_ret.index, name="r", dtype=np.float64)
