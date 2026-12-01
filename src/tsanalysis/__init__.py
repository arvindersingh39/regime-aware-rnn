"""tsanalysis: one-call analysis of any time series.

    >>> from tsanalysis import analyse
    >>> report = analyse("prices.csv", "prices_report")

Detects the date and value columns, the frequency and whether the series is a level or a change,
then writes a Markdown report with figures whose labels, windows and lags adapt to the data.
"""

from .load import Frequency, SeriesInfo, detect_frequency, detect_kind, load_series
from .report import Report, analyse

__all__ = ["Frequency", "Report", "SeriesInfo", "analyse", "detect_frequency", "detect_kind", "load_series"]
__version__ = "0.1.0"
