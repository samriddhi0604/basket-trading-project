import yfinance as yf
import pandas as pd
from typing import List, Tuple

DEFAULT_ETFS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLY"]


def fetch_data(tickers: List[str] = DEFAULT_ETFS, start: str = None, end: str = None) -> pd.DataFrame:
    if start is None:
        start = (pd.Timestamp.today() - pd.Timedelta(days=5*365)).strftime('%Y-%m-%d')
    if end is None:
        end = pd.Timestamp.today().strftime('%Y-%m-%d')
    raw = yf.download(tickers, start=start, end=end)
    if raw.empty:
        raise ValueError("No data returned from yfinance. Check tickers and date range.")
    # For multi-ticker, columns are MultiIndex
    if isinstance(raw.columns, pd.MultiIndex):
        if ('Adj Close' in raw.columns.get_level_values(0)):
            data = raw['Adj Close']
        elif ('Close' in raw.columns.get_level_values(0)):
            data = raw['Close']
        else:
            raise KeyError("No 'Adj Close' or 'Close' found in downloaded data. Data columns: {}".format(list(raw.columns)))
    else:
        # Single ticker case
        if 'Adj Close' in raw.columns:
            data = raw['Adj Close']
        elif 'Close' in raw.columns:
            data = raw['Close']
        else:
            raise KeyError("No 'Adj Close' or 'Close' found in downloaded data. Data columns: {}".format(list(raw.columns)))
    data = data.dropna(how='all')
    data = data.ffill().bfill()
    data.index = pd.to_datetime(data.index)
    return data


def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    missing = df.isnull().sum()
    issues = [col for col in df.columns if missing[col] > 0]
    return (len(issues) == 0, issues)
