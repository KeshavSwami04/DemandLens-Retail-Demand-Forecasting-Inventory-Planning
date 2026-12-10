"""Data loading and raw dataset verification for DemandLens."""

from pathlib import Path
from typing import Dict, Optional, Tuple
import pandas as pd

REQUIRED_FILES = (
    "sales_train_validation.csv",
    "sales_train_evaluation.csv",
    "calendar.csv",
    "sell_prices.csv",
    "sample_submission.csv",
)


def find_raw_data_dir(base_dir: Optional[Path] = None) -> Path:
    """Locate the directory containing all required M5 CSV files."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    candidates = [
        root / "data" / "raw",
        root / "m5-forecasting-accuracy",
        root,
    ]
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / f).is_file() for f in REQUIRED_FILES):
            return candidate
    raise FileNotFoundError(
        f"Could not locate all required M5 CSV files ({', '.join(REQUIRED_FILES)}) "
        f"in {[str(c) for c in candidates]}."
    )


def verify_raw_files(raw_dir: Optional[Path] = None) -> Dict[str, int]:
    """Verify that every required M5 CSV exists and is non-empty; return file sizes in bytes."""
    data_dir = find_raw_data_dir(raw_dir) if raw_dir is None else Path(raw_dir)
    sizes: Dict[str, int] = {}
    for fname in REQUIRED_FILES:
        fpath = data_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {fpath}")
        size = fpath.stat().st_size
        if size == 0:
            raise ValueError(f"Dataset file is empty (0 bytes): {fpath}")
        sizes[fname] = size
    return sizes


def load_calendar(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load calendar.csv with parsed dates and compact integer dtypes."""
    data_dir = find_raw_data_dir(raw_dir)
    cal = pd.read_csv(data_dir / "calendar.csv")
    cal["date"] = pd.to_datetime(cal["date"])
    cal["d_num"] = cal["d"].str.replace("d_", "", regex=False).astype("int16")
    for col in ("wday", "month", "snap_CA", "snap_TX", "snap_WI"):
        cal[col] = cal[col].astype("int8")
    cal["year"] = cal["year"].astype("int16")
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int32")
    return cal


def load_sell_prices(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load sell_prices.csv with memory-efficient dtypes."""
    data_dir = find_raw_data_dir(raw_dir)
    prices = pd.read_csv(
        data_dir / "sell_prices.csv",
        dtype={
            "store_id": "category",
            "item_id": "string",
            "wm_yr_wk": "int32",
            "sell_price": "float32",
        },
    )
    return prices


def load_sales_train_validation(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load sales_train_validation.csv (d_1 through d_1913) with compact integer dtypes."""
    data_dir = find_raw_data_dir(raw_dir)
    path = data_dir / "sales_train_validation.csv"
    header = pd.read_csv(path, nrows=0).columns.tolist()
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in header if c.startswith("d_")]
    dtypes = {col: "string" for col in id_cols}
    dtypes.update({col: "int16" for col in day_cols})
    return pd.read_csv(path, dtype=dtypes)


def load_all_raw(raw_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Verify raw files and load sales_train_validation, calendar, and sell_prices."""
    data_dir = find_raw_data_dir(raw_dir)
    verify_raw_files(data_dir)
    sales = load_sales_train_validation(data_dir)
    calendar = load_calendar(data_dir)
    prices = load_sell_prices(data_dir)
    return sales, calendar, prices
