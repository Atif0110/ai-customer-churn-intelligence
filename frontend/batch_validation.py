"""Validate batch-upload data before it can trigger backend requests."""

from __future__ import annotations

from io import BytesIO
from math import isfinite

import pandas as pd

MAX_BATCH_BYTES = 2 * 1024 * 1024
MAX_BATCH_ROWS = 20

_ALIASES = {
    "usage_hours": "v1",
    "usage": "v1",
    "support_tickets": "v2",
    "tickets": "v2",
    "tenure_months": "v3",
    "tenure": "v3",
}
_RANGES = {"v1": (0, 100), "v2": (0, 15), "v3": (0, 60)}


def parse_batch_csv(contents: bytes) -> pd.DataFrame:
    """Return a normalized, bounded profile frame or raise a safe validation error."""
    if len(contents) > MAX_BATCH_BYTES:
        raise ValueError("CSV is larger than the 2 MB limit.")

    try:
        frame = pd.read_csv(BytesIO(contents))
    except pd.errors.EmptyDataError as exc:
        raise ValueError("CSV contains no column headers or profile rows.") from exc
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise ValueError("CSV could not be read. Use a standard UTF-8 CSV file.") from exc

    frame.columns = [str(column).strip().lower() for column in frame.columns]
    frame = frame.rename(columns=_ALIASES)
    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    required = ("v1", "v2", "v3")
    if any(column in required for column in duplicated):
        raise ValueError("CSV has more than one column for a required profile field.")

    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("CSV contains no profile rows.")
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError("CSV contains more than the 20 row limit.")

    profiles = pd.DataFrame(index=frame.index)
    labels = {
        "v1": "Monthly usage hours",
        "v2": "Support tickets per month",
        "v3": "Customer tenure in months",
    }
    for field in required:
        values = pd.to_numeric(frame[field], errors="coerce")
        invalid_number = values.isna() | ~values.map(lambda value: isfinite(float(value)))
        if invalid_number.any():
            row = int(invalid_number.to_numpy().argmax()) + 1
            raise ValueError(f"Row {row}: {labels[field]} must be a finite number.")

        minimum, maximum = _RANGES[field]
        out_of_range = (values < minimum) | (values > maximum)
        if out_of_range.any():
            row = int(out_of_range.to_numpy().argmax()) + 1
            raise ValueError(
                f"Row {row}: {labels[field]} must be between {minimum} and {maximum}."
            )
        if field == "v2":
            fractional = values.mod(1) != 0
            if fractional.any():
                row = int(fractional.to_numpy().argmax()) + 1
                raise ValueError(f"Row {row}: support tickets must be a whole number.")
        profiles[field] = values.astype(float)

    return profiles.reset_index(drop=True)
