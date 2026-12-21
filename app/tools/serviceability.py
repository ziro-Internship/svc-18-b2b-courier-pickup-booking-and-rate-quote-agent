"""Deterministic pincode serviceability lookup backed by local CSV data."""
import csv
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

PINCODES_CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "pincodes.csv"
_REQUIRED_COLUMNS = {"pincode", "zone", "is_oda", "transit_days"}


def _unserviceable_result(pincode: str) -> dict[str, Any]:
    return {
        "pincode": pincode,
        "serviceable": False,
        "zone": None,
        "is_oda": False,
        "transit_days": 0,
    }


def _parse_bool(raw: str) -> bool | None:
    value = raw.strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    return None


def _parse_row(row: dict[Any, Any], has_serviceable_col: bool) -> dict[str, Any] | None:
    """Validate and convert a single CSV row to typed Python values."""
    if None in row or any(value is None for value in row.values()):
        return None

    pincode = row["pincode"].strip()
    zone = row["zone"].strip().upper()
    is_oda = _parse_bool(row["is_oda"])
    if not pincode or not zone or is_oda is None:
        return None

    try:
        transit_days = int(row["transit_days"].strip())
    except (TypeError, ValueError):
        return None
    if transit_days < 0:
        return None

    if has_serviceable_col:
        serviceable = _parse_bool(row["serviceable"])
        if serviceable is None:
            return None
    else:
        # Existing project CSV schema omits `serviceable`; derive from transit_days.
        serviceable = transit_days > 0

    return {
        "pincode": pincode,
        "serviceable": serviceable,
        "zone": zone,
        "is_oda": is_oda,
        "transit_days": transit_days,
    }


def lookup_pincode_serviceability(
    pincode: str,
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """Look up a six-digit Indian pincode in the local synthetic pincodes CSV.

    Supports both schemas:
    - ``pincode,serviceable,zone,is_oda,transit_days``
    - ``pincode,city,state,zone,is_oda,transit_days`` (existing repository schema;
      derives ``serviceable`` as ``transit_days > 0``)

    Never invents serviceability data for invalid, missing, or malformed entries.

    Args:
        pincode: Six-digit pincode string.
        csv_path: Optional path override for testing; defaults to ``data/pincodes.csv``.

    Returns:
        Dictionary with keys ``pincode``, ``serviceable``, ``zone``, ``is_oda``,
        and ``transit_days``.
    """
    normalized = pincode.strip() if isinstance(pincode, str) else ("" if pincode is None else str(pincode).strip())
    if len(normalized) != 6 or not normalized.isascii() or not normalized.isdigit():
        return _unserviceable_result(normalized)

    path = Path(csv_path) if csv_path is not None else PINCODES_CSV_PATH
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or [])
            if not _REQUIRED_COLUMNS.issubset(fieldnames):
                return _unserviceable_result(normalized)
            has_serviceable_col = "serviceable" in fieldnames

            matches: list[dict[str, Any]] = []
            for row in reader:
                if None in row or row.get("pincode") is None:
                    continue
                if row["pincode"].strip() != normalized:
                    continue
                parsed = _parse_row(row, has_serviceable_col)
                if parsed is None:
                    return _unserviceable_result(normalized)
                matches.append(parsed)
    except (OSError, UnicodeError, csv.Error):
        return _unserviceable_result(normalized)

    if len(matches) != 1:
        return _unserviceable_result(normalized)

    return matches[0]


@tool
def check_pincode_serviceability(pincode: str) -> dict[str, Any]:
    """Check whether a six-digit Indian pincode is serviceable using local CSV data.

    Returns a dictionary containing ``pincode``, ``serviceable``, ``zone``,
    ``is_oda``, and ``transit_days``. Never invents coverage for unknown pincodes.
    """
    return lookup_pincode_serviceability(pincode)
