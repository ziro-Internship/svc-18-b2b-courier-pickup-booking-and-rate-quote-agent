"""Deterministic pincode serviceability lookup backed by local CSV data."""
import csv
import logging
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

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


def _lookup_error(
    pincode: str,
    error: str,
    message: str,
) -> dict[str, Any]:
    return {
        **_unserviceable_result(pincode),
        "status": "ERROR",
        "error": error,
        "message": message,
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
    if len(pincode) != 6 or not pincode.isascii() or not pincode.isdigit():
        return None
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
        return _lookup_error(
            normalized,
            "invalid_pincode",
            "Pincode must contain exactly 6 ASCII digits.",
        )

    path = Path(csv_path) if csv_path is not None else PINCODES_CSV_PATH
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or [])
            if not _REQUIRED_COLUMNS.issubset(fieldnames):
                logger.error("Pincode serviceability CSV is missing required columns.")
                return _lookup_error(
                    normalized,
                    "serviceability_data_error",
                    "Serviceability data is temporarily unavailable.",
                )
            has_serviceable_col = "serviceable" in fieldnames

            matches: list[dict[str, Any]] = []
            for row in reader:
                if None in row or row.get("pincode") is None:
                    logger.error("Pincode serviceability CSV contains an incomplete record.")
                    return _lookup_error(
                        normalized,
                        "serviceability_data_error",
                        "Serviceability data is temporarily unavailable.",
                    )
                row_pincode = row["pincode"].strip()
                if row_pincode != normalized:
                    continue
                if any(value is None for value in row.values()):
                    logger.error("Pincode serviceability CSV contains an incomplete matching record.")
                    return _lookup_error(
                        normalized,
                        "serviceability_data_error",
                        "Serviceability data is temporarily unavailable.",
                    )
                parsed = _parse_row(row, has_serviceable_col)
                if parsed is None:
                    logger.error("Pincode serviceability CSV contains an invalid matching record.")
                    return _lookup_error(
                        normalized,
                        "serviceability_data_error",
                        "Serviceability data is temporarily unavailable.",
                    )
                matches.append(parsed)
    except (OSError, UnicodeError, csv.Error):
        logger.exception("Pincode serviceability CSV lookup failed.")
        return _lookup_error(
            normalized,
            "serviceability_data_error",
            "Serviceability data is temporarily unavailable.",
        )

    if len(matches) != 1:
        if matches:
            logger.error("Pincode serviceability CSV contains duplicate records.")
            return _lookup_error(
                normalized,
                "serviceability_data_error",
                "Serviceability data is temporarily unavailable.",
            )
        return _lookup_error(
            normalized,
            "unknown_pincode",
            "Pincode was not found in the serviceability dataset.",
        )

    return matches[0]


@tool
def check_pincode_serviceability(pincode: str) -> dict[str, Any]:
    """Check whether a six-digit Indian pincode is serviceable using local CSV data.

    Returns a dictionary containing ``pincode``, ``serviceable``, ``zone``,
    ``is_oda``, and ``transit_days``. Never invents coverage for unknown pincodes.
    """
    return lookup_pincode_serviceability(pincode)
