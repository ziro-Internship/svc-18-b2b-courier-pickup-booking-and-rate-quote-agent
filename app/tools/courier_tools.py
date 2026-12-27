"""Read-only courier lookups backed by the project's synthetic CSV datasets."""
import csv
import json
import math
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path

from langchain_core.tools import tool

PINCODE_DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "pincodes.csv"
RATE_CARD_DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "rate_card.csv"


class _DataFileError(Exception):
    """Raised when a synthetic dataset cannot provide a valid lookup."""


def _read_csv(path: Path, required_columns: set[str], dataset_name: str) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as data_file:
            reader = csv.DictReader(data_file)
            if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
                raise _DataFileError(f"The {dataset_name} dataset is missing required columns.")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise _DataFileError(f"The {dataset_name} dataset contains an incomplete record.")
            return rows
    except (OSError, UnicodeError, csv.Error) as exc:
        raise _DataFileError(f"The {dataset_name} dataset could not be read.") from exc


def _json_result(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


@tool
def check_pincode_serviceability(pincode: str) -> str:
    """Look up a six-digit pincode in the synthetic serviceability dataset."""
    normalized_pincode = pincode.strip() if isinstance(pincode, str) else ""
    if (
        len(normalized_pincode) != 6
        or not normalized_pincode.isascii()
        or not normalized_pincode.isdigit()
    ):
        return _json_result({
            "found": False,
            "error": "invalid_pincode",
            "message": "Pincode must contain exactly 6 digits.",
        })

    required_columns = {"pincode", "city", "state", "zone", "is_oda", "transit_days"}
    try:
        rows = _read_csv(PINCODE_DATA_FILE, required_columns, "pincode")
    except _DataFileError as exc:
        return _json_result({"error": "data_error", "message": str(exc)})

    matches = [row for row in rows if row.get("pincode") == normalized_pincode]
    if not matches:
        return _json_result({
            "found": False,
            "error": "unknown_pincode",
            "message": "Pincode was not found in the synthetic dataset.",
        })
    if len(matches) > 1:
        return _json_result({"error": "data_error", "message": "Pincode dataset contains duplicate records."})

    row = matches[0]
    oda_value = row.get("is_oda", "").strip().lower()
    if oda_value not in {"true", "false"}:
        return _json_result({"error": "data_error", "message": "Pincode dataset contains an invalid ODA value."})
    try:
        transit_days = int(row["transit_days"])
    except (KeyError, TypeError, ValueError):
        return _json_result({"error": "data_error", "message": "Pincode dataset contains invalid transit days."})

    if not all(row.get(field, "").strip() for field in ("city", "state", "zone")) or transit_days < 0:
        return _json_result({"error": "data_error", "message": "Pincode dataset contains an invalid record."})

    return _json_result({
        "found": True,
        "pincode": normalized_pincode,
        "city": row["city"].strip(),
        "state": row["state"].strip(),
        "zone": row["zone"].strip(),
        "is_oda": oda_value == "true",
        "transit_days": transit_days,
        "data_source": "synthetic",
    })


@tool
def search_rate_card(zone: str, weight_kg: float) -> str:
    """Find a synthetic zone rate and its applicable minimum/additional weight slabs."""
    normalized_zone = zone.strip().upper() if isinstance(zone, str) else ""
    if not normalized_zone:
        return _json_result({
            "found": False,
            "error": "zone_not_found",
            "message": "A zone is required to search the synthetic rate card.",
        })
    if isinstance(weight_kg, bool) or not isinstance(weight_kg, (int, float)):
        return _json_result({
            "found": False,
            "error": "invalid_weight",
            "message": "Weight must be a finite number greater than 0 kg.",
        })
    try:
        numeric_weight = float(weight_kg)
    except (OverflowError, TypeError, ValueError):
        numeric_weight = math.nan
    if not math.isfinite(numeric_weight) or numeric_weight <= 0:
        return _json_result({
            "found": False,
            "error": "invalid_weight",
            "message": "Weight must be a finite number greater than 0 kg.",
        })

    required_columns = {
        "zone",
        "min_weight_kg",
        "base_rate_inr",
        "additional_weight_kg",
        "additional_rate_inr",
        "fuel_surcharge_percent",
        "cod_fee_percent",
        "gst_percent",
    }
    try:
        rows = _read_csv(RATE_CARD_DATA_FILE, required_columns, "rate card")
    except _DataFileError as exc:
        return _json_result({"error": "data_error", "message": str(exc)})

    matches = [row for row in rows if row.get("zone", "").strip().upper() == normalized_zone]
    if not matches:
        return _json_result({
            "found": False,
            "error": "zone_not_found",
            "message": "Zone was not found in the synthetic rate card.",
        })
    if len(matches) > 1:
        return _json_result({"error": "data_error", "message": "Rate card contains duplicate zone records."})

    row = matches[0]
    try:
        minimum_weight = Decimal(row["min_weight_kg"])
        base_rate = Decimal(row["base_rate_inr"])
        additional_weight = Decimal(row["additional_weight_kg"])
        additional_rate = Decimal(row["additional_rate_inr"])
        percentages = {
            "fuel_surcharge_percent": Decimal(row["fuel_surcharge_percent"]),
            "cod_fee_percent": Decimal(row["cod_fee_percent"]),
            "gst_percent": Decimal(row["gst_percent"]),
        }
        weight = Decimal(str(numeric_weight))
    except (KeyError, InvalidOperation, TypeError, ValueError):
        return _json_result({"error": "data_error", "message": "Rate card contains invalid numeric values."})

    numeric_values = [minimum_weight, base_rate, additional_weight, additional_rate, *percentages.values()]
    if (
        any(not value.is_finite() for value in numeric_values)
        or minimum_weight <= 0
        or base_rate < 0
        or additional_weight <= 0
        or additional_rate < 0
        or any(value < 0 for value in percentages.values())
    ):
        return _json_result({"error": "data_error", "message": "Rate card contains invalid numeric values."})

    additional_slabs = max(
        0,
        int(((weight - minimum_weight) / additional_weight).to_integral_value(rounding=ROUND_CEILING)),
    )
    billed_weight = minimum_weight + additional_slabs * additional_weight
    slab_rate = base_rate + additional_slabs * additional_rate

    return _json_result({
        "found": True,
        "zone": normalized_zone,
        "weight_kg": numeric_weight,
        "applicable_slab": {
            "minimum_weight_kg": float(minimum_weight),
            "additional_weight_kg": float(additional_weight),
            "additional_slabs": additional_slabs,
            "billed_weight_kg": float(billed_weight),
            "transport_rate_inr_before_surcharges": float(slab_rate),
        },
        "rate_card": {
            "base_rate_inr": float(base_rate),
            "additional_rate_inr": float(additional_rate),
            **{name: float(value) for name, value in percentages.items()},
        },
        "data_source": "synthetic",
    })
