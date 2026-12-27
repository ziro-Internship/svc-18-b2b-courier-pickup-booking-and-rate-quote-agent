"""Deterministic shipping rate calculator backed by the local rate card CSV.

All shipping arithmetic (volumetric weight, chargeable weight, slab billing,
fuel surcharge, ODA surcharge, COD charge, GST, and final total) runs strictly
in pure Python using ``decimal.Decimal``. The LLM must never perform these
calculations itself.
"""
import csv
import logging
import math
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

RATE_CARD_CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "rate_card.csv"

# Synthetic/mock pricing configuration constants used when rate_card.csv does
# not provide these optional columns. Update here to match client configuration.
VOLUMETRIC_DIVISOR_CM3_PER_KG = Decimal("5000")
DEFAULT_ODA_CHARGE_INR = Decimal("150.00")
DEFAULT_MIN_COD_FEE_INR = Decimal("50.00")

_TWO_DP = Decimal("0.01")
_THREE_DP = Decimal("0.001")
_HUNDRED = Decimal("100")
_REQUIRED_COLUMNS = {
    "zone",
    "min_weight_kg",
    "base_rate_inr",
    "additional_weight_kg",
    "additional_rate_inr",
    "fuel_surcharge_percent",
    "cod_fee_percent",
    "gst_percent",
}


def _round_money(value: Decimal) -> Decimal:
    return value.quantize(_TWO_DP, rounding=ROUND_HALF_UP)


def _round_weight(value: Decimal) -> Decimal:
    return value.quantize(_THREE_DP, rounding=ROUND_HALF_UP)


def _to_finite_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return dec if dec.is_finite() else None


def _load_zone_rate(zone: str, path: Path) -> dict[str, Decimal]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or [])
            if not _REQUIRED_COLUMNS.issubset(fieldnames):
                logger.error("Rate card CSV is missing required columns.")
                raise ValueError("The rate card dataset is missing required columns.")
            has_oda_col = "oda_charge_inr" in fieldnames
            has_min_cod_col = "min_cod_fee_inr" in fieldnames

            matches: list[dict[Any, Any]] = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    logger.error("Rate card CSV contains an incomplete record.")
                    raise ValueError("The rate card dataset contains a malformed row.")
                if row["zone"].strip().upper() == zone:
                    matches.append(row)
    except (OSError, UnicodeError, csv.Error):
        logger.exception("Rate card CSV lookup failed.")
        raise ValueError("The rate card dataset could not be read.") from None

    if not matches:
        raise ValueError(f"Zone '{zone}' was not found in the rate card.")
    if len(matches) > 1:
        logger.error("Rate card CSV contains duplicate entries for zone %s.", zone)
        raise ValueError(f"The rate card contains duplicate entries for zone '{zone}'.")

    row = matches[0]
    try:
        parsed = {
            "min_weight_kg": Decimal(row["min_weight_kg"].strip()),
            "base_rate_inr": Decimal(row["base_rate_inr"].strip()),
            "additional_weight_kg": Decimal(row["additional_weight_kg"].strip()),
            "additional_rate_inr": Decimal(row["additional_rate_inr"].strip()),
            "fuel_surcharge_percent": Decimal(row["fuel_surcharge_percent"].strip()),
            "cod_fee_percent": Decimal(row["cod_fee_percent"].strip()),
            "gst_percent": Decimal(row["gst_percent"].strip()),
            "oda_charge_inr": (
                Decimal(row["oda_charge_inr"].strip()) if has_oda_col else DEFAULT_ODA_CHARGE_INR
            ),
            "min_cod_fee_inr": (
                Decimal(row["min_cod_fee_inr"].strip()) if has_min_cod_col else DEFAULT_MIN_COD_FEE_INR
            ),
        }
    except (KeyError, InvalidOperation, ValueError) as exc:
        logger.error("Rate card CSV contains invalid numeric values for zone %s.", zone)
        raise ValueError("The rate card contains invalid numeric values.") from exc

    if (
        any(not val.is_finite() for val in parsed.values())
        or parsed["min_weight_kg"] <= 0
        or parsed["additional_weight_kg"] <= 0
        or any(
            parsed[key] < 0
            for key in (
                "base_rate_inr",
                "additional_rate_inr",
                "fuel_surcharge_percent",
                "cod_fee_percent",
                "gst_percent",
                "oda_charge_inr",
                "min_cod_fee_inr",
            )
        )
    ):
        raise ValueError("The rate card contains out-of-range numeric values.")

    return parsed


def calculate_shipping_rate(
    weight_kg: float,
    length_cm: float,
    width_cm: float,
    height_cm: float,
    zone: str,
    is_oda: bool = False,
    cod_amount: float = 0.0,
    rate_card_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministically calculate a synthetic B2B shipping quote in INR.

    Uses ``volumetric_weight_kg = (length_cm * width_cm * height_cm) / 5000``,
    ``chargeable_weight_kg = max(actual_weight_kg, volumetric_weight_kg)``,
    zone-based minimum and additional weight slabs from ``data/rate_card.csv``,
    fuel surcharge on freight subtotal, flat mock ODA surcharge when
    ``is_oda=True`` (unless ``oda_charge_inr`` is present in CSV), COD fee
    ``max(50, cod_amount * cod_fee_percent / 100)`` when ``cod_amount > 0``
    (unless ``min_cod_fee_inr`` is present in CSV), and GST on the complete
    taxable subtotal (freight + fuel + ODA + COD).

    Args:
        weight_kg: Actual parcel weight in kg (must be > 0).
        length_cm: Parcel length in cm (must be > 0).
        width_cm: Parcel width in cm (must be > 0).
        height_cm: Parcel height in cm (must be > 0).
        zone: Delivery zone identifier (e.g., ``"A"``–``"E"``).
        is_oda: Whether the location is an Out of Delivery Area.
        cod_amount: Cash-on-delivery collection amount in INR (must be >= 0).
        rate_card_path: Optional path override for testing; defaults to ``data/rate_card.csv``.

    Returns:
        Itemized pricing breakdown dict.

    Raises:
        ValueError: If any input is invalid or the rate card lookup fails.
    """
    actual_weight = _to_finite_decimal(weight_kg)
    if actual_weight is None or actual_weight <= 0:
        raise ValueError("weight_kg must be a finite number greater than 0.")

    dimensions = {}
    for name, raw_value in (("length_cm", length_cm), ("width_cm", width_cm), ("height_cm", height_cm)):
        dim = _to_finite_decimal(raw_value)
        if dim is None or dim <= 0:
            raise ValueError(f"{name} must be a finite number greater than 0.")
        dimensions[name] = dim

    if not isinstance(is_oda, bool):
        raise ValueError("is_oda must be a boolean.")

    cod_dec = _to_finite_decimal(cod_amount)
    if cod_dec is None or cod_dec < 0:
        raise ValueError("cod_amount must be a finite number greater than or equal to 0.")

    normalized_zone = zone.strip().upper() if isinstance(zone, str) else ""
    if not normalized_zone:
        raise ValueError("zone must be a non-empty string.")

    path = Path(rate_card_path) if rate_card_path is not None else RATE_CARD_CSV_PATH
    rate = _load_zone_rate(normalized_zone, path)

    volumetric_weight = (
        dimensions["length_cm"] * dimensions["width_cm"] * dimensions["height_cm"]
    ) / VOLUMETRIC_DIVISOR_CM3_PER_KG
    chargeable_weight = max(actual_weight, volumetric_weight)

    min_weight = rate["min_weight_kg"]
    additional_step = rate["additional_weight_kg"]
    if chargeable_weight <= min_weight:
        additional_slabs = 0
    else:
        additional_slabs = int(
            ((chargeable_weight - min_weight) / additional_step).to_integral_value(rounding=ROUND_CEILING)
        )

    billed_weight = min_weight + additional_slabs * additional_step
    base_rate = _round_money(rate["base_rate_inr"])
    additional_weight_charge = _round_money(additional_slabs * rate["additional_rate_inr"])
    freight_subtotal = _round_money(base_rate + additional_weight_charge)

    fuel_surcharge = _round_money(freight_subtotal * rate["fuel_surcharge_percent"] / _HUNDRED)
    oda_charge = _round_money(rate["oda_charge_inr"]) if is_oda else Decimal("0.00")
    if cod_dec > 0:
        cod_percent_fee = cod_dec * rate["cod_fee_percent"] / _HUNDRED
        cod_charge = _round_money(max(rate["min_cod_fee_inr"], cod_percent_fee))
    else:
        cod_charge = Decimal("0.00")

    subtotal_before_gst = _round_money(freight_subtotal + fuel_surcharge + oda_charge + cod_charge)
    gst_amount = _round_money(subtotal_before_gst * rate["gst_percent"] / _HUNDRED)
    total = _round_money(subtotal_before_gst + gst_amount)

    return {
        "zone": normalized_zone,
        "is_oda": is_oda,
        "cod_amount_inr": float(_round_money(cod_dec)),
        "actual_weight_kg": float(_round_weight(actual_weight)),
        "volumetric_divisor": int(VOLUMETRIC_DIVISOR_CM3_PER_KG),
        "volumetric_weight_kg": float(_round_weight(volumetric_weight)),
        "chargeable_weight_kg": float(_round_weight(chargeable_weight)),
        "billed_weight_kg": float(_round_weight(billed_weight)),
        "additional_slabs": additional_slabs,
        "base_rate_inr": float(base_rate),
        "additional_weight_charge_inr": float(additional_weight_charge),
        "freight_subtotal_inr": float(freight_subtotal),
        "fuel_surcharge_percent": float(rate["fuel_surcharge_percent"]),
        "fuel_surcharge_inr": float(fuel_surcharge),
        "oda_charge_inr": float(oda_charge),
        "cod_fee_percent": float(rate["cod_fee_percent"]),
        "cod_charge_inr": float(cod_charge),
        "subtotal_before_gst_inr": float(subtotal_before_gst),
        "gst_percent": float(rate["gst_percent"]),
        "gst_inr": float(gst_amount),
        "total_inr": float(total),
        "currency": "INR",
        "data_source": "synthetic",
    }


@tool
def calc_shipping_rate(
    weight_kg: float,
    length_cm: float,
    width_cm: float,
    height_cm: float,
    zone: str,
    is_oda: bool = False,
    cod_amount: float = 0.0,
) -> dict[str, Any]:
    """Calculate a deterministic B2B shipping rate quote in INR using local CSV rates.

    Computes volumetric weight, chargeable weight, slab charges, fuel surcharge,
    ODA surcharge, COD fee (``max(50, cod_amount * cod_fee_percent / 100)`` when
    ``cod_amount > 0``), GST on the full taxable subtotal, and final total in
    pure Python. Raises ``ValueError`` for invalid inputs or rate-card errors.
    Never estimate or calculate shipping charges in the LLM.
    """
    return calculate_shipping_rate(
        weight_kg=weight_kg,
        length_cm=length_cm,
        width_cm=width_cm,
        height_cm=height_cm,
        zone=zone,
        is_oda=is_oda,
        cod_amount=cod_amount,
    )
