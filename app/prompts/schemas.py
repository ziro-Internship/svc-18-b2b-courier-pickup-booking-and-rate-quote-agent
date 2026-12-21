"""Pydantic v2 structured extraction schemas for SVC-18 (Day 8)."""
import math
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

COD_APPROVAL_THRESHOLD_INR: float = 50000.0

_QUOTE_REQUIRED_FIELDS: tuple[str, ...] = (
    "pickup_pincode",
    "delivery_pincode",
    "actual_weight_kg",
    "length_cm",
    "width_cm",
    "height_cm",
    "cod_required",
)

_BOOKING_EXTRA_FIELDS: tuple[str, ...] = (
    "sender_name",
    "sender_phone",
    "pickup_address",
    "pickup_slot",
)


def _reject_bool_and_non_finite(value: object, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number.")
    return numeric


class ShipmentDetails(BaseModel):
    """Structured shipment fields extracted from a customer request.

    All fields are optional so incomplete multi-turn requests validate cleanly
    without fabricating missing details. Explicit ``False`` / ``0.0`` values are
    preserved and distinguished from ``None`` (missing).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sender_name: Optional[str] = Field(
        default=None,
        description="Sender or customer contact name.",
    )
    sender_phone: Optional[str] = Field(
        default=None,
        description="Sender Indian mobile number.",
    )
    pickup_address: Optional[str] = Field(
        default=None,
        description="Pickup street address.",
    )
    pickup_pincode: Optional[str] = Field(
        default=None,
        description="Six-digit pickup pincode.",
    )
    delivery_pincode: Optional[str] = Field(
        default=None,
        description="Six-digit delivery pincode.",
    )
    actual_weight_kg: Optional[float] = Field(
        default=None,
        description="Measured actual parcel weight in kilograms (must be > 0).",
    )
    length_cm: Optional[float] = Field(
        default=None,
        description="Package length in centimetres (must be > 0).",
    )
    width_cm: Optional[float] = Field(
        default=None,
        description="Package width in centimetres (must be > 0).",
    )
    height_cm: Optional[float] = Field(
        default=None,
        description="Package height in centimetres (must be > 0).",
    )
    cod_required: Optional[bool] = Field(
        default=None,
        description="Whether cash-on-delivery (COD) is required. None means not yet stated.",
    )
    cod_amount: Optional[float] = Field(
        default=None,
        description="COD collection amount in INR (must be >= 0). 0 means no COD charge.",
    )
    pickup_slot: Optional[str] = Field(
        default=None,
        description="Requested pickup slot window, e.g., '10:00-13:00'.",
    )

    @field_validator("pickup_pincode", "delivery_pincode")
    @classmethod
    def validate_pincode(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if len(value) != 6 or not value.isascii() or not value.isdigit():
            raise ValueError("Pincode must contain exactly 6 numeric digits.")
        return value

    @field_validator("actual_weight_kg", "length_cm", "width_cm", "height_cm", mode="before")
    @classmethod
    def validate_positive_measurements(cls, value: object, info) -> Optional[float]:
        numeric = _reject_bool_and_non_finite(value, info.field_name)
        if numeric is None:
            return None
        if numeric <= 0:
            raise ValueError(f"{info.field_name} must be greater than 0.")
        return numeric

    @field_validator("cod_amount", mode="before")
    @classmethod
    def validate_cod_amount(cls, value: object) -> Optional[float]:
        numeric = _reject_bool_and_non_finite(value, "cod_amount")
        if numeric is None:
            return None
        if numeric < 0:
            raise ValueError("cod_amount must be greater than or equal to 0.")
        return numeric


class ShipmentExtractionResult(BaseModel):
    """Extraction envelope combining parsed shipment details and guardrail flags."""

    model_config = ConfigDict(extra="forbid")

    shipment: ShipmentDetails
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Fields still required before quoting or booking.",
    )
    requires_operator_approval: bool = Field(
        default=False,
        description="True when COD or heavy-cargo rules require operator review.",
    )
    approval_reason: Optional[str] = Field(
        default=None,
        description="Reason(s) operator approval is required, if any.",
    )


def compute_missing_fields(
    shipment: ShipmentDetails,
    *,
    for_booking: bool = False,
) -> list[str]:
    """Identify fields that are still missing (``None`` or blank strings).

    Explicit ``cod_required=False`` and ``cod_amount=0.0`` are treated as
    provided values, never as missing.
    """
    required = list(_QUOTE_REQUIRED_FIELDS)
    if for_booking:
        required.extend(_BOOKING_EXTRA_FIELDS)

    missing: list[str] = []
    for field_name in required:
        val = getattr(shipment, field_name)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(field_name)

    if shipment.cod_required is True and shipment.cod_amount is None:
        missing.append("cod_amount")

    return missing


def evaluate_approval_requirements(
    shipment: ShipmentDetails,
    *,
    heavy_cargo_threshold_kg: Optional[float] = None,
    heavy_cargo_flagged: bool = False,
) -> tuple[bool, Optional[str]]:
    """Evaluate COD and heavy-cargo operator-approval rules.

    Equality to a threshold does not exceed it. No heavy-cargo threshold is
    invented when ``heavy_cargo_threshold_kg`` is ``None``; callers may pass
    an explicitly configured threshold or set ``heavy_cargo_flagged=True`` to
    route potential heavy cargo for operator review.
    """
    reasons: list[str] = []

    if shipment.cod_amount is not None and shipment.cod_amount > COD_APPROVAL_THRESHOLD_INR:
        reasons.append(f"COD amount exceeds INR {int(COD_APPROVAL_THRESHOLD_INR):,}.")

    if heavy_cargo_threshold_kg is not None:
        if heavy_cargo_threshold_kg <= 0 or not math.isfinite(heavy_cargo_threshold_kg):
            raise ValueError("heavy_cargo_threshold_kg must be a finite number greater than 0.")
        if (
            shipment.actual_weight_kg is not None
            and shipment.actual_weight_kg > heavy_cargo_threshold_kg
        ):
            reasons.append(
                f"Actual weight ({shipment.actual_weight_kg} kg) exceeds configured "
                f"heavy-cargo threshold ({heavy_cargo_threshold_kg} kg)."
            )
    elif heavy_cargo_flagged:
        reasons.append(
            "Heavy cargo flagged for operator review (no configured weight threshold)."
        )

    if reasons:
        return True, " ".join(reasons)
    return False, None


def build_extraction_result(
    shipment: ShipmentDetails,
    *,
    for_booking: bool = False,
    heavy_cargo_threshold_kg: Optional[float] = None,
    heavy_cargo_flagged: bool = False,
) -> ShipmentExtractionResult:
    """Build a ``ShipmentExtractionResult`` from parsed ``ShipmentDetails``."""
    missing = compute_missing_fields(shipment, for_booking=for_booking)
    requires_approval, reason = evaluate_approval_requirements(
        shipment,
        heavy_cargo_threshold_kg=heavy_cargo_threshold_kg,
        heavy_cargo_flagged=heavy_cargo_flagged,
    )
    return ShipmentExtractionResult(
        shipment=shipment,
        missing_fields=missing,
        requires_operator_approval=requires_approval,
        approval_reason=reason,
    )
