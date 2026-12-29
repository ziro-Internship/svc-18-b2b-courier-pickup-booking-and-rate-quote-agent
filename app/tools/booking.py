"""SQLite-backed pickup booking action tool for SVC-18.

Reserves an available pickup slot and inserts a booking record atomically
inside a single SQLite ``BEGIN IMMEDIATE`` transaction to prevent concurrent
overbooking.
"""
from collections.abc import Callable
from datetime import datetime, timezone
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any
import uuid

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "courier.db"
DB_PATH_ENV_VAR = "COURIER_DB_PATH"

DEFAULT_PICKUP_SLOTS: tuple[tuple[str, int, int, int], ...] = (
    ("10:00-13:00", 10, 0, 1),
    ("14:00-18:00", 10, 0, 1),
)

_PHONE_CLEAN_RE = re.compile(r"[\s\-()]")
_INDIAN_MOBILE_RE = re.compile(r"^(?:\+91|91)?([6-9]\d{9})$")


class PickupSlotLookupError(RuntimeError):
    """Raised when pickup slot availability cannot be checked safely."""


def _generate_awb() -> str:
    """Generate a collision-resistant placeholder AWB with the AWB-IND prefix."""
    return f"AWB-IND-{uuid.uuid4().hex[:10].upper()}"


def _normalize_phone(phone: Any) -> str:
    if not isinstance(phone, str):
        raise ValueError("sender_phone must be a string.")
    cleaned = _PHONE_CLEAN_RE.sub("", phone.strip())
    match = _INDIAN_MOBILE_RE.fullmatch(cleaned)
    if not match:
        raise ValueError("sender_phone must be a valid 10-digit Indian mobile number.")
    return f"+91{match.group(1)}"


def _validate_pincode(pincode: Any) -> str:
    if not isinstance(pincode, str):
        raise ValueError("pickup_pincode must be a 6-digit string.")
    normalized = pincode.strip()
    if len(normalized) != 6 or not normalized.isascii() or not normalized.isdigit():
        raise ValueError("pickup_pincode must contain exactly 6 numeric digits.")
    return normalized


def _validate_required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_number(value: Any, field_name: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number.")
    if allow_zero and numeric < 0:
        raise ValueError(f"{field_name} must be greater than or equal to 0.")
    if not allow_zero and numeric <= 0:
        raise ValueError(f"{field_name} must be greater than 0.")
    return numeric


def _rollback_booking_transaction(
    connection: sqlite3.Connection | None,
    in_transaction: bool,
) -> None:
    if connection is None or not in_transaction:
        return
    try:
        connection.execute("ROLLBACK")
    except sqlite3.Error:
        logger.exception("Could not roll back pickup booking transaction.")


def resolve_db_path(db_path: Path | None = None) -> Path:
    """Resolve the SQLite booking database path.

    Uses the explicit ``db_path`` when provided, otherwise the
    ``COURIER_DB_PATH`` environment variable if set and non-blank, and falls
    back to the default ``DB_PATH`` (``data/courier.db``).
    """
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv(DB_PATH_ENV_VAR, "").strip()
    if env_path:
        return Path(env_path)
    return DB_PATH


def init_db(db_path: Path | None = None, *, seed_default_slots: bool = True) -> Path:
    """Safely initialize SQLite tables without deleting or overwriting existing data.

    Seeds synthetic pickup slots only when ``pickup_slots`` is empty and
    ``seed_default_slots`` is True.

    Args:
        db_path: Optional database path override; defaults to ``COURIER_DB_PATH``
            when set, otherwise ``data/courier.db``.
        seed_default_slots: Whether to insert default synthetic slots when empty.

    Returns:
        Resolved path to the initialized SQLite database.
    """
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path), timeout=30.0)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pickup_slots (
                    id INTEGER PRIMARY KEY,
                    slot_time TEXT UNIQUE NOT NULL,
                    capacity INTEGER NOT NULL CHECK (capacity >= 0),
                    booked_count INTEGER NOT NULL DEFAULT 0
                        CHECK (booked_count >= 0 AND booked_count <= capacity),
                    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bookings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sender_name TEXT NOT NULL,
                    sender_phone TEXT NOT NULL,
                    pickup_address TEXT NOT NULL,
                    pickup_pincode TEXT NOT NULL,
                    slot_time TEXT NOT NULL,
                    chargeable_weight REAL NOT NULL CHECK (chargeable_weight > 0),
                    cod_amount REAL NOT NULL DEFAULT 0 CHECK (cod_amount >= 0),
                    awb TEXT UNIQUE NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            if seed_default_slots:
                count = conn.execute("SELECT COUNT(*) FROM pickup_slots").fetchone()[0]
                if count == 0:
                    conn.executemany(
                        """
                        INSERT INTO pickup_slots (slot_time, capacity, booked_count, is_active)
                        VALUES (?, ?, ?, ?)
                        """,
                        DEFAULT_PICKUP_SLOTS,
                    )
    finally:
        conn.close()

    return path


def get_available_pickup_slots(db_path: Path | None = None) -> list[str]:
    """Return configured pickup slots that are active and have remaining capacity.

    This is an availability snapshot only; ``create_pickup_booking`` still
    reserves capacity atomically when a booking is attempted.
    """
    conn = None
    try:
        path = init_db(db_path)
        conn = sqlite3.connect(str(path), timeout=30.0)
        rows = conn.execute(
            """
            SELECT slot_time
            FROM pickup_slots
            WHERE is_active = 1 AND booked_count < capacity
            ORDER BY id
            """
        ).fetchall()
        return [row[0] for row in rows]
    except (OSError, sqlite3.Error):
        logger.exception("Pickup slot availability lookup failed.")
        raise PickupSlotLookupError(
            "Pickup slot availability could not be checked."
        ) from None
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                logger.exception("Could not close pickup slot database connection.")
                raise PickupSlotLookupError(
                    "Pickup slot availability could not be checked."
                ) from None


def create_pickup_booking(
    sender_name: str,
    sender_phone: str,
    pickup_address: str,
    pickup_pincode: str,
    slot_time: str,
    chargeable_weight: float,
    cod_amount: float = 0.0,
    *,
    db_path: Path | None = None,
    awb_generator: Callable[[], str] | None = None,
) -> dict[str, Any]:
    """Validate inputs, reserve a pickup slot, and create a booking atomically.

    Booking insertion and slot capacity increment occur inside one
    ``BEGIN IMMEDIATE`` SQLite transaction. If any step fails, the transaction
    is rolled back and no partial update persists.

    Args:
        sender_name: Contact name for the pickup.
        sender_phone: 10-digit Indian mobile number (optional ``+91``/``91`` prefix).
        pickup_address: Pickup street address.
        pickup_pincode: Exactly 6 numeric digits.
        slot_time: Requested pickup slot window (e.g., ``"10:00-13:00"``).
        chargeable_weight: Chargeable parcel weight in kg (must be > 0).
        cod_amount: Cash-on-delivery amount in INR (must be >= 0).
        db_path: Optional SQLite path override for testing.
        awb_generator: Optional AWB generator callable for testing uniqueness.

    Returns:
        Structured dict with ``status`` set to ``"CONFIRMED"``,
        ``"UNAVAILABLE"``, ``"INVALID_INPUT"``, or ``"ERROR"``.
    """
    try:
        clean_name = _validate_required_text(sender_name, "sender_name")
        clean_phone = _normalize_phone(sender_phone)
        clean_address = _validate_required_text(pickup_address, "pickup_address")
        clean_pincode = _validate_pincode(pickup_pincode)
        clean_slot = _validate_required_text(slot_time, "slot_time")
        clean_weight = _validate_number(chargeable_weight, "chargeable_weight", allow_zero=False)
        clean_cod = _validate_number(cod_amount, "cod_amount", allow_zero=True)
    except ValueError as exc:
        return {"status": "INVALID_INPUT", "message": str(exc)}

    generate_awb = awb_generator or _generate_awb

    conn = None
    in_tx = False
    try:
        path = init_db(db_path)
        conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("BEGIN IMMEDIATE")
        in_tx = True

        slot_row = conn.execute(
            """
            SELECT id, capacity, booked_count, is_active
            FROM pickup_slots
            WHERE slot_time = ?
            """,
            (clean_slot,),
        ).fetchone()

        if slot_row is None:
            conn.execute("ROLLBACK")
            in_tx = False
            return {
                "status": "UNAVAILABLE",
                "message": f"Pickup slot '{clean_slot}' was not found.",
            }

        slot_id, capacity, booked_count, is_active = slot_row
        if is_active != 1:
            conn.execute("ROLLBACK")
            in_tx = False
            return {
                "status": "UNAVAILABLE",
                "message": f"Pickup slot '{clean_slot}' is currently inactive.",
            }

        if booked_count >= capacity:
            conn.execute("ROLLBACK")
            in_tx = False
            return {
                "status": "UNAVAILABLE",
                "message": "The requested pickup slot is fully booked.",
            }

        update_cursor = conn.execute(
            """
            UPDATE pickup_slots
            SET booked_count = booked_count + 1
            WHERE id = ? AND is_active = 1 AND booked_count < capacity
            """,
            (slot_id,),
        )
        if update_cursor.rowcount != 1:
            conn.execute("ROLLBACK")
            in_tx = False
            return {
                "status": "UNAVAILABLE",
                "message": "The requested pickup slot is fully booked.",
            }

        awb = generate_awb()
        created_at = datetime.now(timezone.utc).isoformat()
        insert_cursor = conn.execute(
            """
            INSERT INTO bookings (
                sender_name,
                sender_phone,
                pickup_address,
                pickup_pincode,
                slot_time,
                chargeable_weight,
                cod_amount,
                awb,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_name,
                clean_phone,
                clean_address,
                clean_pincode,
                clean_slot,
                clean_weight,
                clean_cod,
                awb,
                "CONFIRMED",
                created_at,
            ),
        )
        booking_id = int(insert_cursor.lastrowid)

        conn.execute("COMMIT")
        in_tx = False

        return {
            "status": "CONFIRMED",
            "booking_id": booking_id,
            "awb": awb,
            "slot": clean_slot,
        }
    except sqlite3.IntegrityError:
        logger.exception("Pickup booking failed due to a database constraint.")
        _rollback_booking_transaction(conn, in_tx)
        return {
            "status": "ERROR",
            "message": "Could not create booking due to a duplicate AWB or database constraint.",
        }
    except sqlite3.Error:
        logger.exception("Pickup booking database operation failed.")
        _rollback_booking_transaction(conn, in_tx)
        return {
            "status": "ERROR",
            "message": "A database error occurred while creating the pickup booking.",
        }
    except Exception:
        logger.exception("Unexpected pickup booking failure.")
        _rollback_booking_transaction(conn, in_tx)
        return {
            "status": "ERROR",
            "message": "Could not create the pickup booking due to an unexpected error.",
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                logger.exception("Could not close pickup booking database connection.")


@tool
def book_pickup(
    sender_name: str,
    sender_phone: str,
    pickup_address: str,
    pickup_pincode: str,
    slot_time: str,
    chargeable_weight: float,
    cod_amount: float = 0.0,
) -> dict[str, Any]:
    """Reserve an available courier pickup slot and store a booking in SQLite.

    Uses an atomic database transaction to prevent overbooking and generates a
    unique placeholder AWB (``AWB-IND-...``) only after commit succeeds.
    """
    return create_pickup_booking(
        sender_name=sender_name,
        sender_phone=sender_phone,
        pickup_address=pickup_address,
        pickup_pincode=pickup_pincode,
        slot_time=slot_time,
        chargeable_weight=chargeable_weight,
        cod_amount=cod_amount,
    )
