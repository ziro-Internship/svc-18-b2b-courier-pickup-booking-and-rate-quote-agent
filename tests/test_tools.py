from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3

from langchain_core.tools import StructuredTool
import pytest

from app.tools import TOOLS
import app.tools.booking as booking_module
from app.llm_agent import ToolExecutionContext, execute_tool_call_safely, get_tool_map
from app.tools.booking import (
    PickupSlotLookupError,
    book_pickup,
    create_pickup_booking,
    get_available_pickup_slots,
    init_db,
    resolve_db_path,
)
from app.tools.courier_tools import (
    check_pincode_serviceability as legacy_check_pincode_serviceability,
    search_rate_card,
)
from app.tools.example_tool import lookup_record, send_message
from app.tools.messaging import (
    send_bulk_whatsapp_templates,
    send_template_message,
    send_whatsapp_template,
)
from app.tools.pricing import calc_shipping_rate, calculate_shipping_rate
from app.tools.serviceability import (
    check_pincode_serviceability,
    lookup_pincode_serviceability,
)


def test_lookup_finds_by_city():
    hits = json.loads(lookup_record.invoke({"query": "Hyderabad"}))
    assert hits, "expected at least one record in Hyderabad"
    assert all(h["city"] == "Hyderabad" for h in hits)
    assert len(hits) <= 5


def test_lookup_empty_query_returns_nothing():
    assert lookup_record.invoke({"query": "  "}) == "[]"


def test_send_message_is_demo_only():
    assert "(demo)" in send_message.invoke({"to": "Ravi", "text": "hello"})


def test_check_pincode_serviceability_returns_synthetic_record():
    result = json.loads(legacy_check_pincode_serviceability.invoke({"pincode": "900001"}))

    assert result == {
        "found": True,
        "pincode": "900001",
        "city": "Hyderabad",
        "state": "Telangana",
        "zone": "A",
        "is_oda": True,
        "transit_days": 6,
        "data_source": "synthetic",
    }


def test_check_pincode_serviceability_rejects_invalid_and_unknown_pincodes():
    invalid = json.loads(legacy_check_pincode_serviceability.invoke({"pincode": "12A"}))
    unknown = json.loads(legacy_check_pincode_serviceability.invoke({"pincode": "999999"}))

    assert invalid["error"] == "invalid_pincode"
    assert unknown["error"] == "unknown_pincode"


def test_search_rate_card_returns_applicable_weight_slab():
    result = json.loads(search_rate_card.invoke({"zone": "a", "weight_kg": 1.1}))

    assert result["found"] is True
    assert result["zone"] == "A"
    assert result["applicable_slab"] == {
        "minimum_weight_kg": 0.5,
        "additional_weight_kg": 0.5,
        "additional_slabs": 2,
        "billed_weight_kg": 1.5,
        "transport_rate_inr_before_surcharges": 80.0,
    }
    assert result["rate_card"]["fuel_surcharge_percent"] == 10.0
    assert result["rate_card"]["gst_percent"] == 18.0


def test_search_rate_card_handles_missing_zone_and_invalid_weights():
    missing_zone = json.loads(search_rate_card.invoke({"zone": "Z", "weight_kg": 1.0}))
    invalid_weights = [
        json.loads(search_rate_card.invoke({"zone": "A", "weight_kg": weight}))
        for weight in (0, -1, float("nan"), float("inf"))
    ]

    assert missing_zone["error"] == "zone_not_found"
    assert all(result["error"] == "invalid_weight" for result in invalid_weights)


def test_tools_registry_has_unique_names_including_day6_tools():
    names = [t.name for t in TOOLS]
    assert len(names) == len(set(names))
    assert "check_pincode_serviceability" in names
    assert "calc_shipping_rate" in names


def test_serviceability_tool_and_helper_return_typed_record():
    direct = lookup_pincode_serviceability("900008")
    via_tool = check_pincode_serviceability.invoke({"pincode": "900008"})
    expected = {
        "pincode": "900008",
        "serviceable": True,
        "zone": "B",
        "is_oda": False,
        "transit_days": 2,
    }

    assert direct == expected
    assert via_tool == expected
    assert type(via_tool["serviceable"]) is bool
    assert type(via_tool["is_oda"]) is bool
    assert type(via_tool["transit_days"]) is int


def test_serviceability_handles_invalid_and_unknown_pincodes():
    for bad in ("12345", "1234567", "12A456", "", "      ", "١١٠٠٠١"):
        result = check_pincode_serviceability.invoke({"pincode": bad})
        assert result["status"] == "ERROR"
        assert result["error"] == "invalid_pincode"
        assert result["pincode"] == bad.strip()
        assert result["serviceable"] is False
        assert result["zone"] is None

    unknown = check_pincode_serviceability.invoke({"pincode": "999999"})
    assert unknown["status"] == "ERROR"
    assert unknown["error"] == "unknown_pincode"
    assert unknown["serviceable"] is False
    assert unknown["zone"] is None


def test_legacy_serviceability_rejects_non_ascii_digits():
    result = json.loads(
        legacy_check_pincode_serviceability.invoke({"pincode": "١١٠٠٠١"})
    )

    assert result["error"] == "invalid_pincode"


def test_serviceability_supports_explicit_serviceable_column_schema(tmp_path):
    csv_file = tmp_path / "pincodes.csv"
    csv_file.write_text(
        "pincode,serviceable,zone,is_oda,transit_days\n"
        "110001,True,A,False,2\n"
        "799001,False,E,True,0\n",
        encoding="utf-8",
    )

    assert lookup_pincode_serviceability("110001", csv_path=csv_file) == {
        "pincode": "110001",
        "serviceable": True,
        "zone": "A",
        "is_oda": False,
        "transit_days": 2,
    }
    assert lookup_pincode_serviceability("799001", csv_path=csv_file) == {
        "pincode": "799001",
        "serviceable": False,
        "zone": "E",
        "is_oda": True,
        "transit_days": 0,
    }


def test_serviceability_handles_missing_and_malformed_csv(tmp_path):
    missing = lookup_pincode_serviceability("900001", csv_path=tmp_path / "missing.csv")
    assert missing["status"] == "ERROR"
    assert missing["error"] == "serviceability_data_error"
    assert missing["serviceable"] is False
    assert missing["zone"] is None

    bad_headers = tmp_path / "bad_headers.csv"
    bad_headers.write_text("pin,area\n900001,A\n", encoding="utf-8")
    bad_header_result = lookup_pincode_serviceability("900001", csv_path=bad_headers)
    assert bad_header_result["status"] == "ERROR"
    assert bad_header_result["error"] == "serviceability_data_error"

    malformed = tmp_path / "malformed.csv"
    malformed.write_text(
        "pincode,serviceable,zone,is_oda,transit_days\n"
        "900001,maybe,A,False,2\n"
        "900002,True,B,False,notanint\n"
        "900003,True,C\n"
        "900004,True,D,False,3\n",
        encoding="utf-8",
    )
    assert lookup_pincode_serviceability("900001", csv_path=malformed)["error"] == "serviceability_data_error"
    assert lookup_pincode_serviceability("900002", csv_path=malformed)["error"] == "serviceability_data_error"
    assert lookup_pincode_serviceability("900003", csv_path=malformed)["error"] == "serviceability_data_error"
    assert lookup_pincode_serviceability("900004", csv_path=malformed) == {
        "pincode": "900004",
        "serviceable": True,
        "zone": "D",
        "is_oda": False,
        "transit_days": 3,
    }


def test_calc_shipping_rate_missing_arguments_return_safe_structured_error():
    result = execute_tool_call_safely(
        {"name": "calc_shipping_rate", "args": {"weight_kg": 2.0}},
        get_tool_map(TOOLS),
        ToolExecutionContext(),
    )

    assert result["status"] == "ERROR"
    assert result["error"] == "invalid_arguments"


def test_calc_shipping_rate_reports_malformed_rate_card(tmp_path):
    malformed = tmp_path / "malformed_rate_card.csv"
    malformed.write_text(
        "zone,min_weight_kg,base_rate_inr,additional_weight_kg,additional_rate_inr,"
        "fuel_surcharge_percent,cod_fee_percent,gst_percent\n"
        "A,0.5,not-a-rate,0.5,20,10,2,18\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid numeric values"):
        calculate_shipping_rate(
            1.0,
            10.0,
            10.0,
            10.0,
            "A",
            rate_card_path=malformed,
        )


def test_calc_shipping_rate_uses_actual_weight_when_heavier():
    # Zone A: min 0.5 kg, base 40, +0.5 kg slab = 20, fuel 10%, COD 2%, GST 18%
    # 2.0 kg -> 3 additional slabs -> freight 100.00 -> fuel 10.00 -> subtotal 110.00 -> GST 19.80 -> total 129.80
    result = calc_shipping_rate.invoke({
        "weight_kg": 2.0,
        "length_cm": 20.0,
        "width_cm": 20.0,
        "height_cm": 20.0,
        "zone": "a",
        "is_oda": False,
        "cod_amount": 0.0,
    })

    assert result["zone"] == "A"
    assert result["actual_weight_kg"] == 2.0
    assert result["volumetric_weight_kg"] == 1.6
    assert result["chargeable_weight_kg"] == 2.0
    assert result["billed_weight_kg"] == 2.0
    assert result["additional_slabs"] == 3
    assert result["freight_subtotal_inr"] == 100.0
    assert result["fuel_surcharge_inr"] == 10.0
    assert result["oda_charge_inr"] == 0.0
    assert result["cod_charge_inr"] == 0.0
    assert result["subtotal_before_gst_inr"] == 110.0
    assert result["gst_inr"] == 19.8
    assert result["total_inr"] == 129.8


def test_calc_shipping_rate_uses_volumetric_weight_with_oda_and_cod():
    # Dimensions 50x40x30 = 60,000 cm^3 / 5000 = 12.0 kg (exceeds actual 2.0 kg)
    # Zone E: min 0.5, base 85, +0.5 slab = 35, fuel 15%, COD 2%, GST 18%
    # 12.0 kg -> 23 slabs -> 85 + 23*35 = 890.00
    # fuel = 890 * 15% = 133.50
    # oda = 150.00 (default mock flat ODA surcharge)
    # cod = 5000 * 2% = 100.00
    # subtotal = 890 + 133.50 + 150 + 100 = 1273.50
    # gst = 1273.50 * 18% = 229.23
    # total = 1502.73
    direct = calculate_shipping_rate(
        weight_kg=2.0,
        length_cm=50.0,
        width_cm=40.0,
        height_cm=30.0,
        zone="E",
        is_oda=True,
        cod_amount=5000.0,
    )
    via_tool = calc_shipping_rate.invoke({
        "weight_kg": 2.0,
        "length_cm": 50.0,
        "width_cm": 40.0,
        "height_cm": 30.0,
        "zone": "E",
        "is_oda": True,
        "cod_amount": 5000.0,
    })

    assert direct == via_tool
    assert direct["volumetric_weight_kg"] == 12.0
    assert direct["chargeable_weight_kg"] == 12.0
    assert direct["additional_slabs"] == 23
    assert direct["freight_subtotal_inr"] == 890.0
    assert direct["fuel_surcharge_inr"] == 133.5
    assert direct["oda_charge_inr"] == 150.0
    assert direct["cod_charge_inr"] == 100.0
    assert direct["subtotal_before_gst_inr"] == 1273.5
    assert direct["gst_inr"] == 229.23
    assert direct["total_inr"] == 1502.73


def test_calc_shipping_rate_handles_cod_minimum_and_percent_fees():
    # COD = 0 -> no fee
    no_cod = calculate_shipping_rate(2.0, 20.0, 15.0, 10.0, "A", cod_amount=0.0)
    assert no_cod["cod_charge_inr"] == 0.0

    # COD = 1000 -> 2% is 20.00 -> minimum ₹50 applies
    below_threshold = calculate_shipping_rate(2.0, 20.0, 15.0, 10.0, "A", cod_amount=1000.0)
    assert below_threshold["cod_charge_inr"] == 50.0
    # freight 100.00 + fuel 10.00 + oda 0.00 + cod 50.00 = 160.00; GST 18% = 28.80; total = 188.80
    assert below_threshold["subtotal_before_gst_inr"] == 160.0
    assert below_threshold["gst_inr"] == 28.8
    assert below_threshold["total_inr"] == 188.8

    # COD = 2500 -> 2% is exactly 50.00 -> boundary equals ₹50
    at_threshold = calculate_shipping_rate(2.0, 20.0, 15.0, 10.0, "A", cod_amount=2500.0)
    assert at_threshold["cod_charge_inr"] == 50.0

    # COD = 5000 -> 2% is 100.00 -> exceeds ₹50 so 2% applies
    above_threshold = calculate_shipping_rate(2.0, 20.0, 15.0, 10.0, "A", cod_amount=5000.0)
    assert above_threshold["cod_charge_inr"] == 100.0
    # freight 100.00 + fuel 10.00 + oda 0.00 + cod 100.00 = 210.00; GST 18% = 37.80; total = 247.80
    assert above_threshold["subtotal_before_gst_inr"] == 210.0
    assert above_threshold["gst_inr"] == 37.8
    assert above_threshold["total_inr"] == 247.8


def test_calc_shipping_rate_handles_minimum_and_rounding_boundaries():
    below_min = calculate_shipping_rate(0.2, 10, 10, 10, "A")
    assert below_min["volumetric_weight_kg"] == 0.2
    assert below_min["chargeable_weight_kg"] == 0.2
    assert below_min["additional_slabs"] == 0
    assert below_min["billed_weight_kg"] == 0.5
    assert below_min["freight_subtotal_inr"] == 40.0

    exact_min = calculate_shipping_rate(0.5, 10, 10, 10, "A")
    assert exact_min["additional_slabs"] == 0
    assert exact_min["billed_weight_kg"] == 0.5

    just_above_min = calculate_shipping_rate(0.501, 10, 10, 10, "A")
    assert just_above_min["additional_slabs"] == 1
    assert just_above_min["billed_weight_kg"] == 1.0
    assert just_above_min["freight_subtotal_inr"] == 60.0

    exact_one_kg = calculate_shipping_rate(1.0, 10, 10, 10, "A")
    assert exact_one_kg["additional_slabs"] == 1
    assert exact_one_kg["billed_weight_kg"] == 1.0

    just_above_one_kg = calculate_shipping_rate(1.001, 10, 10, 10, "A")
    assert just_above_one_kg["additional_slabs"] == 2
    assert just_above_one_kg["billed_weight_kg"] == 1.5
    assert just_above_one_kg["freight_subtotal_inr"] == 80.0

    # Volumetric weight 25x20x10 / 5000 = 1.0 kg > actual 0.8 kg
    vol_wins = calculate_shipping_rate(0.8, 25, 20, 10, "A")
    assert vol_wins["volumetric_weight_kg"] == 1.0
    assert vol_wins["chargeable_weight_kg"] == 1.0
    assert vol_wins["additional_slabs"] == 1
    assert vol_wins["billed_weight_kg"] == 1.0


def test_calc_shipping_rate_raises_value_error_for_invalid_inputs_and_missing_rate_card(tmp_path):
    invalid_cases = [
        (0, 10, 10, 10, "A", False, 0.0),
        (-1, 10, 10, 10, "A", False, 0.0),
        (float("nan"), 10, 10, 10, "A", False, 0.0),
        (float("inf"), 10, 10, 10, "A", False, 0.0),
        (True, 10, 10, 10, "A", False, 0.0),
        (1, 0, 10, 10, "A", False, 0.0),
        (1, 10, -5, 10, "A", False, 0.0),
        (1, 10, 10, float("nan"), "A", False, 0.0),
        (1, 10, 10, 10, "A", "yes", 0.0),
        (1, 10, 10, 10, "A", False, -10.0),
        (1, 10, 10, 10, "A", False, float("inf")),
        (1, 10, 10, 10, "", False, 0.0),
        (1, 10, 10, 10, "Z", False, 0.0),
    ]
    for args in invalid_cases:
        with pytest.raises(ValueError):
            calculate_shipping_rate(*args)

    with pytest.raises(ValueError, match="could not be read"):
        calculate_shipping_rate(1, 10, 10, 10, "A", rate_card_path=tmp_path / "missing.csv")


def test_calc_shipping_rate_supports_optional_oda_column(tmp_path):
    custom_card = tmp_path / "rate_card.csv"
    custom_card.write_text(
        "zone,min_weight_kg,base_rate_inr,additional_weight_kg,additional_rate_inr,"
        "fuel_surcharge_percent,cod_fee_percent,gst_percent,oda_charge_inr\n"
        "A,0.5,40,0.5,20,10,2,18,225\n",
        encoding="utf-8",
    )
    result = calculate_shipping_rate(0.5, 10, 10, 10, "A", is_oda=True, rate_card_path=custom_card)
    assert result["oda_charge_inr"] == 225.0
    # 40 + 4 + 225 = 269.00; GST 18% = 48.42; total = 317.42
    assert result["subtotal_before_gst_inr"] == 269.0
    assert result["gst_inr"] == 48.42
    assert result["total_inr"] == 317.42


# ---------------------------------------------------------------------------
# Day 7: Tool registration & StructuredTool checks
# ---------------------------------------------------------------------------


def test_day7_tools_registered_without_duplicates():
    names = [t.name for t in TOOLS]
    assert len(names) == len(set(names))
    assert "book_pickup" in names
    assert "send_whatsapp_template" in names
    assert isinstance(book_pickup, StructuredTool)
    assert isinstance(send_whatsapp_template, StructuredTool)


# ---------------------------------------------------------------------------
# Day 7: SQLite pickup booking tests
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db(tmp_path):
    db_file = tmp_path / "test_courier.db"
    init_db(db_file)
    return db_file


def _booking_kwargs(**overrides):
    data = {
        "sender_name": "Nithin Rao",
        "sender_phone": "9876543210",
        "pickup_address": "12 Industrial Estate, Madhapur, Hyderabad",
        "pickup_pincode": "500081",
        "slot_time": "10:00-13:00",
        "chargeable_weight": 2.5,
        "cod_amount": 1500.0,
    }
    data.update(overrides)
    return data


def _slot_state(db_path, slot_time):
    with sqlite3.connect(str(db_path)) as conn:
        return conn.execute(
            "SELECT capacity, booked_count, is_active FROM pickup_slots WHERE slot_time = ?",
            (slot_time,),
        ).fetchone()


def test_init_db_is_non_destructive_and_seeds_once(temp_db):
    first = create_pickup_booking(**_booking_kwargs(), db_path=temp_db)
    assert first["status"] == "CONFIRMED"

    init_db(temp_db)
    with sqlite3.connect(str(temp_db)) as conn:
        slot_count = conn.execute("SELECT COUNT(*) FROM pickup_slots").fetchone()[0]
        booking_count = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    assert slot_count == 2
    assert booking_count == 1
    assert _slot_state(temp_db, "10:00-13:00")[1] == 1


def test_booking_db_path_uses_env_var_and_creates_parent_dirs(tmp_path, monkeypatch):
    env_db = tmp_path / "storage" / "nested" / "courier.db"
    monkeypatch.setenv("COURIER_DB_PATH", str(env_db))

    assert resolve_db_path() == env_db
    result = create_pickup_booking(**_booking_kwargs())
    assert result["status"] == "CONFIRMED"
    assert env_db.exists()

    with sqlite3.connect(str(env_db)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    assert count == 1


def test_booking_db_path_defaults_when_env_var_unset_or_blank(tmp_path, monkeypatch):
    default_db = tmp_path / "default_courier.db"
    monkeypatch.setattr(booking_module, "DB_PATH", default_db)

    monkeypatch.delenv("COURIER_DB_PATH", raising=False)
    assert resolve_db_path() == default_db

    monkeypatch.setenv("COURIER_DB_PATH", "   ")
    assert resolve_db_path() == default_db

    explicit_db = tmp_path / "explicit.db"
    monkeypatch.setenv("COURIER_DB_PATH", str(tmp_path / "ignored.db"))
    assert resolve_db_path(explicit_db) == explicit_db


def test_book_pickup_creates_record_awb_and_increments_slot(temp_db):
    result = create_pickup_booking(**_booking_kwargs(), db_path=temp_db)

    assert result["status"] == "CONFIRMED"
    assert isinstance(result["booking_id"], int)
    assert result["awb"].startswith("AWB-IND-")
    assert len(result["awb"]) > len("AWB-IND-")
    assert result["slot"] == "10:00-13:00"

    with sqlite3.connect(str(temp_db)) as conn:
        row = conn.execute(
            "SELECT sender_name, sender_phone, pickup_pincode, slot_time, chargeable_weight, "
            "cod_amount, awb, status FROM bookings WHERE id = ?",
            (result["booking_id"],),
        ).fetchone()
    assert row == (
        "Nithin Rao",
        "+919876543210",
        "500081",
        "10:00-13:00",
        2.5,
        1500.0,
        result["awb"],
        "CONFIRMED",
    )
    assert _slot_state(temp_db, "10:00-13:00") == (10, 1, 1)


def test_book_pickup_works_via_langchain_invoke(temp_db, monkeypatch):
    monkeypatch.setattr(booking_module, "DB_PATH", temp_db)
    result = book_pickup.invoke(_booking_kwargs(sender_phone="+91 98765-43210"))
    assert result["status"] == "CONFIRMED"
    assert result["awb"].startswith("AWB-IND-")
    assert result["slot"] == "10:00-13:00"


def test_book_pickup_rejects_fully_booked_inactive_and_unknown_slots(temp_db):
    with sqlite3.connect(str(temp_db)) as conn:
        with conn:
            conn.execute(
                "UPDATE pickup_slots SET booked_count = capacity WHERE slot_time = ?",
                ("10:00-13:00",),
            )
            conn.execute(
                "UPDATE pickup_slots SET is_active = 0 WHERE slot_time = ?",
                ("14:00-18:00",),
            )

    full = create_pickup_booking(**_booking_kwargs(slot_time="10:00-13:00"), db_path=temp_db)
    inactive = create_pickup_booking(**_booking_kwargs(slot_time="14:00-18:00"), db_path=temp_db)
    unknown = create_pickup_booking(**_booking_kwargs(slot_time="19:00-21:00"), db_path=temp_db)

    assert full == {
        "status": "UNAVAILABLE",
        "message": "The requested pickup slot is fully booked.",
    }
    assert inactive["status"] == "UNAVAILABLE"
    assert unknown["status"] == "UNAVAILABLE"


def test_book_pickup_rejects_invalid_inputs(temp_db):
    invalid_overrides = [
        {"pickup_pincode": "50008"},
        {"pickup_pincode": "50008A"},
        {"sender_phone": "12345"},
        {"sender_phone": "1234567890"},
        {"chargeable_weight": -2.0},
        {"chargeable_weight": 0.0},
        {"cod_amount": -100.0},
        {"sender_name": "  "},
        {"pickup_address": ""},
    ]
    for override in invalid_overrides:
        res = create_pickup_booking(**_booking_kwargs(**override), db_path=temp_db)
        assert res["status"] == "INVALID_INPUT", override

    with sqlite3.connect(str(temp_db)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    assert count == 0
    assert _slot_state(temp_db, "10:00-13:00")[1] == 0


def test_book_pickup_prevents_duplicate_awb_and_rolls_back_capacity(temp_db):
    fixed_awb = lambda: "AWB-IND-DUPLICATE1"
    first = create_pickup_booking(**_booking_kwargs(), db_path=temp_db, awb_generator=fixed_awb)
    second = create_pickup_booking(**_booking_kwargs(), db_path=temp_db, awb_generator=fixed_awb)

    assert first["status"] == "CONFIRMED"
    assert second["status"] == "ERROR"
    assert _slot_state(temp_db, "10:00-13:00")[1] == 1
    with sqlite3.connect(str(temp_db)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    assert count == 1


def test_database_failures_are_safe_for_booking_and_slot_lookup(tmp_path, caplog):
    invalid_db_path = tmp_path / "not-a-database-file"
    invalid_db_path.mkdir()

    with caplog.at_level("ERROR", logger="app.tools.booking"):
        booking = create_pickup_booking(**_booking_kwargs(), db_path=invalid_db_path)
        with pytest.raises(PickupSlotLookupError, match="availability could not be checked"):
            get_available_pickup_slots(invalid_db_path)

    assert booking["status"] == "ERROR"
    assert "not-a-database-file" not in booking["message"]
    assert "Pickup slot availability lookup failed" in caplog.text


def test_book_pickup_concurrent_requests_never_exceed_capacity(tmp_path):
    db_file = tmp_path / "concurrent.db"
    init_db(db_file, seed_default_slots=False)
    with sqlite3.connect(str(db_file)) as conn:
        with conn:
            conn.execute(
                "INSERT INTO pickup_slots (slot_time, capacity, booked_count, is_active) "
                "VALUES (?, ?, ?, ?)",
                ("10:00-13:00", 2, 0, 1),
            )

    def worker(idx: int):
        return create_pickup_booking(
            **_booking_kwargs(sender_name=f"Merchant {idx}"),
            db_path=db_file,
        )

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(worker, range(10)))

    confirmed = [r for r in results if r["status"] == "CONFIRMED"]
    unavailable = [r for r in results if r["status"] == "UNAVAILABLE"]

    assert len(confirmed) == 2
    assert len(unavailable) == 8
    assert len({r["awb"] for r in confirmed}) == 2
    assert _slot_state(db_file, "10:00-13:00") == (2, 2, 1)
    with sqlite3.connect(str(db_file)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    assert count == 2


# ---------------------------------------------------------------------------
# Day 7: WhatsApp template messaging tests
# ---------------------------------------------------------------------------


def test_whatsapp_booking_confirmation_mock_invoke():
    result = send_whatsapp_template.invoke({
        "recipient_phone": "9876543210",
        "template_name": "booking_confirmation",
        "parameters": {
            "customer_name": "Asha",
            "booking_id": 12,
            "awb": "AWB-IND-10492",
            "slot": "10:00-13:00",
        },
    })

    assert result["status"] == "SUCCESS"
    assert result["message_id"].startswith("MSG-")
    assert result["recipient"] == "+919876543210"
    assert result["template_name"] == "booking_confirmation"
    assert result["provider"] == "mock"
    assert "Asha" in result["message"]
    assert "AWB-IND-10492" in result["message"]
    assert "10:00-13:00" in result["message"]


def test_whatsapp_rate_quote_and_tracking_update_templates():
    quote = send_whatsapp_template.invoke({
        "recipient_phone": "+91 9876543210",
        "template_name": "rate_quote",
        "parameters": {
            "customer_name": "Ravi",
            "total_rate": "129.80",
            "chargeable_weight": "2.0",
        },
    })
    tracking = send_whatsapp_template.invoke({
        "recipient_phone": "919876543210",
        "template_name": "tracking_update",
        "parameters": {
            "customer_name": "Ravi",
            "awb": "AWB-IND-10492",
            "shipment_status": "Picked Up",
        },
    })

    assert quote["status"] == "SUCCESS"
    assert quote["provider"] == "mock"
    assert "INR 129.80" in quote["message"]
    assert "2.0 kg" in quote["message"]

    assert tracking["status"] == "SUCCESS"
    assert tracking["provider"] == "mock"
    assert "Picked Up" in tracking["message"]


def test_whatsapp_rejects_invalid_phone_template_and_missing_params():
    bad_phone = send_template_message(
        "12345",
        "booking_confirmation",
        {"customer_name": "Asha", "booking_id": 1, "awb": "AWB-IND-1", "slot": "10:00-13:00"},
    )
    bad_template = send_template_message(
        "9876543210",
        "free_text_blast",
        {"body": "Hello spam"},
    )
    missing_params = send_template_message(
        "9876543210",
        "booking_confirmation",
        {"customer_name": "Asha"},
    )

    assert bad_phone["status"] == "INVALID_INPUT"
    assert bad_template["status"] == "INVALID_INPUT"
    assert missing_params["status"] == "INVALID_INPUT"
    assert "booking_id" in missing_params["message"]


def test_whatsapp_ignores_extra_arbitrary_body_parameters():
    result = send_template_message(
        "9876543210",
        "tracking_update",
        {
            "customer_name": "Meera",
            "awb": "AWB-IND-55555",
            "shipment_status": "In Transit",
            "message": "CLICK THIS SCAM LINK",
            "body": "OVERRIDE TEMPLATE",
        },
    )
    assert result["status"] == "SUCCESS"
    assert "CLICK THIS SCAM LINK" not in result["message"]
    assert "OVERRIDE TEMPLATE" not in result["message"]
    assert result["message"] == (
        "Hello Meera, your shipment AWB-IND-55555 has a new status: In Transit."
    )


def test_whatsapp_mock_works_without_credentials_and_handles_provider_failure(monkeypatch):
    monkeypatch.delenv("WHATSAPP_TOKEN", raising=False)
    monkeypatch.delenv("PHONE_NUMBER_ID", raising=False)

    ok = send_template_message(
        "9876543210",
        "rate_quote",
        {"customer_name": "Kiran", "total_rate": "200.00", "chargeable_weight": "3.0"},
    )
    assert ok["status"] == "SUCCESS"
    assert ok["provider"] == "mock"
    assert ok["message_id"].startswith("MSG-")

    monkeypatch.setenv("WHATSAPP_TOKEN", "super-secret-token")

    def failing_sender(recipient, template_name, message):
        raise RuntimeError("Upstream error for super-secret-token")

    failed = send_template_message(
        "9876543210",
        "rate_quote",
        {"customer_name": "Kiran", "total_rate": "200.00", "chargeable_weight": "3.0"},
        sender=failing_sender,
    )
    assert failed["status"] == "ERROR"
    assert "super-secret-token" not in failed["message"]
    assert "[REDACTED]" in failed["message"]


def test_whatsapp_bulk_requires_explicit_operator_approval():
    denied = send_bulk_whatsapp_templates(
        ["9876543210", "9123456789"],
        "rate_quote",
        {"customer_name": "Partner", "total_rate": "150.00", "chargeable_weight": "1.5"},
    )
    assert denied["status"] == "APPROVAL_REQUIRED"

    approved = send_bulk_whatsapp_templates(
        ["9876543210", "9123456789"],
        "rate_quote",
        {"customer_name": "Partner", "total_rate": "150.00", "chargeable_weight": "1.5"},
        operator_approved=True,
    )
    assert approved["status"] == "COMPLETED"
    assert approved["total"] == 2
    assert all(item["status"] == "SUCCESS" for item in approved["results"])
