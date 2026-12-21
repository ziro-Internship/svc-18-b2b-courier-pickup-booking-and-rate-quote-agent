import json

import pytest

from app.tools import TOOLS
from app.tools.courier_tools import (
    check_pincode_serviceability as legacy_check_pincode_serviceability,
    search_rate_card,
)
from app.tools.example_tool import lookup_record, send_message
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
        assert result == {
            "pincode": bad.strip(),
            "serviceable": False,
            "zone": None,
            "is_oda": False,
            "transit_days": 0,
        }

    unknown = check_pincode_serviceability.invoke({"pincode": "999999"})
    assert unknown == {
        "pincode": "999999",
        "serviceable": False,
        "zone": None,
        "is_oda": False,
        "transit_days": 0,
    }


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
    assert missing["serviceable"] is False
    assert missing["zone"] is None

    bad_headers = tmp_path / "bad_headers.csv"
    bad_headers.write_text("pin,area\n900001,A\n", encoding="utf-8")
    assert lookup_pincode_serviceability("900001", csv_path=bad_headers)["serviceable"] is False

    malformed = tmp_path / "malformed.csv"
    malformed.write_text(
        "pincode,serviceable,zone,is_oda,transit_days\n"
        "900001,maybe,A,False,2\n"
        "900002,True,B,False,notanint\n"
        "900003,True,C\n"
        "900004,True,D,False,3\n",
        encoding="utf-8",
    )
    assert lookup_pincode_serviceability("900001", csv_path=malformed)["serviceable"] is False
    assert lookup_pincode_serviceability("900002", csv_path=malformed)["serviceable"] is False
    assert lookup_pincode_serviceability("900003", csv_path=malformed)["serviceable"] is False
    assert lookup_pincode_serviceability("900004", csv_path=malformed) == {
        "pincode": "900004",
        "serviceable": True,
        "zone": "D",
        "is_oda": False,
        "transit_days": 3,
    }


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
