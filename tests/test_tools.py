import json

from app.tools.example_tool import lookup_record, send_message
from app.tools.courier_tools import check_pincode_serviceability, search_rate_card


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
    result = json.loads(check_pincode_serviceability.invoke({"pincode": "900001"}))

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
    invalid = json.loads(check_pincode_serviceability.invoke({"pincode": "12A"}))
    unknown = json.loads(check_pincode_serviceability.invoke({"pincode": "999999"}))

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
