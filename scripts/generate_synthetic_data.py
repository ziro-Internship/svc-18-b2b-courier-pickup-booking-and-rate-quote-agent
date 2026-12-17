"""Generate reproducible fictional courier data for the SVC-18 demo.

Run from any directory with: python scripts/generate_synthetic_data.py
Faker is used only for fictional contact and business names in the scenario file.
"""

import argparse
import csv
import json
import random
import re
import sys
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PINCODE_COLUMNS = ["pincode", "city", "state", "zone", "is_oda", "transit_days"]
RATE_COLUMNS = ["zone", "min_weight_kg", "base_rate_inr", "additional_weight_kg",
                "additional_rate_inr", "fuel_surcharge_percent", "cod_fee_percent", "gst_percent"]
SLOT_COLUMNS = ["slot_id", "pickup_date", "time_window", "capacity", "booked_count", "status"]

# Scenario prompts were drafted for this project with ChatGPT, then reviewed and
# stored as local seed templates. No LLM API is called by this script.
SCENARIO_SEEDS = [
    {"scenario_id": "SCN-001", "city": "Hyderabad", "state": "Telangana", "pincode": "900001", "parcel_description": "printed product catalogues", "weight_kg": 2.4, "cod": False, "cod_amount_inr": 0, "pickup_requirement": "weekday morning pickup; keep cartons upright", "requested_pickup_day_offset": 1},
    {"scenario_id": "SCN-002", "city": "Pune", "state": "Maharashtra", "pincode": "900009", "parcel_description": "non-fragile cotton apparel samples", "weight_kg": 1.2, "cod": True, "cod_amount_inr": 1850, "pickup_requirement": "afternoon pickup; call the fictional office contact on arrival", "requested_pickup_day_offset": 2},
    {"scenario_id": "SCN-003", "city": "Chennai", "state": "Tamil Nadu", "pincode": "900007", "parcel_description": "sealed replacement filter units", "weight_kg": 4.0, "cod": False, "cod_amount_inr": 0, "pickup_requirement": "morning pickup; handle as ordinary non-hazardous goods", "requested_pickup_day_offset": 1},
    {"scenario_id": "SCN-004", "city": "Bengaluru", "state": "Karnataka", "pincode": "900005", "parcel_description": "small electronic accessories, no batteries", "weight_kg": 0.8, "cod": True, "cod_amount_inr": 3200, "pickup_requirement": "afternoon pickup; secure the small carton", "requested_pickup_day_offset": 3},
    {"scenario_id": "SCN-005", "city": "Jaipur", "state": "Rajasthan", "pincode": "900013", "parcel_description": "paper stationery bundles", "weight_kg": 6.5, "cod": False, "cod_amount_inr": 0, "pickup_requirement": "morning pickup; two manageable cartons", "requested_pickup_day_offset": 2},
    {"scenario_id": "SCN-006", "city": "Kochi", "state": "Kerala", "pincode": "900014", "parcel_description": "boxed kitchenware samples", "weight_kg": 3.1, "cod": True, "cod_amount_inr": 2450, "pickup_requirement": "afternoon pickup; mark cartons as fragile", "requested_pickup_day_offset": 4},
    {"scenario_id": "SCN-007", "city": "Delhi", "state": "Delhi", "pincode": "900012", "parcel_description": "business documents in a tamper-evident envelope", "weight_kg": 0.3, "cod": False, "cod_amount_inr": 0, "pickup_requirement": "morning pickup; envelope only", "requested_pickup_day_offset": 1},
    {"scenario_id": "SCN-008", "city": "Visakhapatnam", "state": "Andhra Pradesh", "pincode": "900004", "parcel_description": "sealed industrial fastener sample packs", "weight_kg": 8.0, "cod": True, "cod_amount_inr": 5100, "pickup_requirement": "afternoon pickup; one labeled carton", "requested_pickup_day_offset": 5},
]

CITIES = [
    ("Hyderabad", "Telangana"), ("Warangal", "Telangana"),
    ("Vijayawada", "Andhra Pradesh"), ("Visakhapatnam", "Andhra Pradesh"),
    ("Bengaluru", "Karnataka"), ("Mysuru", "Karnataka"),
    ("Chennai", "Tamil Nadu"), ("Coimbatore", "Tamil Nadu"),
    ("Pune", "Maharashtra"), ("Nagpur", "Maharashtra"),
    ("Mumbai", "Maharashtra"), ("Delhi", "Delhi"),
    ("Jaipur", "Rajasthan"), ("Kochi", "Kerala"), ("Bhopal", "Madhya Pradesh"),
]


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def validate(pincodes, rates, slots, scenarios):
    """Fail loudly if generated records do not match the documented contract."""
    errors = []
    if len(pincodes) != 30 or len(rates) != 5 or len(slots) != 14:
        errors.append("Expected exactly 30 pincodes, 5 rate rows, and 14 pickup slots")
    if len({r["pincode"] for r in pincodes}) != len(pincodes):
        errors.append("Pincodes must be unique")
    if any(not re.fullmatch(r"9\d{5}", r["pincode"]) for r in pincodes):
        errors.append("Pincodes must use the reserved-looking fictional 9xxxxx range")
    if {r["zone"] for r in rates} != set("ABCDE"):
        errors.append("Rate card must contain exactly zones A through E")
    for row in rates:
        if any(float(row[k]) < 0 for k in RATE_COLUMNS[1:]) or float(row["min_weight_kg"]) <= 0 or float(row["additional_weight_kg"]) <= 0:
            errors.append(f"Invalid non-positive rate or weight in zone {row['zone']}")
    if len({r["slot_id"] for r in slots}) != len(slots):
        errors.append("Pickup slot IDs must be unique")
    for row in slots:
        if not 0 <= row["booked_count"] <= row["capacity"]:
            errors.append(f"Invalid capacity for {row['slot_id']}")
        expected = "Available" if row["booked_count"] < row["capacity"] else "Full"
        if row["status"] != expected:
            errors.append(f"Status does not match capacity for {row['slot_id']}")
    pincode_map = {r["pincode"]: r for r in pincodes}
    if len({s["scenario_id"] for s in scenarios}) != len(scenarios):
        errors.append("Scenario IDs must be unique")
    for item in scenarios:
        pin = pincode_map.get(item["destination"]["pincode"])
        if not pin or (pin["city"], pin["state"]) != (item["destination"]["city"], item["destination"]["state"]):
            errors.append(f"Scenario destination does not match a fictional pincode: {item['scenario_id']}")
        if item["parcel"]["weight_kg"] <= 0 or item["cod_amount_inr"] < 0:
            errors.append(f"Invalid parcel weight or COD amount: {item['scenario_id']}")
        if item["cod"] != (item["cod_amount_inr"] > 0):
            errors.append(f"COD flag and amount disagree: {item['scenario_id']}")
        if "address" in item or "phone" in item or "email" in item:
            errors.append(f"Scenario contains prohibited direct contact/address fields: {item['scenario_id']}")
    if errors:
        raise ValueError("Data validation failed:\n- " + "\n- ".join(errors))


def generate(seed=42, start_date=None, output_dir=DATA_DIR):
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    start_date = start_date or date.today()
    output_dir.mkdir(parents=True, exist_ok=True)

    pincodes = []
    for i in range(30):
        city, state = CITIES[i % len(CITIES)]
        pincodes.append({"pincode": str(900001 + i), "city": city, "state": state,
                         "zone": rng.choice(list("ABCDE")), "is_oda": rng.choice([True, False]),
                         "transit_days": rng.randint(1, 7)})

    rate_values = {"A": (40, 20, 10), "B": (50, 22, 10), "C": (60, 25, 12),
                   "D": (70, 28, 12), "E": (85, 35, 15)}
    rates = [{"zone": z, "min_weight_kg": 0.5, "base_rate_inr": base,
              "additional_weight_kg": 0.5, "additional_rate_inr": extra,
              "fuel_surcharge_percent": fuel, "cod_fee_percent": 2, "gst_percent": 18}
             for z, (base, extra, fuel) in rate_values.items()]

    slots = []
    for day in range(7):
        for suffix, window in ((1, "10:00-13:00"), (2, "14:00-18:00")):
            capacity = 10
            booked = rng.randint(0, 5)
            slots.append({"slot_id": f"SLOT{day + 1}{suffix}",
                          "pickup_date": (start_date + timedelta(days=day)).isoformat(),
                          "time_window": window, "capacity": capacity, "booked_count": booked,
                          "status": "Available" if booked < capacity else "Full"})

    scenarios = []
    for seed_item in SCENARIO_SEEDS:
        item = dict(seed_item)
        item["customer_name"] = fake.name()
        item["business_name"] = fake.company()
        item["requested_pickup_date"] = (start_date + timedelta(days=item.pop("requested_pickup_day_offset"))).isoformat()
        scenarios.append({
            "scenario_id": item.pop("scenario_id"),
            "business": {"business_name": item.pop("business_name"), "contact_name": item.pop("customer_name")},
            "destination": {"city": item.pop("city"), "state": item.pop("state"), "pincode": item.pop("pincode")},
            "parcel": {"description": item.pop("parcel_description"), "weight_kg": item.pop("weight_kg")},
            "cod": item.pop("cod"), "cod_amount_inr": item.pop("cod_amount_inr"),
            "pickup_requirement": item.pop("pickup_requirement"),
            "requested_pickup_date": item.pop("requested_pickup_date"),
            "seed_source": "ChatGPT-assisted manual seed; no API call",
        })

    validate(pincodes, rates, slots, scenarios)
    write_csv(output_dir / "pincodes.csv", PINCODE_COLUMNS, pincodes)
    write_csv(output_dir / "rate_card.csv", RATE_COLUMNS, rates)
    write_csv(output_dir / "pickup_slots.csv", SLOT_COLUMNS, slots)
    payload = {
        "dataset": "SVC-18 synthetic courier booking scenarios",
        "schema_version": 1,
        "currency_symbol": "₹",
        "currency_code": "INR",
        "generation": {"method": "manually drafted ChatGPT-assisted seed templates plus Faker fields",
                       "llm_api_used": False, "faker_locale": "en_IN", "seed": seed,
                       "reference_date": start_date.isoformat(),
                       "disclaimer": "Entirely fictional test data. Fictional pincodes are not verified serviceable; no real address or customer is represented."},
        "scenarios": scenarios,
    }
    with (output_dir / "llm_seed_scenarios.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"Generated data in {output_dir}")
    print("Records: pincodes=30, rate_card=5, pickup_slots=14, llm_seed_scenarios=8")
    return pincodes, rates, slots, scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatable Faker and random values (default: 42)")
    parser.add_argument("--start-date", type=date.fromisoformat, default=date.today(), help="First pickup date YYYY-MM-DD; hold this fixed for identical reruns")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR, help="Output directory (default: project data folder)")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing generated files without rewriting them")
    args = parser.parse_args()
    try:
        if args.validate_only:
            def read_rows(filename, columns):
                with (args.output_dir / filename).open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    if reader.fieldnames != columns:
                        raise ValueError(f"Unexpected columns in {filename}: {reader.fieldnames}")
                    return list(reader)
            pins = read_rows("pincodes.csv", PINCODE_COLUMNS)
            for row in pins:
                row["is_oda"] = row["is_oda"].lower() == "true"
                row["transit_days"] = int(row["transit_days"])
            cards = read_rows("rate_card.csv", RATE_COLUMNS)
            slots_existing = read_rows("pickup_slots.csv", SLOT_COLUMNS)
            for row in slots_existing:
                row["capacity"], row["booked_count"] = int(row["capacity"]), int(row["booked_count"])
            with (args.output_dir / "llm_seed_scenarios.json").open(encoding="utf-8") as handle:
                scenario_data = json.load(handle)
            if scenario_data.get("generation", {}).get("llm_api_used") is not False:
                raise ValueError("Scenario metadata must state llm_api_used=false")
            validate(pins, cards, slots_existing, scenario_data["scenarios"])
            print("Validation passed: CSV headers, counts, values, scenario links, and metadata are valid.")
        else:
            generate(args.seed, args.start_date, args.output_dir)
    except (OSError, ValueError, csv.Error, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
