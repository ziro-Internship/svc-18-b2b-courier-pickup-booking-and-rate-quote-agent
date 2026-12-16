
import csv
import random
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

fake = Faker("en_IN")
random.seed(42)
Faker.seed(42)

# Project data folder
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def write_csv(filename, fieldnames, rows):
    path = DATA_DIR / filename

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Created {filename}: {len(rows)} records")


# 1. PINCODES — fictional test pincodes, not live delivery addresses
cities = [
    ("Hyderabad", "Telangana"),
    ("Warangal", "Telangana"),
    ("Vijayawada", "Andhra Pradesh"),
    ("Visakhapatnam", "Andhra Pradesh"),
    ("Bengaluru", "Karnataka"),
    ("Mysuru", "Karnataka"),
    ("Chennai", "Tamil Nadu"),
    ("Coimbatore", "Tamil Nadu"),
    ("Pune", "Maharashtra"),
    ("Nagpur", "Maharashtra"),
    ("Mumbai", "Maharashtra"),
    ("Delhi", "Delhi"),
    ("Jaipur", "Rajasthan"),
    ("Kochi", "Kerala"),
    ("Bhopal", "Madhya Pradesh"),
]

pincodes = []

for i in range(30):
    city, state = cities[i % len(cities)]

    pincodes.append({
        "pincode": str(900001 + i),
        "city": city,
        "state": state,
        "zone": random.choice(["A", "B", "C", "D", "E"]),
        "is_oda": random.choice([True, False]),
        "transit_days": random.randint(1, 7),
    })

write_csv(
    "pincodes.csv",
    ["pincode", "city", "state", "zone", "is_oda", "transit_days"],
    pincodes,
)


# 2. RATE CARD — fictional INR pricing for testing
rate_cards = []

zone_rates = {
    "A": (40, 20, 10),
    "B": (50, 22, 10),
    "C": (60, 25, 12),
    "D": (70, 28, 12),
    "E": (85, 35, 15),
}

for zone, (base_rate, additional_rate, fuel) in zone_rates.items():
    rate_cards.append({
        "zone": zone,
        "min_weight_kg": 0.5,
        "base_rate_inr": base_rate,
        "additional_weight_kg": 0.5,
        "additional_rate_inr": additional_rate,
        "fuel_surcharge_percent": fuel,
        "cod_fee_percent": 2,
        "gst_percent": 18,
    })

write_csv(
    "rate_card.csv",
    [
        "zone",
        "min_weight_kg",
        "base_rate_inr",
        "additional_weight_kg",
        "additional_rate_inr",
        "fuel_surcharge_percent",
        "cod_fee_percent",
        "gst_percent",
    ],
    rate_cards,
)


# 3. PICKUP SLOTS — fictional availability for testing
pickup_slots = []
start_date = date.today() + timedelta(days=1)

time_windows = ["10:00-13:00", "14:00-18:00"]

for day in range(7):
    pickup_date = start_date + timedelta(days=day)

    for window in time_windows:
        pickup_slots.append({
            "slot_id": f"SLOT{day + 1}{1 if window.startswith('10') else 2}",
            "pickup_date": pickup_date.isoformat(),
            "time_window": window,
            "capacity": 10,
            "booked_count": random.randint(0, 5),
            "status": "Available",
        })

write_csv(
    "pickup_slots.csv",
    [
        "slot_id",
        "pickup_date",
        "time_window",
        "capacity",
        "booked_count",
        "status",
    ],
    pickup_slots,
)

print("\nSynthetic data generation completed!")
