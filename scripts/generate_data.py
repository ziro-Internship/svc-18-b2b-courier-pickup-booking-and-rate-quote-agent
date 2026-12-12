"""Day 4: make synthetic (fake) data for your agent. Never use real people's data.

Run: python scripts/generate_data.py --rows 200
Change FIELDS to match your DATA_SCHEMA.md. Use an LLM for longer text (notes, messages) if you need it.
"""
import argparse
import json
import random
from pathlib import Path

from faker import Faker

CITIES = ["Hyderabad", "Bengaluru", "Chennai", "Pune", "Mumbai", "Delhi", "Vijayawada", "Visakhapatnam", "Kochi", "Jaipur"]


def make_rows(n: int, seed: int = 42) -> list[dict]:
    fake = Faker("en_IN")
    Faker.seed(seed)
    random.seed(seed)
    return [
        {
            "id": f"R{i:04d}",
            "name": fake.name(),
            "city": random.choice(CITIES),
            "amount_inr": random.randrange(500, 50_000, 50),
            "status": random.choice(["new", "active", "pending", "closed"]),
            "created_on": fake.date_between(start_date="-180d", end_date="today").isoformat(),
        }
        for i in range(1, n + 1)
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(__file__).resolve().parents[1] / "data" / "sample.json"
    out.write_text(json.dumps(make_rows(args.rows, args.seed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.rows} rows to {out}")
