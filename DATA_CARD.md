# Data Card — SVC-18 B2B Courier Pickup Booking & Rate Quote Agent

## Dataset overview

This repository contains four small, fictional datasets for local development and demonstrations of courier rate quoting and pickup booking. Existing CSV schemas are retained. The generator creates 30 pincode rows, 5 rate-card rows, and 14 pickup-slot rows, plus 8 booking scenario records in JSON.

## Dataset descriptions

| File | Records | Contents |
| --- | ---: | --- |
| `data/pincodes.csv` | 30 | Fictional six-digit identifiers, Indian city/state context, mock zone, simulated ODA flag, and estimated transit days. |
| `data/rate_card.csv` | 5 | Fictional rates for zones A–E, INR base and additional-weight rates, and mock surcharge/tax percentages. |
| `data/pickup_slots.csv` | 14 | Seven dates with two time windows per day, simulated capacity, bookings, and availability status. |
| `data/llm_seed_scenarios.json` | 8 | Fictional B2B shipment requests with synthetic business/contact names, destination references, parcel descriptions and weights, COD amounts, and pickup requirements. |

The CSV schemas are documented in `DATA_SCHEMA.md`. In particular, rate calculation belongs in Python; the LLM should not independently calculate prices.

## Generation methodology

Run `python scripts/generate_synthetic_data.py`. The script writes the three established CSV files and the scenario JSON in the repository's `data/` folder. It validates record counts, required zones, unique identifiers, pincode-to-scenario city/state consistency, weights, COD amounts, and pickup capacity/status before writing. `--validate-only` checks the existing outputs without regenerating them.

Generation uses Python's `random.Random` and a Faker instance seeded with the same configurable seed (default `42`). The `en_IN` Faker locale produces fictional Indian-style contact and business names. Pickup dates default to the current date; pass the same `--start-date YYYY-MM-DD` along with the same seed to reproduce the same complete output across different days. No network connection, paid service, API key, or external data source is used.

## LLM-assisted seed-generation process

The eight courier request templates in `scripts/generate_synthetic_data.py` were manually drafted with ChatGPT assistance, then stored as local seed scenarios. This is a human-reviewed, LLM-assisted seed-generation process, not an automated LLM integration: the generator does not call ChatGPT or any other LLM API. During generation Faker supplies the fictional business and contact names, and Python adds the requested dates. The JSON metadata explicitly records `llm_api_used: false` and the source of the templates.

## Data limitations

- All pincode-like values use the `900001`–`900030` fictional range. They are mock identifiers, not claims of valid or serviceable Indian pincodes.
- City and state names supply familiar Indian geographic context only. No street, building, landmark, or other real address is included.
- Faker names and company names are generated examples and could coincidentally resemble real people or businesses; they are not intended to identify anyone.
- Zones, ODA values, transit estimates, rates, surcharge percentages, GST values, pickup dates, capacities, and booked counts are invented for testing. They do not represent a courier provider's policy, legal/tax guidance, availability, or actual prices.
- Scenarios cover a small set of ordinary parcel requests. They do not model all restricted goods, dimensions, volumetric weight, real operational exceptions, or carrier-specific rules.

## Privacy and synthetic-data disclaimer

These files are synthetic test data. No real customer information, customer database, real address, phone number, email address, or API key is used or included. Do not use this data to make real bookings or infer actual service coverage. Treat any coincidental name similarity as accidental.

## Record counts

Expected generated record counts: **30 + 5 + 14 + 8 = 57 total records** across the three CSV files and one JSON scenario list. JSON metadata and headers are not counted as records.
