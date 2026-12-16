# Data Schema – SVC-18 Courier Booking Agent

## 1. Pincodes Dataset

File: `data/pincodes.csv`

Purpose: Stores synthetic pincode serviceability information.

| Column       | Data Type | Description               | Key         |
| ------------ | --------- | ------------------------- | ----------- |
| pincode      | STRING    | Mock pincode identifier   | Primary Key |
| city         | STRING    | City name                 |             |
| state        | STRING    | State name                |             |
| zone         | STRING    | Courier zone A–E          |             |
| is_oda       | BOOLEAN   | Out of Delivery Area flag |             |
| transit_days | INTEGER   | Estimated transit days    |             |

## 2. Rate Card Dataset

File: `data/rate_card.csv`

Purpose: Stores synthetic courier shipping rates.

| Column                 | Data Type | Description                     | Key         |
| ---------------------- | --------- | ------------------------------- | ----------- |
| zone                   | STRING    | Zone A–E                        | Primary Key |
| min_weight_kg          | FLOAT     | Minimum chargeable weight       |             |
| base_rate_inr          | FLOAT     | Base shipping rate in INR       |             |
| additional_weight_kg   | FLOAT     | Additional weight slab          |             |
| additional_rate_inr    | FLOAT     | Rate per additional weight slab |             |
| fuel_surcharge_percent | FLOAT     | Fuel surcharge percentage       |             |
| cod_fee_percent        | FLOAT     | COD fee percentage              |             |
| gst_percent            | FLOAT     | GST percentage                  |             |

## 3. Pickup Slots Dataset

File: `data/pickup_slots.csv`

Purpose: Stores available pickup dates and time windows.

| Column       | Data Type | Description                   | Key         |
| ------------ | --------- | ----------------------------- | ----------- |
| slot_id      | STRING    | Unique pickup slot identifier | Primary Key |
| pickup_date  | DATE      | Pickup date                   |             |
| time_window  | STRING    | Pickup time range             |             |
| capacity     | INTEGER   | Maximum booking capacity      |             |
| booked_count | INTEGER   | Number of booked slots        |             |
| status       | STRING    | Availability status           |             |

## 4. Relationships and Business Rules

1. The pincodes dataset provides the zone and estimated transit days.
2. The rate card uses the destination zone to determine shipping charges.
3. Pickup slots provide available dates and time windows.
4. Python calculates shipping charges using the rate card.
5. The LLM must not independently calculate shipping prices.
6. A pickup slot must have available capacity before booking.

## 5. Data Safety

- All records are synthetic test data.
- Pincode identifiers are fictional and are not verified serviceable pincodes.
- Rates are mock INR values, not actual courier company prices.
- Pickup slot availability is simulated.
- No real customer database or live customer addresses are used.
