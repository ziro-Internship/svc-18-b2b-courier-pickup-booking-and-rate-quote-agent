# Data Card – SVC-18 B2B Courier Pickup Booking & Rate Quote Agent

## 1. Dataset Overview

This project uses synthetic data to support a B2B courier pickup booking and rate quotation agent.

The datasets help the agent check pincode serviceability, identify courier zones, calculate estimated shipping charges, and find available pickup slots.

No real customer database or live customer addresses are used.

## 2. Data Generation Method

The datasets were generated using Python and the Faker library.

- Faker was configured with the Indian locale (`en_IN`).
- Python's random module was used to generate reproducible sample values.
- All records are mock data created for development and testing.
- No real customer information was collected or imported.

## 3. Dataset Details

### A. Pincodes

File: `data/pincodes.csv`

Records: 30

Columns:

- pincode
- city
- state
- zone
- is_oda
- transit_days

Purpose: Provides mock pincode, zone, and delivery information for serviceability checks.

### B. Rate Card

File: `data/rate_card.csv`

Records: 5

Columns:

- zone
- min_weight_kg
- base_rate_inr
- additional_weight_kg
- additional_rate_inr
- fuel_surcharge_percent
- cod_fee_percent
- gst_percent

Purpose: Stores fictional shipping rates for Zones A to E.

Python will use this data for shipping charge calculations instead of relying on the LLM to perform arithmetic.

### C. Pickup Slots

File: `data/pickup_slots.csv`

Records: 14

Columns:

- slot_id
- pickup_date
- time_window
- capacity
- booked_count
- status

Purpose: Provides mock pickup dates, time windows, and availability information.

## 4. Data Quality Checks

The following checks were performed:

- Confirmed that all three CSV files were generated.
- Verified that pincodes.csv contains 30 records.
- Verified that rate_card.csv contains 5 records.
- Verified that pickup_slots.csv contains 14 records.
- Checked that each CSV file contains its expected columns.

Total generated records: 49.

## 5. Assumptions and Limitations

- Pincode identifiers are fictional and are not verified serviceable pincodes.
- City and state names provide Indian geographical context but do not represent verified delivery coverage.
- Shipping rates are sample INR values and are not actual courier company prices.
- Pickup slot availability is simulated.
- Transit days are estimates for testing only.
- The datasets are intended for development and demonstration, not production bookings.

## 6. Privacy and Responsible Data Use

All generated records are synthetic.

No real customer names, phone numbers, customer databases, private business information, or live customer addresses are included.

## 7. Future Improvements

- Expand the mock pincode dataset.
- Add more realistic zone and serviceability rules.
- Add parcel dimensions and volumetric weight calculations.
- Add more pickup slots and booking scenarios.
- Validate all records before using them in the agent workflow.
