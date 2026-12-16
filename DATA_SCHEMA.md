# Data Schema – SVC-18 B2B Courier Pickup Booking & Rate Quote Agent

## 1. Overview

This document defines the synthetic datasets used by the B2B Courier Pickup Booking & Rate Quote Agent.

The agent uses three main datasets:

1. Pincodes – to check delivery serviceability, zones and estimated transit time.
2. Rate Card – to calculate shipping charges based on weight and applicable surcharges.
3. Pickups / Bookings – to store and manage courier pickup requests.

All records are fictional and created for testing purposes.

## 2. Table: pincodes

Stores pincode information, delivery zones and serviceability details.

| Field        | Data Type            | Description                                     |
| ------------ | -------------------- | ----------------------------------------------- |
| pincode      | STRING (Primary Key) | Six-digit postal code                           |
| city         | STRING               | City name                                       |
| state        | STRING               | State name                                      |
| zone         | STRING               | Zone A, B, C, D or E                            |
| is_oda       | BOOLEAN              | Whether the location is an Out of Delivery Area |
| transit_days | INTEGER              | Estimated delivery time in days                 |

### Sample Rows

| pincode | city      | state     | zone | is_oda | transit_days |
| ------- | --------- | --------- | ---- | ------ | ------------ |
| 500081  | Hyderabad | Telangana | A    | FALSE  | 2            |
| 110001  | New Delhi | Delhi     | C    | FALSE  | 4            |
| 500001  | Hyderabad | Telangana | A    | TRUE   | 5            |

## 3. Table: rate_card

Stores configurable shipping rates used by the Python pricing tool.

| Field                  | Data Type            | Description                                   |
| ---------------------- | -------------------- | --------------------------------------------- |
| zone                   | STRING (Primary Key) | Delivery zone                                 |
| min_weight_kg          | DECIMAL              | Minimum weight included in base rate          |
| base_rate              | DECIMAL              | Base shipping charge in INR                   |
| additional_weight_kg   | DECIMAL              | Additional weight slab in kg                  |
| additional_rate        | DECIMAL              | Charge for each additional weight slab in INR |
| cod_percentage         | DECIMAL              | COD charge percentage                         |
| fuel_surcharge_percent | DECIMAL              | Fuel surcharge percentage                     |

### Sample Rows

| zone | min_weight_kg | base_rate | additional_weight_kg | additional_rate | cod_percentage | fuel_surcharge_percent |
| ---- | ------------- | --------- | -------------------- | --------------- | -------------- | ---------------------- |
| A    | 0.5           | 40        | 0.5                  | 20              | 2              | 10                     |
| B    | 0.5           | 60        | 0.5                  | 25              | 2              | 10                     |
| C    | 0.5           | 80        | 0.5                  | 30              | 2              | 12                     |

Note: All sample rates are fictional and used only for testing.

The Python pricing tool will read this table and calculate shipping charges. The LLM will not perform pricing calculations directly.

## 4. Table: bookings

Stores courier pickup requests and booking information.

| Field             | Data Type            | Description                 |
| ----------------- | -------------------- | --------------------------- |
| booking_id        | STRING (Primary Key) | Unique booking reference    |
| shipper_name      | STRING               | Business or shipper name    |
| pickup_pincode    | STRING               | Parcel pickup pincode       |
| drop_pincode      | STRING               | Parcel delivery pincode     |
| charged_weight_kg | DECIMAL              | Chargeable parcel weight    |
| pickup_date       | DATE                 | Requested pickup date       |
| pickup_slot       | STRING               | Preferred pickup time slot  |
| status            | STRING               | Current booking status      |
| awb_number        | STRING               | Air Waybill tracking number |

### Sample Rows

| booking_id | shipper_name | pickup_pincode | drop_pincode | charged_weight_kg | pickup_date | pickup_slot | status    | awb_number   |
| ---------- | ------------ | -------------- | ------------ | ----------------- | ----------- | ----------- | --------- | ------------ |
| BK1001     | FreshKart    | 500081         | 110001       | 5.0               | 2026-12-18  | 10 AM-12 PM | Confirmed | AWB100001    |
| BK1002     | QuickMart    | 500081         | 400001       | 2.5               | 2026-12-19  | 2 PM-4 PM   | Pending   | Not Assigned |

## 5. Dataset Relationships

- The pickup and drop pincodes in the bookings table are checked against the pincodes table.
- The destination pincode provides the delivery zone used for pricing.
- The delivery zone is matched with the rate_card table.
- The Python pricing tool uses the rate card and charged weight to calculate shipping charges.
- The bookings table stores the final pickup and booking details.

## 6. Important Business Rules

1. Validate pickup and delivery pincodes before booking.
2. Check whether the destination is serviceable and identify its zone.
3. Check the Out of Delivery Area (ODA) flag.
4. Calculate chargeable weight using actual and volumetric weight.
5. Use the Python pricing tool to calculate shipping charges from the rate card.
6. The LLM must not independently calculate shipping prices.
7. Store booking details and update the booking status after confirmation.

## 7. Synthetic Data Usage

All sample records are fictional. These datasets will be used to test pincode validation, delivery zone identification, shipping rate calculations and pickup booking workflows.
