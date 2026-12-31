---
license: other
license_name: mixed-see-sources
license_link: https://huggingface.co/datasets/bvffer/used-car-price-estimator#sources-and-licences
task_categories: [tabular-regression]
language: [en]
tags: [used-cars, prices, tabular]
size_categories: [10K<n<100K]
configs:
  - config_name: default
    data_files: cars.csv.gz
---

# Used cars from {{MC}} countries, in US dollars

{{MR}} used cars from {{MS}} Kaggle datasets, with the same columns, units, words and currency. The code that makes this table is on [GitHub]({{GITHUB}}).

| Column | Meaning |
|---|---|
| `source` | Which dataset the car comes from (see below) |
| `country`, `brand`, `model` | Written the same way in every source |
| `version` | What the seller wrote about the version, in small letters |
| `year`, `price_year` | Year of the car, and year the price was collected |
| `kilometers`, `engine_cc`, `power_hp` | Miles, liters and kW are converted |
| `fuel`, `transmission`, `body`, `drive`, `condition`, `damaged` | Empty when the source does not say |
| `price_usd` | US dollars, with the average World Bank rate of `price_year` |

There is no average rate for 2026 yet, so prices from 2026 use the 2025 rate. Prices from different years and countries are not directly comparable. Most are asking prices, but `usa-2015-auctions` has final auction prices.

Rows with a missing or impossible price, year or distance, new cars and copies are removed. The table is a random part of {{WUSABLE}} good cars, with a limit for each source, so a large one cannot hide the others. `report.json` counts every reason for each source.

## Sources and licences

Each part keeps the licence of its source, as stated on Kaggle. Please credit the original authors.

{{SOURCES}}
