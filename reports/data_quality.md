# FlowCast Data Quality Report

## 1. Raw Table Counts
- `traffic_sensor_log.csv`: 178,468 rows
- `weather_observations.csv`: 10,872 rows
- `calendar_events.csv`: 151 rows

## 2. Cleaning & Repair Summary
- Duplicate traffic rows removed: **1,767**
- Negative `traffic_volume` outliers repaired: **239**
- `avg_speed > 200` outliers repaired: **236**
- `occupancy > 100` outliers repaired: **229**
- `traffic_volume` nulls imputed: **4,587**
- `avg_speed` nulls imputed: **4,579**
- `occupancy` nulls imputed: **4,573**
- Blank `congestion_level` rows derived via V/C ratio: **26,624**
- Weather `temperature` nulls imputed: **167**
- Weather `visibility` nulls imputed: **111**

## 3. Final Merged Dataset
- Total analysis-ready rows: **176,701** (0 nulls in modelling columns)