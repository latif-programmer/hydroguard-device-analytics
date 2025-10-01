# HydroGuard Analytics

## Description
This project simulates and analyzes hydrogen devices (bus, car, plane, electrolyzer, compressor, storage).
It can operate in two modes:

1. **Simulate** – generate synthetic data for N days and plot dashboards.
2. **Ingest** – load your CSV data and plot dashboards + predictions.

The tool produces dashboards, KPIs, and forecasts for device operation, including danger scoring, availability, and maintenance predictions.

> **Note:** This tool is for demonstration/testing purposes only. It is **not certified for safety-critical control**.

---

## Requirements
- Python 3.x
- numpy
- pandas
- matplotlib

To install the required packages, run:

```bash
pip install -r requirements.txt
```
---

## Usage

### 1. Simulate Mode
Generates synthetic data for a hydrogen device.

**Example:** Generate 240 days of synthetic data for a hydrogen bus:

```bash
python hydroguard_analytics.py simulate --days 240 --maintenance_day 180 --device HydrogenBus
```

### 2. Ingest Mode
Loads a CSV file with real device measurements and predicts danger scores.

**Example:** Analyze a CSV for a hydrogen plane:

```bash
python hydroguard_analytics.py ingest --csv path/to/data.csv --device HydrogenPlane --predict_target 100
```

This shows users exactly how to run the ingest mode.

---

### Optional Flags
- `--days_hint <number>` → total number of days for danger calculation
- `--predict_target <number>` → danger score to forecast (default: 100)
- `--base_slope_override <number>` → override base daily slope for danger
- `--temp_thresholds <safe warn high>` → custom temperature thresholds
- `--press_thresholds <safe warn high>` → custom pressure thresholds
- `--leak_thresholds <safe warn high>` → custom leak thresholds
- `--vib_thresholds <safe warn high>` → custom vibration thresholds
- `--weights <w_temp w_press w_leak w_vib>` → custom weights for danger calculation