#!/usr/bin/env python3
"""
Hydrogen Device Analytics (ingest + simulate + forecasting) — single file

Works for *any* H2 device (bus, car, plane, electrolyzer, compressor, storage).
Two modes:
  1) simulate  -> generate synthetic data for N days and plot dashboards
  2) ingest    -> load your CSV and plot dashboards + predictions

Outputs (to current folder by default):
  - <device>_<mode>_dash.png     # 5-panel dashboard (Temp/Press/Leak/Vib/Danger)
  - <device>_<mode>.csv          # the data used (simulated or ingested, normalized)
  - <device>_<mode>_summary.json # KPIs & forecasts

Required columns if you ingest your own CSV:
  - Either: 'day' (1..N) OR 'timestamp' (ISO 8601)
  - And:    'temperature_c','pressure_bar','leak_ppm','vibration_g'
Optional:
  - 'status' (1 up / 0 down)     # used only for availability calc

Example:
  python hydro_device_analytics.py simulate --days 240 --maintenance_day 180 --device HydrogenBus
  python hydro_device_analytics.py ingest --csv path/to/data.csv --device HydrogenPlane --predict_target 100

THIS TOOL IS FOR TESTING/DEMONSTRATION — not certified for safety-critical control.
"""

import argparse, json, math, os, sys
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------- Defaults (you can override by flags) ---------------------
TEMP_SAFE, TEMP_WARN, TEMP_HIGH = 80.0, 90.0, 100.0     # °C
PRESS_SAFE, PRESS_WARN, PRESS_HIGH = 350.0, 450.0, 500.0 # bar
LEAK_SAFE, LEAK_WARN, LEAK_HIGH = 10.0, 50.0, 100.0     # ppm
VIB_SAFE, VIB_WARN, VIB_HIGH = 0.5, 1.0, 1.5            # g

W_TEMP, W_PRESS, W_LEAK, W_VIB = 0.4, 0.3, 0.2, 0.1     # weights sum=1

# “Danger” scaffolding: by default we map to ~75 at maintenance and ~100 at end horizon
DEFAULT_DAYS = 240
DEFAULT_MAINT_DAY = 180
DEFAULT_DANGER_AT_MAINT = 75.0
DEFAULT_DANGER_AT_END = 100.0

# Emergency step-change thresholds (per sample); device firmware would use per-minute
EMERG_TEMP_STEP = 12.0   # °C/sample
EMERG_PRESS_STEP = 60.0  # bar/sample
EMERG_LEAK_STEP = 60.0   # ppm/sample
EMERG_VIB_STEP = 0.60    # g/sample


# --------------------- Utility functions ---------------------
def zone_multiplier_continuous(x, safe, warn, high):
    """Continuous multiplier in [0,2] by zone depth (safe→warn→high→beyond)."""
    if x <= safe:
        return 0.0
    if x <= warn:
        return 0.5 * (x - safe) / max(warn - safe, 1e-9)
    if x <= high:
        return 0.5 + 0.5 * (x - warn) / max(high - warn, 1e-9)
    # beyond high
    return min(2.0, 1.0 + (x - high) / max(high - warn, 1e-9))


def compute_base_slope(days: int, danger_at_end: float, base_slope_override: Optional[float]) -> float:
    """Base daily increment for danger if everything is safe."""
    if base_slope_override is not None:
        return float(base_slope_override)
    return float(danger_at_end) / float(max(1, days))


def score_day(temp, press, leak, vib, base_slope,
              ts=(TEMP_SAFE, TEMP_WARN, TEMP_HIGH),
              ps=(PRESS_SAFE, PRESS_WARN, PRESS_HIGH),
              ls=(LEAK_SAFE, LEAK_WARN, LEAK_HIGH),
              vs=(VIB_SAFE, VIB_WARN, VIB_HIGH),
              weights=(W_TEMP, W_PRESS, W_LEAK, W_VIB)) -> float:
    t_mult = zone_multiplier_continuous(temp, *ts)
    p_mult = zone_multiplier_continuous(press, *ps)
    l_mult = zone_multiplier_continuous(leak, *ls)
    v_mult = zone_multiplier_continuous(vib, *vs)
    w_t, w_p, w_l, w_v = weights
    slope = base_slope * (1 + w_t*t_mult + w_p*p_mult + w_l*l_mult + w_v*v_mult)
    return slope


def forecast_when(danger_series: np.ndarray, x_series: np.ndarray, target: float = 100.0, lookback: int = 30) -> Optional[float]:
    """Linear projection on last `lookback` points of danger to estimate x where it reaches target."""
    n = len(danger_series)
    if n < 2:
        return None
    i0 = max(0, n - lookback)
    x = x_series[i0:n]
    y = danger_series[i0:n]
    if len(x) < 2:
        return None
    m, b = np.polyfit(x, y, 1)
    if m <= 0:
        return None
    x_target = (target - b) / m
    return float(x_target)


def per_feature_time_to_threshold(df: pd.DataFrame,
                                  thresholds: Dict[str, Tuple[float, float, float]],
                                  lookback: int = 30) -> Dict[str, Optional[float]]:
    """
    Linear slope on each feature (last `lookback` samples), estimate when it might hit 'warn'.
    Returns dict with days to reach warn for each feature (if rising).
    """
    out = {}
    # build x as day index (1..N) even for timestamped data
    x = df["day"].to_numpy(dtype=float)
    for col, (safe, warn, high) in thresholds.items():
        if col not in df.columns:
            out[col] = None
            continue
        y = df[col].to_numpy(dtype=float)
        i0 = max(0, len(y) - lookback)
        xs, ys = x[i0:], y[i0:]
        if len(xs) < 2:
            out[col] = None
            continue
        m, b = np.polyfit(xs, ys, 1)
        if m <= 0:
            out[col] = None
            continue
        # time to reach warn from last point
        last_x = xs[-1]
        last_y = ys[-1]
        if last_y >= warn:
            out[col] = 0.0
        else:
            x_hit = (warn - b) / m
            out[col] = float(max(0.0, x_hit - last_x))
    return out


def availability_and_mtbf(df: pd.DataFrame) -> Tuple[float, float]:
    """Simple availability and MTBF from optional 'status' column (1 up / 0 down)."""
    if "status" not in df.columns:
        return (np.nan, np.nan)
    s = df["status"].astype(float)
    avail = float(s.mean())
    # MTBF: total up time divided by number of down events
    prev = s.shift(1).fillna(1)
    down_events = int(((prev == 1) & (s == 0)).sum())
    total_up = float(s.sum())
    mtbf = total_up / max(1, down_events)
    return (avail, mtbf)


def plot_dashboard(df: pd.DataFrame, maintenance_day: int, device: str, out_png: str, xtick_step: int = 30):
    """Five panels: Temp, Pressure, Leak, Vibration, Danger with clear ticks and the point at maintenance."""
    days = int(df["day"].max())
    xticks = np.arange(0, days + 1, xtick_step)

    fig, axs = plt.subplots(5, 1, figsize=(13, 18), sharex=True)

    panels = [
        ("temperature_c", "Temp (°C)",      [TEMP_SAFE, TEMP_WARN, TEMP_HIGH]),
        ("pressure_bar",  "Pressure (bar)", [PRESS_SAFE, PRESS_WARN, PRESS_HIGH]),
        ("leak_ppm",      "Leak (ppm)",     [LEAK_SAFE, LEAK_WARN, LEAK_HIGH]),
        ("vibration_g",   "Vibration (g)",  [VIB_SAFE,  VIB_WARN,  VIB_HIGH]),
    ]
    for i, (col, ylabel, lines) in enumerate(panels):
        axs[i].plot(df["day"], df[col], marker="o")
        for v in lines:
            axs[i].axhline(v, ls="--")
        axs[i].set_ylabel(ylabel)
        axs[i].grid(True, alpha=0.3)
        axs[i].set_xticks(xticks)

    # Danger panel
    ax = axs[4]
    ax.plot(df["day"], df["danger_score"], marker="o", color="k", label="Danger")
    ax.set_ylabel("Danger (0–100)")
    ax.set_xlabel("Day")
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.set_xticks(xticks)
    ax.grid(True, alpha=0.3)
    if 1 <= maintenance_day <= days:
        ax.axvline(maintenance_day, color="blue", ls="--", label="Maintenance")
        dval = float(df.loc[df["day"] == maintenance_day, "danger_score"].iloc[0])
        ax.plot([maintenance_day], [dval], marker="o", color="red")
        ax.annotate(f"{dval:.1f} @ Day {maintenance_day}",
                    xy=(maintenance_day, dval),
                    xytext=(maintenance_day - 0.28*days, min(98, dval + 15)),
                    arrowprops=dict(arrowstyle="->"))
    ax.legend(loc="lower right")

    plt.suptitle(f"{device} — {days}-day Operation", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_png, dpi=170)
    plt.close()


# --------------------- Mode: SIMULATE ---------------------
def simulate(days: int, maintenance_day: int, danger_at_end: float, seed: int,
             mode: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_slope = compute_base_slope(days, danger_at_end, base_slope_override=None)

    day = np.arange(1, days + 1)
    temp = np.zeros(days); temp[0] = 72 + rng.normal(0, 0.3)
    press = np.zeros(days); press[0] = 350 + rng.normal(0, 2.0)
    leak = np.zeros(days); leak[0] = 5 + rng.normal(0, 0.3)
    vib  = np.zeros(days); vib[0]  = 0.30 + rng.normal(0, 0.02)

    for t in range(1, days):
        temp[t]  = temp[t-1]  + rng.normal(0, 0.15)
        press[t] = press[t-1] + rng.normal(0, 0.8)
        leak[t]  = max(0, leak[t-1] + rng.normal(0, 0.2))
        vib[t]   = max(0, vib[t-1]  + rng.normal(0, 0.01))

    if mode == "abnormal":
        for t in range(30, min(60, days)): temp[t] = temp[t-1] + 1.0 + rng.normal(0, 0.2)
        if days > 60:
            temp[60] = temp[59] + 5.0 + rng.normal(0, 0.2)
        for t in range(80, min(87, days)): temp[t] = temp[t-1] - 2.0 + rng.normal(0, 0.2)
        for t in range(87, days): temp[t] = temp[t-1] + rng.normal(0, 0.2)

        for t in range(1, days):
            press[t] += 25.0 * t / max(days - 1, 1)
            if t >= 100:
                press[t] += 5.0 * (t - 100) / max(days - 100, 1)

        for t in range(120, min(131, days)):
            leak[t] = max(0, leak[t-1] + 1.0 + rng.normal(0, 0.2))

        for t in range(1, days):
            vib[t] += 0.15 * t / max(days - 1, 1)

    # Danger accumulation
    danger = np.zeros(days)
    for t in range(1, days):
        slope = score_day(temp[t], press[t], leak[t], vib[t], base_slope)
        danger[t] = min(100.0, danger[t-1] + slope)

    return pd.DataFrame({
        "day": day,
        "temperature_c": temp,
        "pressure_bar": press,
        "leak_ppm": leak,
        "vibration_g": vib,
        "danger_score": danger
    })


# --------------------- Mode: INGEST ---------------------
def ingest_csv(csv_path: str, days_hint: Optional[int], base_slope: Optional[float]) -> Tuple[pd.DataFrame, float]:
    df = pd.read_csv(csv_path)
    if "day" not in df.columns:
        if "timestamp" not in df.columns:
            raise ValueError("CSV must include 'day' or 'timestamp'.")
        # convert timestamp to day index starting at 1
        ts = pd.to_datetime(df["timestamp"])
        ts0 = ts.min()
        df["day"] = ((ts - ts0).dt.total_seconds() / 86400.0).round().astype(int) + 1

    # ensure required sensor columns
    for c in ["temperature_c", "pressure_bar", "leak_ppm", "vibration_g"]:
        if c not in df.columns:
            raise ValueError(f"CSV missing required column: {c}")

    df = df.sort_values("day").reset_index(drop=True)

    # Determine days horizon and base slope
    days = int(df["day"].max()) if days_hint is None else int(days_hint)
    base = compute_base_slope(days, DEFAULT_DANGER_AT_END, base_slope_override=base_slope)

    # Build/extend danger across the provided rows
    danger = np.zeros(len(df))
    for i in range(1, len(df)):
        slope = score_day(df.at[i, "temperature_c"],
                          df.at[i, "pressure_bar"],
                          df.at[i, "leak_ppm"],
                          df.at[i, "vibration_g"],
                          base)
        danger[i] = min(100.0, danger[i-1] + slope)

    df["danger_score"] = danger
    return df, base


# --------------------- CLI & main ---------------------
def main():
    p = argparse.ArgumentParser(description="Hydrogen Device Analytics (simulate + ingest + forecast)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Common params
    def add_common(o):
        o.add_argument("--device", default="HydrogenDevice")
        o.add_argument("--maintenance_day", type=int, default=DEFAULT_MAINT_DAY)
        o.add_argument("--danger_at_end", type=float, default=DEFAULT_DANGER_AT_END)
        o.add_argument("--base_slope_override", type=float, default=None,
                       help="Override base slope (danger/day). If unset, computed from danger_at_end/days.")
        o.add_argument("--predict_target", type=float, default=100.0)
        o.add_argument("--predict_lookback", type=int, default=30)

        # thresholds
        o.add_argument("--temp_thresholds", type=float, nargs=3, default=[TEMP_SAFE, TEMP_WARN, TEMP_HIGH])
        o.add_argument("--press_thresholds", type=float, nargs=3, default=[PRESS_SAFE, PRESS_WARN, PRESS_HIGH])
        o.add_argument("--leak_thresholds",  type=float, nargs=3, default=[LEAK_SAFE, LEAK_WARN, LEAK_HIGH])
        o.add_argument("--vib_thresholds",   type=float, nargs=3, default=[VIB_SAFE, VIB_WARN, VIB_HIGH])

        # weights
        o.add_argument("--weights", type=float, nargs=4, default=[W_TEMP, W_PRESS, W_LEAK, W_VIB])

    # simulate
    sp = sub.add_parser("simulate", help="Generate synthetic data and charts")
    add_common(sp)
    sp.add_argument("--days", type=int, default=DEFAULT_DAYS)
    sp.add_argument("--mode", choices=["normal", "abnormal"], default="normal")
    sp.add_argument("--seed", type=int, default=101)

    # ingest
    ip = sub.add_parser("ingest", help="Load CSV data from a device and chart it")
    add_common(ip)
    ip.add_argument("--csv", required=True)
    ip.add_argument("--days_hint", type=int, default=None)

    args = p.parse_args()

    # apply custom thresholds / weights globally
    global TEMP_SAFE, TEMP_WARN, TEMP_HIGH, PRESS_SAFE, PRESS_WARN, PRESS_HIGH
    global LEAK_SAFE, LEAK_WARN, LEAK_HIGH, VIB_SAFE, VIB_WARN, VIB_HIGH
    global W_TEMP, W_PRESS, W_LEAK, W_VIB

    TEMP_SAFE, TEMP_WARN, TEMP_HIGH = args.temp_thresholds
    PRESS_SAFE, PRESS_WARN, PRESS_HIGH = args.press_thresholds
    LEAK_SAFE, LEAK_WARN, LEAK_HIGH   = args.leak_thresholds
    VIB_SAFE, VIB_WARN, VIB_HIGH     = args.vib_thresholds
    W_TEMP, W_PRESS, W_LEAK, W_VIB   = args.weights

    # run
    if args.cmd == "simulate":
        df = simulate(args.days, args.maintenance_day, args.danger_at_end, args.seed, args.mode)
        mode_tag = args.mode
    else:
        df, base = ingest_csv(args.csv, args.days_hint, args.base_slope_override)
        mode_tag = "ingest"

    # Forecasts
    x = df["day"].to_numpy(dtype=float)
    danger = df["danger_score"].to_numpy(dtype=float)
    x_hit = forecast_when(danger, x, target=args.predict_target, lookback=args.predict_lookback)

    thresholds = {
        "temperature_c": (TEMP_SAFE, TEMP_WARN, TEMP_HIGH),
        "pressure_bar":  (PRESS_SAFE, PRESS_WARN, PRESS_HIGH),
        "leak_ppm":      (LEAK_SAFE,  LEAK_WARN,  LEAK_HIGH),
        "vibration_g":   (VIB_SAFE,   VIB_WARN,   VIB_HIGH),
    }
    ttt = per_feature_time_to_threshold(df, thresholds, lookback=args.predict_lookback)

    avail, mtbf = availability_and_mtbf(df)

    # Save CSV exactly as used
    csv_out = f"{args.device}_{mode_tag}.csv"
    df.to_csv(csv_out, index=False)

    # Plot dashboard
    dash_png = f"{args.device}_{mode_tag}_dash.png"
    plot_dashboard(df, args.maintenance_day, args.device, dash_png, xtick_step=max(10, int(round(df['day'].max()/8))))

    # Summary JSON
    summary = {
        "device": args.device,
        "mode": mode_tag,
        "days": int(df["day"].max()),
        "maintenance_day": args.maintenance_day,
        "danger_at_maintenance": float(df.loc[df["day"]==args.maintenance_day, "danger_score"].iloc[0]) if (df["day"]==args.maintenance_day).any() else None,
        "predicted_day_to_target": x_hit,
        "predict_target": args.predict_target,
        "per_feature_days_to_warn": ttt,
        "availability": None if math.isnan(avail) else avail,
        "mtbf": None if math.isnan(mtbf) else mtbf,
        "thresholds": thresholds,
        "weights": {"temp": W_TEMP, "press": W_PRESS, "leak": W_LEAK, "vib": W_VIB},
        "outputs": {"csv": csv_out, "dashboard_png": dash_png}
    }
    with open(f"{args.device}_{mode_tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Wrote: {csv_out}, {dash_png}, {args.device}_{mode_tag}_summary.json")


if __name__ == "__main__":
    main()