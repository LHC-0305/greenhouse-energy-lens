"""Energy KPIs and end-use accounting summaries (deterministic, non-model)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from greenhouse_lens.config import ENERGY_COMPONENT_COLUMNS, ENERGY_COMPONENT_LABELS
from greenhouse_lens.data.schema import has_energy_breakdown


def compute_kpis(
    df: pd.DataFrame,
    detection_df: pd.DataFrame | None = None,
    area_m2: float = 1000.0,
    carbon_factor_kg_per_kwh: float = 0.55,
    comfort_band_c: float = 2.0,
) -> dict[str, float | int | None]:
    """Compute headline KPIs with explicit units and denominators."""
    if df.empty:
        raise ValueError("数据为空，无法计算 KPI。")
    area_m2 = max(float(area_m2), 1e-6)
    total_kwh = float(df["energy_total_kwh"].sum())
    temp_dev = (df["indoor_temp_c"] - df["target_temp_c"]).abs()

    kpi: dict[str, float | int | None] = {
        "total_energy_kwh": total_kwh,
        "mean_hourly_kwh": float(df["energy_total_kwh"].mean()),
        "peak_hourly_kwh": float(df["energy_total_kwh"].max()),
        "energy_intensity_kwh_m2": total_kwh / area_m2,
        "carbon_tonnes_estimate": total_kwh * float(carbon_factor_kg_per_kwh) / 1000.0,
        "comfort_share_pct": float((temp_dev <= comfort_band_c).mean() * 100.0),
        "hours": int(len(df)),
        "anomaly_hours": None,
        "anomaly_hour_share_pct": None,
        "estimated_excess_kwh": None,
    }

    source = detection_df if detection_df is not None else df
    if "anomaly_flag" in source.columns:
        flags = source["anomaly_flag"].astype(bool).to_numpy()
        kpi["anomaly_hours"] = int(flags.sum())
        kpi["anomaly_hour_share_pct"] = float(flags.mean() * 100.0)
        if "expected_energy_kwh" in source.columns:
            excess = np.maximum(
                0.0,
                source["energy_total_kwh"].to_numpy() - source["expected_energy_kwh"].to_numpy(),
            )
            kpi["estimated_excess_kwh"] = float(excess[flags].sum())
    return kpi


def end_use_summary(df: pd.DataFrame) -> pd.DataFrame | None:
    """End-use accounting shares; None when full sub-metering is unavailable."""
    if not has_energy_breakdown(df):
        return None
    total = float(df["energy_total_kwh"].sum())
    rows: list[dict[str, object]] = []
    for col in ENERGY_COMPONENT_COLUMNS:
        values = df[col].astype(float)
        corr = values.corr(df["outdoor_temp_c"]) if values.std() > 1e-9 else np.nan
        subtotal = float(values.sum())
        rows.append(
            {
                "component": col,
                "label": ENERGY_COMPONENT_LABELS[col],
                "total_kwh": round(subtotal, 2),
                "share_pct": round(subtotal / total * 100.0, 2) if total > 0 else 0.0,
                "mean_kwh": round(float(values.mean()), 2),
                "peak_kwh": round(float(values.max()), 2),
                "corr_outdoor_temp": round(float(corr), 3) if pd.notna(corr) else None,
            }
        )
    return pd.DataFrame(rows)


def daily_energy_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly rows into local calendar days."""
    work = df.copy()
    work["date"] = pd.to_datetime(work["timestamp"]).dt.normalize()
    sum_cols = ["energy_total_kwh"] + [c for c in ENERGY_COMPONENT_COLUMNS if c in work.columns]
    agg: dict[str, object] = {c: "sum" for c in sum_cols}
    agg.update({"outdoor_temp_c": "mean", "indoor_temp_c": "mean"})
    daily = work.groupby("date", as_index=False).agg(agg)
    if "anomaly_flag" in work.columns:
        flags = work.groupby("date")["anomaly_flag"].sum().rename("anomaly_hours").reset_index()
        daily = daily.merge(flags, on="date", how="left")
    return daily.sort_values("date").reset_index(drop=True)


def typical_hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Mean energy by hour of day for baseline rhythm inspection."""
    work = df.copy()
    work["hour"] = pd.to_datetime(work["timestamp"]).dt.hour
    cols = ["energy_total_kwh"] + [c for c in ENERGY_COMPONENT_COLUMNS if c in work.columns]
    profile = work.groupby("hour", as_index=False)[cols].mean()
    return profile.sort_values("hour").reset_index(drop=True)
