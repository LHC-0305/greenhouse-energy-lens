"""Shared feature derivation and model input whitelists."""

from __future__ import annotations

import numpy as np
import pandas as pd

from greenhouse_lens.config import (
    ANOMALY_IF_FEATURES,
    DRIVER_FEATURES,
    ENERGY_COMPONENT_COLUMNS,
    EXPECTED_BASELINE_FEATURES,
    GROUND_TRUTH_COLUMNS,
)


def schedule_from_clock(timestamps: pd.Series) -> pd.Series:
    """Derive a documented fallback lighting schedule when a schedule column is absent."""
    hour = pd.to_datetime(timestamps).dt.hour
    mask = ((hour >= 6) & (hour < 10)) | ((hour >= 16) & (hour < 20))
    return mask.astype(int)


def add_derived_features(
    df: pd.DataFrame,
    heating_balance_temp: float = 18.0,
    cooling_balance_temp: float = 24.0,
) -> pd.DataFrame:
    """Return a sorted copy with documented, deterministic derived columns."""
    if heating_balance_temp >= cooling_balance_temp:
        raise ValueError("采暖基准温度必须低于制冷基准温度。")
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    if "lighting_schedule" not in out.columns:
        out["lighting_schedule"] = schedule_from_clock(out["timestamp"])
    out["lighting_schedule"] = pd.to_numeric(out["lighting_schedule"], errors="coerce").fillna(0)
    out["is_lighting_schedule"] = (out["lighting_schedule"] > 0.5).astype(float)

    hour_fraction = out["timestamp"].dt.hour + out["timestamp"].dt.minute / 60.0
    out["hour_of_day"] = out["timestamp"].dt.hour
    out["hour_sin"] = np.sin(2.0 * np.pi * hour_fraction / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_fraction / 24.0)
    out["date"] = out["timestamp"].dt.normalize()
    out["temp_deviation_c"] = out["indoor_temp_c"] - out["target_temp_c"]
    target_change = out["target_temp_c"].diff().abs().fillna(0.0) > 1e-6
    change_times = out["timestamp"].where(target_change)
    if not change_times.empty:
        change_times.iloc[0] = out["timestamp"].iloc[0]
    last_change = change_times.ffill()
    out["setpoint_change_age_h"] = (
        (out["timestamp"] - last_change).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)
    out["heating_degree_hour"] = (heating_balance_temp - out["outdoor_temp_c"]).clip(lower=0.0)
    out["cooling_degree_hour"] = (out["outdoor_temp_c"] - cooling_balance_temp).clip(lower=0.0)

    assert_no_ground_truth_leakage(DRIVER_FEATURES)
    assert_no_ground_truth_leakage(EXPECTED_BASELINE_FEATURES)
    assert_no_ground_truth_leakage(ANOMALY_IF_FEATURES)
    return out


def driver_frame(
    df: pd.DataFrame,
    heating_balance_temp: float = 18.0,
    cooling_balance_temp: float = 24.0,
) -> pd.DataFrame:
    """Build the exogenous/schedule attribution matrix in fixed column order.

    Rejects endogenous post-treatment variables (indoor temperature, total/sub-meter energy)
    in addition to ground-truth labels to keep the decomposition interpretable.
    """
    forbidden_endogenous = {
        "indoor_temp_c",
        "energy_total_kwh",
        *ENERGY_COMPONENT_COLUMNS,
    }
    leaked_endogenous = set(DRIVER_FEATURES).intersection(forbidden_endogenous)
    if leaked_endogenous:
        raise ValueError(
            f"归因特征包含内源后验变量（反向因果/恒等泄漏）：{sorted(leaked_endogenous)}"
        )
    derived = add_derived_features(df, heating_balance_temp, cooling_balance_temp)
    matrix = derived.loc[:, DRIVER_FEATURES].astype(float)
    if matrix.isna().any().any():
        raise ValueError("归因特征存在缺失值，请先通过数据校验清洗。")
    return matrix


def anomaly_if_frame(derived_with_residual: pd.DataFrame) -> pd.DataFrame:
    """Select observable Isolation Forest inputs including residual context."""
    assert_no_ground_truth_leakage(ANOMALY_IF_FEATURES)
    return derived_with_residual.loc[:, ANOMALY_IF_FEATURES].astype(float)


def assert_no_ground_truth_leakage(columns: list[str]) -> None:
    """Reject synthetic ground-truth labels in model feature lists."""
    leaked_labels = set(columns).intersection(GROUND_TRUTH_COLUMNS)
    if leaked_labels:
        raise ValueError(f"模型特征包含合成真值标签：{sorted(leaked_labels)}")
