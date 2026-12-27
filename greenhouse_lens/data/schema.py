"""Strict external CSV validation with explicit, reported cleaning actions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from greenhouse_lens.config import (
    ENERGY_COMPONENT_COLUMNS,
    GROUND_TRUTH_COLUMNS,
    REQUIRED_EXTERNAL_COLUMNS,
)
from greenhouse_lens.data.features import add_derived_features, schedule_from_clock

DEFAULT_NUMERIC_OPTIONALS: dict[str, float] = {
    "wind_speed_ms": 1.5,
    "outdoor_humidity_pct": 65.0,
    "indoor_humidity_pct": 65.0,
    "co2_ppm": 600.0,
    "irrigation_l_m2": 0.0,
}


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def has_energy_breakdown(df: pd.DataFrame) -> bool:
    """Return True only when all six energy end-use columns are present and non-null."""
    return all(c in df.columns and df[c].notna().all() for c in ENERGY_COMPONENT_COLUMNS)


def _basic_checks(raw: pd.DataFrame) -> tuple[list[str], list[str], bool]:
    errors: list[str] = []
    warnings: list[str] = []
    missing_required = [c for c in REQUIRED_EXTERNAL_COLUMNS if c not in raw.columns]
    if missing_required:
        errors.append(f"缺少必需列：{', '.join(missing_required)}。请下载格式样例核对列名与单位。")

    present_components = sum(c in raw.columns for c in ENERGY_COMPONENT_COLUMNS)
    if 0 < present_components < len(ENERGY_COMPONENT_COLUMNS):
        missing_comp = [c for c in ENERGY_COMPONENT_COLUMNS if c not in raw.columns]
        errors.append(f"分项能耗列必须整组提供或整组省略，缺少：{', '.join(missing_comp)}。")
    full_breakdown = present_components == len(ENERGY_COMPONENT_COLUMNS)

    if len(raw) == 0:
        errors.append("CSV 没有任何数据行。")
    return errors, warnings, full_breakdown


def validate_and_prepare_external_csv(
    raw: pd.DataFrame,
    max_interpolate_gap: int = 3,
    max_rows: int = 200_000,
) -> tuple[pd.DataFrame | None, ValidationReport]:
    """Validate user CSV and report every cleaning action.

    stats["dropped_rows_total"] equals rows_in - rows_out, including unparseable timestamps,
    removed duplicate timestamps, and rows dropped because key NaN gaps exceed interpolation limit.

    Returns ``(clean_df, report)`` on success and ``(None, report)`` on blocking errors.
    Uploaded ground-truth labels are always stripped and ``is_synthetic`` forced to False.
    """
    errors, warnings, full_breakdown = _basic_checks(raw)
    stats: dict[str, Any] = {
        "rows_in": int(len(raw)),
        "max_interpolate_gap": max_interpolate_gap,
        "has_energy_breakdown": full_breakdown,
    }
    if len(raw) > max_rows:
        errors.append(f"数据行数 {len(raw):,} 超过演示上限 {max_rows:,}，请先按时间切片。")
    if errors:
        return None, ValidationReport(ok=False, errors=errors, warnings=warnings, stats=stats)

    df = raw.copy().reset_index(drop=True)
    untrusted_present = [c for c in GROUND_TRUTH_COLUMNS if c in df.columns]
    if untrusted_present:
        df = df.drop(columns=untrusted_present)
        warnings.append("已剥离上传文件中的合成标签列；外部数据的真值标签不参与模型或评分。")
    if "is_synthetic" in df.columns:
        declared_syn = (
            df["is_synthetic"].astype(str).str.strip().str.lower().isin({"true", "1"}).any()
        )
        if declared_syn:
            warnings.append(
                "外部上传文件声明了 is_synthetic=True；外部导入统一不采信该声明，强制按外部数据处理（is_synthetic=False）。"
            )

    timestamps = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    bad_time_count = int(timestamps.isna().sum())
    stats["dropped_bad_timestamp_rows"] = bad_time_count
    if bad_time_count == len(df):
        errors.append("timestamp 列全部无法解析为日期时间。")
    elif bad_time_count > 0:
        warnings.append(f"已剔除 {bad_time_count} 行无法解析的时间戳。")
    df = df.loc[timestamps.notna()].copy()
    df["timestamp"] = timestamps.loc[timestamps.notna()].to_numpy()
    if df.empty:
        return None, ValidationReport(ok=False, errors=errors, warnings=warnings, stats=stats)

    before_dedup = len(df)
    df = df.sort_values("timestamp", kind="mergesort").drop_duplicates("timestamp", keep="last")
    duplicates_removed = int(before_dedup - len(df))
    stats["duplicates_removed"] = duplicates_removed
    if duplicates_removed:
        warnings.append(f"发现重复时间戳，已排序并保留最后一条：共去除 {duplicates_removed} 行。")

    numeric_cols = [c for c in df.columns if c not in {"timestamp", "is_synthetic"}]
    non_numeric_conversions = 0
    for col in numeric_cols:
        original_non_null = df[col].notna()
        converted = pd.to_numeric(df[col], errors="coerce")
        non_numeric_conversions += int((original_non_null & converted.isna()).sum())
        df[col] = converted.astype(float)
    stats["non_numeric_values_coerced_to_missing"] = int(non_numeric_conversions)
    if non_numeric_conversions:
        warnings.append(
            f"有 {non_numeric_conversions} 个非数值单元格按缺失值处理（尝试插值或剔除）。"
        )

    _check_ranges(df, errors, warnings)
    if errors:
        stats["rows_after_time_cleaning"] = int(len(df))
        return None, ValidationReport(ok=False, errors=errors, warnings=warnings, stats=stats)

    _prepare_schedule(df, warnings)
    df = _interpolate_columns(
        df, critical_columns(list(df.columns)), max_interpolate_gap, stats, warnings
    )

    for col, default_value in DEFAULT_NUMERIC_OPTIONALS.items():
        if col not in df.columns:
            df[col] = default_value
            warnings.append(f"缺少可选列 {col}，已统一填入演示默认值 {default_value}。")
        elif df[col].isna().any():
            fill_value = float(df[col].median()) if df[col].notna().any() else default_value
            count_na = int(df[col].isna().sum())
            df[col] = df[col].fillna(fill_value)
            warnings.append(f"{col} 有 {count_na} 个剩余缺失值已用中位数 {fill_value:.2f} 填充。")

    if df["lighting_schedule"].isna().any():
        df["lighting_schedule"] = df["lighting_schedule"].fillna(0)
    df["lighting_schedule"] = (df["lighting_schedule"] >= 0.5).astype(int)

    if df.empty:
        errors.append("清洗后无剩余有效行。")
        return None, ValidationReport(ok=False, errors=errors, warnings=warnings, stats=stats)

    _check_interval_and_breakdown(df, full_breakdown, errors, warnings, stats)
    if errors:
        return None, ValidationReport(ok=False, errors=errors, warnings=warnings, stats=stats)

    df["is_synthetic"] = False
    df = add_derived_features(df)
    stats["rows_out"] = int(len(df))
    stats["dropped_rows_total"] = int(stats["rows_in"] - len(df))
    stats["start_time"] = str(df["timestamp"].min())
    stats["end_time"] = str(df["timestamp"].max())

    report = ValidationReport(ok=True, errors=[], warnings=warnings, stats=stats)
    df.attrs["data_source"] = "external_declared"
    df.attrs["validation_report"] = report.to_dict()
    return df, report


def critical_columns(columns: list[str]) -> list[str]:
    """Required numeric columns plus derived schedule flag."""
    base = [c for c in REQUIRED_EXTERNAL_COLUMNS if c != "timestamp" and c in columns]
    if "lighting_schedule" in columns:
        base.append("lighting_schedule")
    return base


def _check_ranges(df: pd.DataFrame, errors: list[str], warnings: list[str]) -> None:
    if (df["energy_total_kwh"] < 0).any():
        neg_count = int((df["energy_total_kwh"] < 0).sum())
        errors.append(
            f"energy_total_kwh 存在 {neg_count} 个负值。本演示按非负耗电量建模，请先明确净计量口径。"
        )
    if (df["lighting_kw"] < 0).any():
        errors.append("lighting_kw 存在负值，请检查功率单位或符号口径。")

    vent_max = float(df["ventilation_rate_pct"].max())
    vent_min = float(df["ventilation_rate_pct"].min())
    if vent_max > 100.0 or vent_min < 0.0:
        errors.append(
            f"ventilation_rate_pct 必须在 0–100 之间，当前 [{vent_min:.2f}, {vent_max:.2f}]。"
            "请检查单位（百分比 0–100，而非比例小数）。"
        )
    elif vent_max <= 1.0:
        warnings.append(
            f"ventilation_rate_pct 全部数值处于 [0, 1] 区间（当前最大 {vent_max:.3f}），"
            "请确认原始单位是百分比(0–100)而非 0–1 小数比例；若为 0–1 比例请先乘以 100 再导入，"
            "平台不会擅自换算。"
        )

    solar_neg = int((df["solar_radiation_wm2"] < -10).sum())
    if solar_neg:
        errors.append(f"solar_radiation_wm2 存在 {solar_neg} 个小于 -10 W/m² 的异常负值。")
    small_solar_neg = (df["solar_radiation_wm2"] < 0) & (df["solar_radiation_wm2"] >= -10)
    if small_solar_neg.any():
        df.loc[small_solar_neg, "solar_radiation_wm2"] = 0.0
        warnings.append(f"已将 {int(small_solar_neg.sum())} 个轻微负辐射噪声值归零。")


def _prepare_schedule(df: pd.DataFrame, warnings: list[str]) -> None:
    if "lighting_schedule" not in df.columns:
        df["lighting_schedule"] = schedule_from_clock(df["timestamp"]).astype(float)
        warnings.append(
            "未提供 lighting_schedule 列，已按 06–10 与 16–20 时钟规则推导计划补光标志。"
        )
    else:
        invalid_sched = ~df["lighting_schedule"].isin([0, 1]) & df["lighting_schedule"].notna()
        if invalid_sched.any():
            df.loc[invalid_sched, "lighting_schedule"] = np.nan
            warnings.append("lighting_schedule 中非 0/1 的值已视为缺失。")


def _interpolate_columns(
    df: pd.DataFrame,
    critical: list[str],
    max_interpolate_gap: int,
    stats: dict[str, Any],
    warnings: list[str],
) -> pd.DataFrame:
    df = df.copy()
    numeric_for_cleaning = [c for c in df.columns if c not in {"timestamp", "is_synthetic"}]
    imputed_cells = 0
    for col in numeric_for_cleaning:
        missing_before = int(df[col].isna().sum())
        if missing_before == 0:
            continue
        series = df[col]
        is_na = series.isna()
        # pandas limit=N with limit_direction="both" fills up to N from EACH end (bridging up to 2N).
        # Explicitly compute consecutive NaN run lengths so runs > limit stay untouched and get dropped.
        run_id = is_na.ne(is_na.shift(fill_value=False)).cumsum()
        na_run_len = is_na.groupby(run_id).transform("sum")
        interpolated = series.interpolate(
            method="linear", limit=max_interpolate_gap, limit_direction="both"
        )
        interpolated.loc[is_na & (na_run_len > max_interpolate_gap)] = np.nan
        df[col] = interpolated
        remaining = int(df[col].isna().sum())
        imputed_cells += missing_before - remaining
    stats["interpolated_cells"] = imputed_cells

    existing_critical = [c for c in critical if c in df.columns]
    rows_bad = int(df[existing_critical].isna().any(axis=1).sum())
    if rows_bad:
        df = df.dropna(subset=existing_critical).reset_index(drop=True)
        warnings.append(
            f"有 {rows_bad} 行关键列缺失超过连续 {max_interpolate_gap} 个采样点的插值上限，已剔除而未强行编造。"
        )
    return df


def _check_interval_and_breakdown(
    df: pd.DataFrame,
    full_breakdown: bool,
    errors: list[str],
    warnings: list[str],
    stats: dict[str, Any],
) -> None:
    intervals = df["timestamp"].diff().dropna().dt.total_seconds() / 60.0
    median_interval = float(intervals.median()) if len(intervals) else 0.0
    stats["median_interval_minutes"] = median_interval
    if len(intervals) and abs(median_interval - 60.0) > 1.0:
        warnings.append(
            f"时间中位间隔为 {median_interval:.1f} 分钟（演示默认逐小时）。滚动窗口按行数近似，非整点电量请先换算。"
        )

    if full_breakdown:
        comp_sum = df[ENERGY_COMPONENT_COLUMNS].sum(axis=1)
        max_diff = float((comp_sum - df["energy_total_kwh"]).abs().max())
        stats["max_breakdown_identity_diff_kwh"] = round(max_diff, 4)
        tolerance = np.maximum(0.5, 0.03 * df["energy_total_kwh"].abs())
        mismatch_share = float(((comp_sum - df["energy_total_kwh"]).abs() > tolerance).mean())
        if mismatch_share > 0.1:
            errors.append(
                f"超过 10% 行的分项之和与总电量偏差过大（最大差 {max_diff:.2f} kWh），请核对分项与总表口径。"
            )
        elif mismatch_share > 0:
            warnings.append(
                f"少量行（{mismatch_share:.1%}）分项与总表存在偏差，构成图按原始分项展示。"
            )
