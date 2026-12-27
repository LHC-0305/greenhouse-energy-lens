"""Tests for the synthetic generator and strict external CSV validation."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from greenhouse_lens.config import (
    ENERGY_COMPONENT_COLUMNS,
    PRESET_CONFIGS,
    REQUIRED_EXTERNAL_COLUMNS,
)
from greenhouse_lens.data.generator import generate_synthetic_data
from greenhouse_lens.data.schema import has_energy_breakdown, validate_and_prepare_external_csv
from greenhouse_lens.ui.common import (
    exportable_source_frame,
    template_sample_csv_bytes,
    to_utf8_csv_bytes,
)


def test_generator_reproducible_shape_and_seed_sensitivity():
    a = generate_synthetic_data(preset="winter", days=14, area_m2=1000, seed=42)
    b = generate_synthetic_data(preset="winter", days=14, area_m2=1000, seed=42)
    c = generate_synthetic_data(preset="winter", days=14, area_m2=1000, seed=43)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 14 * 24
    assert not np.allclose(a["outdoor_temp_c"], c["outdoor_temp_c"])
    assert a["is_synthetic"].all()
    assert a.attrs["data_source"] == "synthetic"


@pytest.mark.parametrize("preset", ["winter", "transition", "summer"])
def test_generator_accounting_identity_and_non_negative(preset):
    df = generate_synthetic_data(preset=preset, days=10, area_m2=1500, seed=7)
    comp_sum = df[ENERGY_COMPONENT_COLUMNS].sum(axis=1)
    assert float((comp_sum - df["energy_total_kwh"]).abs().max()) < 1e-9
    assert (df[ENERGY_COMPONENT_COLUMNS] >= 0).all().all()
    assert (df["energy_total_kwh"] >= 0).all()


def test_generator_presets_and_parameter_bounds():
    w = generate_synthetic_data("winter", days=7)
    t = generate_synthetic_data("transition", days=7)
    s = generate_synthetic_data("summer", days=7)
    assert w["outdoor_temp_c"].mean() < t["outdoor_temp_c"].mean() < s["outdoor_temp_c"].mean()
    assert set(PRESET_CONFIGS) == {"winter", "transition", "summer"}

    with pytest.raises(ValueError):
        generate_synthetic_data("unknown")
    with pytest.raises(ValueError):
        generate_synthetic_data("winter", days=3)
    with pytest.raises(ValueError):
        generate_synthetic_data("winter", days=400)
    with pytest.raises(ValueError):
        generate_synthetic_data("winter", area_m2=10)


def test_generator_clean_mode_and_label_consistency(winter_df):
    clean = generate_synthetic_data("winter", days=14, seed=42, inject_anomalies=False)
    assert clean["synthetic_anomaly_flag"].sum() == 0
    assert (clean["synthetic_anomaly_type"] == "normal").all()

    labeled = winter_df["synthetic_anomaly_flag"] == 1
    assert labeled.sum() > 0
    assert (winter_df.loc[~labeled, "synthetic_anomaly_type"] == "normal").all()
    counts = winter_df.loc[labeled, "synthetic_anomaly_type"].value_counts()
    assert len(counts) == 6
    assert int(counts.sum()) == int(winter_df["synthetic_anomaly_flag"].sum())


def test_external_roundtrip_strips_truth_and_forces_non_synthetic(winter_df):
    raw = winter_df.iloc[:360].copy()
    raw["synthetic_anomaly_flag"] = 1  # Adversarially pretend every hour is an anomaly.
    raw["is_synthetic"] = True
    clean, report = validate_and_prepare_external_csv(raw)
    assert report.ok and clean is not None
    assert (~clean["is_synthetic"]).all()
    for col in ("synthetic_anomaly_flag", "synthetic_anomaly_type"):
        assert col not in clean.columns
    assert any("剥离" in w for w in report.warnings)
    assert any("is_synthetic=True" in w for w in report.warnings)


def test_external_missing_required_and_partial_breakdown_rejected(winter_df):
    missing = winter_df.drop(columns=["energy_total_kwh"])
    clean, report = validate_and_prepare_external_csv(missing)
    assert clean is None and not report.ok
    assert any("energy_total_kwh" in e for e in report.errors)

    partial = winter_df[REQUIRED_EXTERNAL_COLUMNS + ["energy_heating_kwh"]]
    clean2, report2 = validate_and_prepare_external_csv(partial)
    assert clean2 is None and not report2.ok
    assert any("整组" in e for e in report2.errors)


@pytest.mark.parametrize(
    ("mutate", "expected_fragment"),
    [
        (lambda d: d.assign(energy_total_kwh=[-1.0] + [10.0] * (len(d) - 1)), "负值"),
        (lambda d: d.assign(lighting_kw=[-2.0] + [0.0] * (len(d) - 1)), "lighting_kw"),
        (lambda d: d.assign(ventilation_rate_pct=120.0), "0–100"),
        (lambda d: d.assign(solar_radiation_wm2=-50.0), "-10"),
        (
            lambda d: d.assign(energy_heating_kwh=d["energy_heating_kwh"] + 50.0),
            "分项之和与总电量偏差",
        ),
    ],
)
def test_external_domain_range_errors_rejected(winter_df, mutate, expected_fragment):
    df = mutate(winter_df.iloc[:200].copy())
    clean, report = validate_and_prepare_external_csv(df)
    assert clean is None and not report.ok
    assert any(expected_fragment in e for e in report.errors)


def test_external_minor_negative_solar_zeroed_with_warning(winter_df):
    df = winter_df.iloc[:120].copy()
    df.loc[df.index[5], "solar_radiation_wm2"] = -3.0
    clean, report = validate_and_prepare_external_csv(df)
    assert report.ok and clean is not None
    assert float(clean.loc[5, "solar_radiation_wm2"]) == 0.0
    assert any("轻微负辐射噪声值归零" in w for w in report.warnings)


def test_external_cleaning_actions_all_disclosed(winter_df):
    df = winter_df.iloc[:240].drop(columns=["wind_speed_ms", "lighting_schedule"]).copy()
    # Add an unparseable timestamp row and a duplicated timestamp row.
    bad_row = df.iloc[[0]].copy()
    bad_row["timestamp"] = "not-a-time"
    dup_row = df.iloc[[1]].copy()
    dup_row["outdoor_temp_c"] = -12.34  # Placed last so keep="last" must keep this row.
    df = pd.concat([bad_row, df, dup_row], ignore_index=True)

    # 5-hour consecutive NaN gap (> default interpolation limit 3) and 2-hour gap.
    long_start = 20
    df.loc[long_start : long_start + 4, "outdoor_temp_c"] = np.nan
    df.loc[60:61, "solar_radiation_wm2"] = np.nan

    clean, report = validate_and_prepare_external_csv(df)
    assert report.ok and clean is not None
    assert float(clean.loc[1, "outdoor_temp_c"]) == -12.34
    assert report.stats["duplicates_removed"] == 1
    assert report.stats["dropped_bad_timestamp_rows"] == 1
    assert report.stats["interpolated_cells"] == 2
    assert report.stats["dropped_rows_total"] == 7  # 1 bad time + 1 duplicate + 5 long-gap rows.
    assert len(clean) == 235
    assert float(clean["wind_speed_ms"].iloc[0]) == 1.5
    assert clean["timestamp"].is_monotonic_increasing
    joined = "\n".join(report.warnings)
    for phrase in ("无法解析", "重复时间戳", "剔除", "wind_speed_ms", "lighting_schedule"):
        assert phrase in joined


def test_external_non_hourly_interval_warns_without_resampling(winter_df):
    df = winter_df.iloc[:200].copy()
    base = pd.Timestamp("2026-02-01 00:00:00")
    df["timestamp"] = [base + pd.Timedelta(minutes=30 * i) for i in range(len(df))]
    clean, report = validate_and_prepare_external_csv(df)
    assert report.ok and clean is not None
    assert len(clean) == 200
    assert report.stats["median_interval_minutes"] == 30.0
    assert any("30.0 分钟" in w for w in report.warnings)


def test_external_max_rows_and_empty_guards(winter_df):
    clean, report = validate_and_prepare_external_csv(winter_df.iloc[:100], max_rows=50)
    assert clean is None and not report.ok
    assert any("超过演示上限" in e for e in report.errors)

    clean2, report2 = validate_and_prepare_external_csv(winter_df.iloc[:0])
    assert clean2 is None and not report2.ok


def test_has_energy_breakdown_helper(winter_df):
    assert has_energy_breakdown(winter_df)
    assert not has_energy_breakdown(
        exportable_source_frame(winter_df, False)[REQUIRED_EXTERNAL_COLUMNS]
    )


def test_template_sample_48_rows_reuploadable():
    raw = pd.read_csv(io.BytesIO(template_sample_csv_bytes()), encoding="utf-8-sig")
    assert len(raw) == 48
    clean, report = validate_and_prepare_external_csv(raw)
    assert report.ok and clean is not None
    assert len(clean) == 48
    assert (~clean["is_synthetic"]).all()
    assert "synthetic_anomaly_flag" not in clean.columns


def test_external_vent_0_to_1_fraction_triggers_non_blocking_unit_warning(winter_df):
    df = winter_df.iloc[:120].copy()
    df["ventilation_rate_pct"] = (df["ventilation_rate_pct"] / 100.0).round(4)
    clean, report = validate_and_prepare_external_csv(df)
    assert report.ok and clean is not None
    # Never silently multiply: values remain 0-1 and warning explains the unit concern.
    assert float(clean["ventilation_rate_pct"].max()) <= 1.0
    assert any("乘以 100" in w and "不会擅自换算" in w for w in report.warnings)


def test_interpolation_boundary_gap_of_exactly_three_hours(winter_df):
    df = winter_df.iloc[:120].copy()
    df.loc[40:42, "solar_radiation_wm2"] = np.nan  # Exactly 3 consecutive NaNs -> interpolated.
    clean, report = validate_and_prepare_external_csv(df)
    assert report.ok and clean is not None
    assert report.stats["interpolated_cells"] == 3
    assert report.stats["dropped_rows_total"] == 0


def test_csv_export_neutralizes_formula_injection_in_text_only():
    df = pd.DataFrame(
        {
            "owner": ["=SUM(1+1)", "  +1+1", "@HYPERLINK", "-5+2", "正常备注"],
            "energy_kwh": [-10.0, -2.5, 0.0, 1.0, 2.0],
        }
    )
    raw = to_utf8_csv_bytes(df)
    text = raw.decode("utf-8-sig")
    lines = text.splitlines()
    assert lines[1].startswith("'=SUM")
    assert lines[2].startswith("'  +1")
    assert lines[3].startswith("'@HYPERLINK")
    assert lines[4].startswith("'-5")
    assert lines[5].startswith("正常备注")
    # Numeric negative values stay numeric and untouched.
    assert lines[1].endswith(",-10.0")
    back = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    assert back["energy_kwh"].tolist() == [-10.0, -2.5, 0.0, 1.0, 2.0]
