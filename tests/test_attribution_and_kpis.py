"""Tests for Ridge attribution bridge, scenario direction, leakage guards and KPIs."""

from __future__ import annotations

import pandas as pd
import pytest

from greenhouse_lens.analytics.attribution import (
    ScenarioDelta,
    build_decomposition_waterfall,
    fit_driver_attribution,
    simulate_counterfactual,
)
from greenhouse_lens.analytics.kpis import (
    compute_kpis,
    daily_energy_summary,
    end_use_summary,
    typical_hourly_profile,
)
from greenhouse_lens.config import (
    DRIVER_FEATURES,
    ENERGY_COMPONENT_COLUMNS,
    GROUND_TRUTH_COLUMNS,
    REQUIRED_EXTERNAL_COLUMNS,
)
from greenhouse_lens.data.features import (
    assert_no_ground_truth_leakage,
    driver_frame,
)
from greenhouse_lens.data.generator import generate_synthetic_data


def test_driver_whitelist_excludes_endogenous_and_ground_truth():
    forbidden = (
        set(GROUND_TRUTH_COLUMNS)
        | set(ENERGY_COMPONENT_COLUMNS)
        | {
            "indoor_temp_c",
            "energy_total_kwh",
        }
    )
    assert set(DRIVER_FEATURES).isdisjoint(forbidden)
    with pytest.raises(ValueError):
        assert_no_ground_truth_leakage(["outdoor_temp_c", "synthetic_anomaly_flag"])


def test_driver_frame_guard_rejects_endogenous_if_injected(winter_df, monkeypatch):
    import greenhouse_lens.data.features as features_mod

    monkeypatch.setattr(
        features_mod, "DRIVER_FEATURES", [*DRIVER_FEATURES, "indoor_temp_c"], raising=True
    )
    with pytest.raises(ValueError, match="内源"):
        driver_frame(winter_df)


def test_attribution_chronological_holdout_and_metrics(winter_df, winter_attribution):
    m = winter_attribution.metrics
    assert int(m["train_rows"]) + int(m["test_rows"]) == len(winter_df)
    ts = pd.to_datetime(winter_df["timestamp"])
    split_pos = int(m["train_rows"])
    assert ts.iloc[:split_pos].max() < ts.iloc[split_pos]
    assert pd.Timestamp(m["test_start"]) == ts.iloc[split_pos]
    assert m["test_r2"] > 0.75
    assert m["cv_mae_mean_kwh"] > 0
    assert len(winter_attribution.permutation_importance) > 0
    assert winter_attribution.permutation_importance["importance_mean_kwh"].max() > 0


def test_attribution_parameter_validation(winter_df):
    with pytest.raises(ValueError, match="96"):
        fit_driver_attribution(winter_df.iloc[:48])
    with pytest.raises(ValueError):
        fit_driver_attribution(winter_df, test_fraction=0.8)


def test_waterfall_bridge_closes_exactly(winter_df, winter_attribution):
    positions = [0, 5, 100, 240, 500, 1079]
    table, summary = build_decomposition_waterfall(winter_attribution, winter_df, positions)
    ref = summary["reference_prediction_kwh"]
    model_mean = summary["model_prediction_kwh"]
    actual = summary["actual_mean_kwh"]
    driver_net = summary["driver_net_effect_kwh"]
    residual_mean = summary["residual_mean_kwh"]

    assert ref + driver_net == pytest.approx(model_mean, abs=1e-9)
    assert model_mean + residual_mean == pytest.approx(actual, abs=1e-9)
    assert int(summary["sample_hours"]) == len(positions)
    assert len(table) == len(winter_attribution.group_contributions.columns) + 4

    with pytest.raises(ValueError):
        build_decomposition_waterfall(winter_attribution, winter_df, [])


def test_counterfactual_direction_bounds_and_ood(winter_attribution, winter_df):
    colder = simulate_counterfactual(
        winter_attribution, winter_df, ScenarioDelta(outdoor_temp_delta_c=-5.0)
    )
    warmer = simulate_counterfactual(
        winter_attribution, winter_df, ScenarioDelta(outdoor_temp_delta_c=5.0)
    )
    assert colder.summary["delta_mean_kwh_per_hour"] > 0
    assert warmer.summary["delta_mean_kwh_per_hour"] < 0

    summer_df = generate_synthetic_data("summer", days=20, seed=5)
    summer_attr = fit_driver_attribution(summer_df)
    hotter = simulate_counterfactual(
        summer_attr, summer_df, ScenarioDelta(outdoor_temp_delta_c=5.0)
    )
    assert hotter.summary["delta_mean_kwh_per_hour"] > 0

    extreme = simulate_counterfactual(
        winter_attribution, winter_df, ScenarioDelta(outdoor_temp_delta_c=-40.0)
    )
    assert extreme.summary["ood_row_share_pct"] > 0
    assert extreme.ood_by_feature["outside_share_pct"].max() > 0

    with pytest.raises(ValueError):
        simulate_counterfactual(
            winter_attribution, winter_df, ScenarioDelta(lighting_mode="invalid")
        )


def test_kpis_conservation_area_scaling_and_carbon(winter_df, winter_detection):
    kpi = compute_kpis(
        winter_df,
        detection_df=winter_detection.data,
        area_m2=1000.0,
        carbon_factor_kg_per_kwh=0.5,
    )
    assert kpi["total_energy_kwh"] == pytest.approx(float(winter_df["energy_total_kwh"].sum()))
    assert kpi["carbon_tonnes_estimate"] == pytest.approx(
        float(kpi["total_energy_kwh"]) * 0.5 / 1000
    )
    assert int(kpi["anomaly_hours"]) == int(winter_detection.data["anomaly_flag"].sum())
    assert float(kpi["estimated_excess_kwh"]) >= 0.0

    half_area = compute_kpis(winter_df, area_m2=500.0)
    assert float(half_area["energy_intensity_kwh_m2"]) == pytest.approx(
        2.0 * float(kpi["energy_intensity_kwh_m2"])
    )

    with pytest.raises(ValueError):
        compute_kpis(winter_df.iloc[:0])


def test_end_use_summary_requires_full_breakdown(winter_df):
    summary = end_use_summary(winter_df)
    assert summary is not None and not summary.empty
    share_col = [c for c in summary.columns if "share" in c or "占比" in c]
    if share_col:
        assert float(summary[share_col[0]].sum()) == pytest.approx(100.0, abs=0.5)

    minimal = winter_df[REQUIRED_EXTERNAL_COLUMNS]
    assert end_use_summary(minimal) is None


def test_daily_and_hourly_aggregations_conserve_energy(winter_df):
    daily = daily_energy_summary(winter_df)
    assert len(daily) == 45
    assert float(daily["energy_total_kwh"].sum()) == pytest.approx(
        float(winter_df["energy_total_kwh"].sum()), rel=1e-9
    )
    hourly = typical_hourly_profile(winter_df)
    assert hourly["hour"].tolist() == list(range(24))
